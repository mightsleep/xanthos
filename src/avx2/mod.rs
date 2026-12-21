//! AVX2 backend (32-byte vectors, overlapped short-string scanner, and compress-free streaming kernels).

mod arabic;
mod greek;
mod hangul;
mod scan;
mod stream;
mod tamil;
mod viet;

use alloc::borrow::Cow;
use alloc::string::String;
use core::arch::x86_64::*;

pub(crate) use arabic::stream_arabic_nfc_avx2;
pub(crate) use greek::{stream_greek_nfc_avx2, stream_greek_nfd_avx2};
pub(crate) use hangul::{stream_hangul_nfc_avx2, stream_hangul_nfd_avx2};
use scan::*;
pub(crate) use stream::{stream_kana_nfc_avx2, stream_kana_nfd_avx2, stream_latin_nfc_avx2, stream_latin_nfd_avx2};
pub(crate) use tamil::stream_tamil_nfc_avx2;
pub(crate) use viet::stream_viet_nfd_avx2;

use crate::dirty::*;
use crate::portable;
use crate::tables::*;

#[inline]
#[target_feature(enable = "avx2")]
fn b(x: u8) -> __m256i {
    _mm256_set1_epi8(x as i8)
}

#[inline]
#[target_feature(enable = "avx2")]
fn ge_u8(a: __m256i, x: __m256i) -> __m256i {
    _mm256_cmpeq_epi8(_mm256_max_epu8(a, x), a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn le_u8(a: __m256i, x: __m256i) -> __m256i {
    _mm256_cmpeq_epi8(_mm256_min_epu8(a, x), a)
}

// Compile-time proof that signed bias-shift range tests (`in_range_u8`, `out_range_u8`) match
// unsigned `(a - lo) <= len` and `(a - lo) > len` for every `d = a.wrapping_sub(lo)` in `0..=255`
// and every `len <= 127` (2 instructions: `vpaddb + vpcmpgtb` instead of 3–4).
const _: () = {
    let mut len = 0u8;
    while len <= 127 {
        let in_bound = 0x81u8.wrapping_add(len) as i8;
        let out_bound = 0x80u8.wrapping_add(len) as i8;
        let mut d = 0u32;
        while d < 256 {
            let y = (d as u8).wrapping_add(0x80) as i8;
            assert!((in_bound > y) == (d <= len as u32));
            assert!((y > out_bound) == (d > len as u32));
            d += 1;
        }
        len += 1;
    }
    // Proof that for UTF-8 lead bytes `b in 0xC0..=0xFF`, bit 7 of `b << 2` is 1 iff `b >= 0xE0`.
    let mut lead = 0xC0u32;
    while lead <= 0xFF {
        assert!((((lead as u8).wrapping_shl(2) & 0x80) != 0) == (lead >= 0xE0));
        lead += 1;
    }
};

/// True (`0xFF` lane) iff `a.wrapping_sub(lo) <= len`. Uses 2 instructions (`vpaddb + vpcmpgtb`)
/// for `len <= 127` (all callers in this module).
#[inline]
#[target_feature(enable = "avx2")]
fn in_range_u8(a: __m256i, lo: u8, len: u8) -> __m256i {
    if len <= 127 {
        let y = _mm256_add_epi8(a, b(0x80u8.wrapping_sub(lo)));
        _mm256_cmpgt_epi8(b(0x81u8.wrapping_add(len)), y)
    } else {
        le_u8(_mm256_sub_epi8(a, b(lo)), b(len))
    }
}

/// True (`0xFF` lane) iff `a.wrapping_sub(lo) > len`. Uses 2 instructions (`vpaddb + vpcmpgtb`)
/// for `len <= 127` (instead of 4 instructions via `in_range_u8` + `andnot`).
#[inline]
#[target_feature(enable = "avx2")]
fn out_range_u8(a: __m256i, lo: u8, len: u8) -> __m256i {
    if len <= 127 {
        let y = _mm256_add_epi8(a, b(0x80u8.wrapping_sub(lo)));
        _mm256_cmpgt_epi8(y, b(0x80u8.wrapping_add(len)))
    } else {
        _mm256_andnot_si256(in_range_u8(a, lo, len), b(0xFF))
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn hot_table_8b(bits: u64) -> __m256i {
    _mm256_setr_epi64x(bits as i64, 0, bits as i64, 0)
}

#[inline]
#[target_feature(enable = "avx2")]
fn bit_lut() -> __m256i {
    _mm256_setr_epi64x(0x8040_2010_0804_0201u64 as i64, 0, 0x8040_2010_0804_0201u64 as i64, 0)
}

/// Stage-1 64-bit `hot_lead` lookup via 2× `vpshufb` (nonzero only in hot UTF-8 lead lanes).
#[inline]
#[target_feature(enable = "avx2")]
fn hot_lead_vec(v0: __m256i, c0: __m256i, hot_8b: __m256i, blut: __m256i) -> __m256i {
    let is_lead = ge_u8(v0, c0);
    let bidx = _mm256_and_si256(_mm256_srli_epi16(v0, 3), b(7));
    let bval = _mm256_shuffle_epi8(hot_8b, bidx);
    let bmsk = _mm256_shuffle_epi8(blut, _mm256_and_si256(v0, b(7)));
    _mm256_and_si256(_mm256_and_si256(bval, bmsk), is_lead)
}

#[inline]
#[target_feature(enable = "avx2")]
fn nonzero_mask(v: __m256i) -> u32 {
    (!_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256()))) as u32
}

#[inline(always)]
const fn hot_bits_for<const NFD: bool, const COMPAT: bool>() -> u64 {
    match (NFD, COMPAT) {
        (false, false) => HOT_BITS_NFC,
        (true, false) => HOT_BITS_NFD,
        (false, true) => HOT_BITS_NFKC,
        (true, true) => HOT_BITS_NFKD,
    }
}

const SHORT_MAX: usize = 64;

#[repr(align(32))]
struct ShortBuf([u8; 96]);

#[inline]
#[target_feature(enable = "avx2")]
fn short_stage2_64<const NFD: bool, const COMPAT: bool>(tmp: &ShortBuf, len: usize) -> usize {
    let hot_bits = hot_bits_for::<NFD, COMPAT>();
    let c0 = b(0xC0);
    let hot_8b = hot_table_8b(hot_bits);
    let blut = bit_lut();

    let tp = tmp.0.as_ptr();
    let p0 = unsafe { tp.add(4) };
    let c0v = unsafe { _mm256_loadu_si256(p0.cast()) };
    let m0 = nonzero_mask(hot_lead_vec(c0v, c0, hot_8b, blut));

    if len <= 32 {
        if m0 == 0 {
            return len;
        }
        let s0 = stage2_eval_32::<NFD, COMPAT>(c0v, p0, m0);
        if s0.raw == 0 {
            return len;
        }
        let f0 = stage2_filter_32::<NFD>(tp, 4, &s0, 0, 0);
        if f0 == 0 {
            return len;
        }
        return f0.trailing_zeros() as usize;
    }

    let p1 = unsafe { tp.add(36) };
    let c1v = unsafe { _mm256_loadu_si256(p1.cast()) };
    let m1 = nonzero_mask(hot_lead_vec(c1v, c0, hot_8b, blut));
    let s0 = if m0 != 0 {
        stage2_eval_32::<NFD, COMPAT>(c0v, p0, m0)
    } else {
        Stage2Hit32::empty(c0v)
    };
    let s1 = if m1 != 0 {
        stage2_eval_32::<NFD, COMPAT>(c1v, p1, m1)
    } else {
        Stage2Hit32::empty(c1v)
    };
    if s0.raw != 0 {
        let f0 = stage2_filter_32::<NFD>(tp, 4, &s0, 0, s1.raw);
        if f0 != 0 {
            return f0.trailing_zeros() as usize;
        }
    }
    if s1.raw != 0 {
        let f1 = stage2_filter_32::<NFD>(tp, 36, &s1, s0.raw, 0);
        if f1 != 0 {
            return 32 + f1.trailing_zeros() as usize;
        }
    }
    len
}

/// Branchless-leaning AVX2 + 64-bit SWAR scanner for short strings (`0..=64 B`).
///
/// Returns `bytes.len()` when the entire string is proven already normalized, or the byte offset
/// (`< bytes.len()`) of the first unfiltered Stage-2 hit (always a UTF-8 lead byte).
///
/// - Stage 0 (ASCII) and Stage 1 (`hot_lead`) run zero-copy via overlapped loads: two 32 B AVX2
///   loads for `32..=64 B`, two 16 B SSE2 loads packed into one `__m256i` for `16..=31 B`, and
///   1–2 64-bit SWAR loads (`load_partial_u64` / overlapped `u64`) for `1..=15 B`.
/// - Stage 2 (Arabic, Kana, Hangul `EA`, Emoji, Indic/Thai safe marks) writes the already-loaded
///   registers into a zero-padded 96 B stack buffer (no `memcpy`) and reuses `stage2_eval_32` +
///   `stage2_filter_32` with 4 zero lookbehind bytes and trailing zeros.
#[inline]
#[target_feature(enable = "avx2")]
fn short_scan_64<const NFD: bool, const COMPAT: bool>(bytes: &[u8]) -> usize {
    let len = bytes.len();
    debug_assert!(len <= SHORT_MAX);
    if len == 0 {
        return 0;
    }
    let p = bytes.as_ptr();

    if len >= 32 {
        // SAFETY: `32 <= len <= 64`, so both `[0..32)` and `[len - 32..len)` are in bounds.
        let v0 = unsafe { _mm256_loadu_si256(p.cast()) };
        let v1 = unsafe { _mm256_loadu_si256(p.add(len - 32).cast()) };
        if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) == 0 {
            return len;
        }
        let hot_bits = hot_bits_for::<NFD, COMPAT>();
        let c0 = b(0xC0);
        let hot_8b = hot_table_8b(hot_bits);
        let blut = bit_lut();
        let h01 = _mm256_or_si256(hot_lead_vec(v0, c0, hot_8b, blut), hot_lead_vec(v1, c0, hot_8b, blut));
        if _mm256_testz_si256(h01, h01) != 0 {
            return len;
        }
        let mut tmp = ShortBuf([0u8; 96]);
        // SAFETY: `4 + len <= 68 <= 96`, preserving 4 leading zero bytes and >= 28 trailing zeros.
        unsafe {
            let dp = tmp.0.as_mut_ptr();
            _mm256_storeu_si256(dp.add(4).cast(), v0);
            _mm256_storeu_si256(dp.add(4 + len - 32).cast(), v1);
        }
        short_stage2_64::<NFD, COMPAT>(&tmp, len)
    } else if len >= 16 {
        // SAFETY: `16 <= len <= 31`, so both `[0..16)` and `[len - 16..len)` are in bounds.
        let lo = unsafe { _mm_loadu_si128(p.cast()) };
        let hi = unsafe { _mm_loadu_si128(p.add(len - 16).cast()) };
        let v = _mm256_set_m128i(hi, lo);
        if _mm256_movemask_epi8(v) == 0 {
            return len;
        }
        let hot_bits = hot_bits_for::<NFD, COMPAT>();
        let h = hot_lead_vec(v, b(0xC0), hot_table_8b(hot_bits), bit_lut());
        if _mm256_testz_si256(h, h) != 0 {
            return len;
        }
        let mut tmp = ShortBuf([0u8; 96]);
        // SAFETY: `4 + len <= 35 <= 96`.
        unsafe {
            let dp = tmp.0.as_mut_ptr();
            _mm_storeu_si128(dp.add(4).cast(), lo);
            _mm_storeu_si128(dp.add(4 + len - 16).cast(), hi);
        }
        short_stage2_64::<NFD, COMPAT>(&tmp, len)
    } else {
        // `1..=15 B`: 64-bit SWAR fast path (zero stack writes, zero byte loops).
        let (w0, w1) = if len >= 8 {
            // SAFETY: `8 <= len <= 15`.
            unsafe { (portable::read_u64_le(bytes, 0), portable::read_u64_le(bytes, len - 8)) }
        } else {
            // SAFETY: `1 <= len <= 7`; upper `8 - len` bytes are zero-padded.
            (unsafe { portable::load_partial_u64(p, len) }, 0u64)
        };
        if ((w0 | w1) & 0x8080_8080_8080_8080) == 0 {
            return len;
        }
        let h = if NFD {
            portable::hot_stage1_nfd::<COMPAT>(w0) | portable::hot_stage1_nfd::<COMPAT>(w1)
        } else {
            portable::hot_stage1_nfc::<COMPAT>(w0) | portable::hot_stage1_nfc::<COMPAT>(w1)
        };
        if h == 0 {
            return len;
        }
        let mut tmp = ShortBuf([0u8; 96]);
        // SAFETY: `4 + 15 = 19 <= 96`; for `len < 8`, `w0` already has zero upper bytes (`4 + 8 = 12 <= 96`).
        unsafe {
            let dp = tmp.0.as_mut_ptr();
            (dp.add(4) as *mut u64).write_unaligned(w0.to_le());
            if len >= 8 {
                (dp.add(4 + len - 8) as *mut u64).write_unaligned(w1.to_le());
            }
        }
        short_stage2_64::<NFD, COMPAT>(&tmp, len)
    }
}

/// Fast overlapped AVX2 Stage-0/1 check for the `1..=33 B` tail remaining after the main 32 B loop.
/// Caller guarantees `bytes.len() >= 34` and `base < bytes.len()`.
#[inline]
#[target_feature(enable = "avx2")]
fn tail_is_stage1_calm<const NFD: bool, const COMPAT: bool>(bytes: &[u8], base: usize) -> bool {
    let len = bytes.len();
    let rem = len - base;
    if rem > 33 {
        return false;
    }
    let p = bytes.as_ptr();
    let hot_bits = hot_bits_for::<NFD, COMPAT>();
    let c0 = b(0xC0);
    let hot_8b = hot_table_8b(hot_bits);
    let blut = bit_lut();

    if rem <= 32 {
        // SAFETY: `len >= 34 >= 32`. Shift away lanes `< base` (already verified by the main loop).
        let shift = base - (len - 32);
        let v = unsafe { _mm256_loadu_si256(p.add(len - 32).cast()) };
        if ((_mm256_movemask_epi8(v) as u32) >> shift) == 0 {
            return true;
        }
        let m = nonzero_mask(hot_lead_vec(v, c0, hot_8b, blut));
        return (m >> shift) == 0;
    }

    // `rem == 33` (`base == len - 33`): two overlapped 32 B loads cover `[base..len)`.
    // SAFETY: `base + 32 < len` and `len >= 34`.
    let v0 = unsafe { _mm256_loadu_si256(p.add(base).cast()) };
    let v1 = unsafe { _mm256_loadu_si256(p.add(len - 32).cast()) };
    if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) == 0 {
        return true;
    }
    let h = _mm256_or_si256(hot_lead_vec(v0, c0, hot_8b, blut), hot_lead_vec(v1, c0, hot_8b, blut));
    _mm256_testz_si256(h, h) != 0
}

#[target_feature(enable = "avx2")]
pub(crate) fn nfc_compat_opt<const COMPAT: bool>(text: &str, out: &mut Out) {
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut written = 0usize;

    if len < 34 {
        portable::nfc_from::<COMPAT>(text, 0, out, &mut written);
        if out.active {
            out.buf.push_str(&text[written..]);
        }
        return;
    }

    let limit = len - 34;
    let mut base = 0usize;

    'chunks: loop {
        let mut hit = find_next_hit::<false, COMPAT>(bytes, &mut base, limit);
        if hit == 0 {
            break;
        }

        while hit != 0 {
            let tz = hit.trailing_zeros() as usize;
            let pos = base + tz;
            let (c, next_pos) = decode_utf8(bytes, pos);
            let id = prop_id(c);
            if id <= max_calm {
                hit &= hit - 1;
                continue;
            }
            let next_rel = next_pos - base;
            if next_rel < 32 && ((hit >> next_rel) & 1) == 0 {
                // Zero-rewind isolated homomorphic NFKC emission (`MPH_LEFT_RESET | MPH_ALREADY_NFC`).
                if COMPAT && (prop_meta(id).1 & FLAG_COMPAT_DECOMP) != 0 {
                    let word = compat_mph(c);
                    if (word & (MPH_LEFT_RESET | MPH_ALREADY_NFC)) == (MPH_LEFT_RESET | MPH_ALREADY_NFC) {
                        let v = out.activate(&text[..pos], len, &mut written);
                        let mut dst = DstBuf::new(v);
                        if written < pos {
                            dst.push_range(bytes, written, pos);
                        }
                        dst.push_mph_utf8(word);
                        written = next_pos;
                        hit &= hit - 1;
                        continue;
                    }
                }
                match verify_isolated::<COMPAT>(bytes, pos, c, id) {
                    Ok(()) => {
                        hit &= hit - 1;
                        continue;
                    }
                    Err((span_start, Some(comp)))
                        if {
                            let b0 = unsafe { *bytes.get_unchecked(span_start) };
                            b0 >= 0x80
                                && (b0 & 0xFE) != 0xCE
                                && (b0 & 0xFE) != 0xD8
                                && !(b0 == 0xE0
                                    && span_start + 1 < len
                                    && (unsafe { *bytes.get_unchecked(span_start + 1) } & 0xFE) == 0xAE)
                                && comp.wrapping_sub(S_BASE) >= S_COUNT
                                && comp.wrapping_sub(0x3040) >= 0xC0
                        } =>
                    {
                        let v = out.activate(&text[..span_start], len, &mut written);
                        let mut dst = DstBuf::new(v);
                        if written < span_start {
                            dst.push_range(bytes, written, span_start);
                        }
                        dst.push_utf8_cp(comp);
                        written = next_pos;
                        hit &= hit - 1;
                        continue;
                    }
                    Err((span_start, known_comp)) => {
                        let new_pos = normalize_dirty_run::<COMPAT, TIER_AVX2>(
                            text,
                            span_start,
                            next_pos,
                            known_comp,
                            out,
                            &mut written,
                        );
                        if new_pos >= base + 32 {
                            base = new_pos;
                            continue 'chunks;
                        }
                        hit &= !0u32 << (new_pos - base);
                        continue;
                    }
                }
            }
            let (span_start, span_end, already_norm) = verify_span::<COMPAT>(bytes, pos, c, id, next_pos);
            let new_pos = if !already_norm {
                normalize_dirty_run::<COMPAT, TIER_AVX2>(text, span_start, span_end, None, out, &mut written)
            } else {
                span_end
            };
            if new_pos >= base + 32 {
                base = new_pos;
                continue 'chunks;
            }
            hit &= !0u32 << (new_pos - base);
        }
        base += 32;
    }

    if base < len && !tail_is_stage1_calm::<false, COMPAT>(bytes, base) {
        portable::nfc_from::<COMPAT>(text, base, out, &mut written);
    }

    if out.active {
        out.buf.push_str(&text[written..]);
    }
}

#[target_feature(enable = "avx2")]
pub(crate) fn nfc_compat<const COMPAT: bool>(text: &str) -> Cow<'_, str> {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<false, COMPAT>(text.as_bytes());
        if hit == text.len() {
            return Cow::Borrowed(text);
        }
        let mut out = Out::new();
        let mut written = 0usize;
        portable::nfc_from::<COMPAT>(text, hit, &mut out, &mut written);
        return if !out.active {
            Cow::Borrowed(text)
        } else {
            out.buf.push_str(&text[written..]);
            Cow::Owned(out.buf)
        };
    }
    let mut out = Out::new();
    nfc_compat_opt::<COMPAT>(text, &mut out);
    if !out.active {
        Cow::Borrowed(text)
    } else {
        Cow::Owned(out.buf)
    }
}

#[target_feature(enable = "avx2")]
pub(crate) fn nfc_compat_into<const COMPAT: bool>(text: &str, dst: &mut String) {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<false, COMPAT>(text.as_bytes());
        if hit == text.len() {
            dst.push_str(text);
            return;
        }
        dst.reserve(text.len());
        let mut out = Out::from_append(core::mem::take(dst));
        let mut written = 0usize;
        portable::nfc_from::<COMPAT>(text, hit, &mut out, &mut written);
        out.buf.push_str(&text[written..]);
        *dst = out.buf;
        return;
    }
    dst.reserve(text.len());
    let mut out = Out::from_append(core::mem::take(dst));
    nfc_compat_opt::<COMPAT>(text, &mut out);
    *dst = out.buf;
}

#[target_feature(enable = "avx2")]
pub(crate) fn nfc_compat_or_borrow<'a, const COMPAT: bool>(text: &'a str, scratch: &'a mut String) -> &'a str {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<false, COMPAT>(text.as_bytes());
        if hit == text.len() {
            return text;
        }
        let mut out = Out::from_scratch(core::mem::take(scratch));
        let mut written = 0usize;
        portable::nfc_from::<COMPAT>(text, hit, &mut out, &mut written);
        let dirty = out.active;
        if dirty {
            out.buf.push_str(&text[written..]);
        }
        *scratch = out.buf;
        return if dirty { scratch.as_str() } else { text };
    }
    let mut out = Out::from_scratch(core::mem::take(scratch));
    nfc_compat_opt::<COMPAT>(text, &mut out);
    let dirty = out.active;
    *scratch = out.buf;
    if dirty { scratch.as_str() } else { text }
}

#[target_feature(enable = "avx2")]
pub(crate) fn is_nfc_compat<const COMPAT: bool>(text: &str) -> bool {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<false, COMPAT>(text.as_bytes());
        return hit == text.len() || portable::is_nfc_from::<COMPAT>(text, hit);
    }
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let bytes = text.as_bytes();
    let len = bytes.len();

    let limit = len - 34;
    let mut base = 0usize;

    'chunks: loop {
        let mut hit = find_next_hit::<false, COMPAT>(bytes, &mut base, limit);
        if hit == 0 {
            break;
        }

        while hit != 0 {
            let tz = hit.trailing_zeros() as usize;
            let pos = base + tz;
            let (c, next_pos) = decode_utf8(bytes, pos);
            let id = prop_id(c);
            if id <= max_calm {
                hit &= hit - 1;
                continue;
            }
            let (_, flags) = prop_meta(id);
            if (flags & 3) == QC_NO || (COMPAT && (flags & FLAG_COMPAT_DECOMP) != 0) {
                return false;
            }
            let next_rel = next_pos - base;
            if next_rel < 32 && ((hit >> next_rel) & 1) == 0 {
                match verify_isolated::<COMPAT>(bytes, pos, c, id) {
                    Ok(()) => {
                        hit &= hit - 1;
                        continue;
                    }
                    Err((span_start, known_comp)) => {
                        if known_comp.is_some() || !span_is_nfc_exact::<COMPAT>(bytes, span_start, next_pos) {
                            return false;
                        }
                        hit &= hit - 1;
                        continue;
                    }
                }
            }
            let (span_start, span_end, already_norm) = verify_span::<COMPAT>(bytes, pos, c, id, next_pos);
            if !already_norm && !span_is_nfc_exact::<COMPAT>(bytes, span_start, span_end) {
                return false;
            }
            if span_end >= base + 32 {
                base = span_end;
                continue 'chunks;
            }
            hit &= !0u32 << (span_end - base);
        }
        base += 32;
    }

    if base < len && !tail_is_stage1_calm::<false, COMPAT>(bytes, base) {
        return portable::is_nfc_from::<COMPAT>(text, base);
    }
    true
}

#[target_feature(enable = "avx2")]
pub(crate) fn nfd_compat_opt<const COMPAT: bool>(text: &str, out: &mut Option<String>) {
    let decomp_mask = if COMPAT {
        FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        FLAG_DECOMP
    };
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut written = 0usize;

    if len < 34 {
        portable::nfd_from::<COMPAT>(text, 0, out, &mut written);
        if let Some(s) = out.as_mut() {
            s.push_str(&text[written..]);
        }
        return;
    }

    let limit = len - 34;
    let mut base = 0usize;

    'chunks: loop {
        let mut hit = find_next_hit::<true, COMPAT>(bytes, &mut base, limit);
        if hit == 0 {
            break;
        }

        while hit != 0 {
            let tz = hit.trailing_zeros() as usize;
            let pos = base + tz;
            let (c, next_pos) = decode_utf8(bytes, pos);
            let id = prop_id(c);
            let calm = if COMPAT { is_nfkd_calm(id) } else { is_nfd_calm(id) };
            if calm {
                hit &= hit - 1;
                continue;
            }
            let next_rel = next_pos - base;
            if next_rel < 32 && ((hit >> next_rel) & 1) == 0 {
                let (_, flags) = prop_meta(id);
                if (flags & decomp_mask) == 0 {
                    hit &= hit - 1;
                    continue;
                }
                if c.wrapping_sub(0xC0) >= 192 && c.wrapping_sub(S_BASE) >= S_COUNT && c.wrapping_sub(0x3040) >= 0xC0 {
                    let s = out.get_or_insert_with(|| {
                        let mut s = String::with_capacity(len + len / 4 + 32);
                        s.push_str(&text[..pos]);
                        written = pos;
                        s
                    });
                    let v = unsafe { s.as_mut_vec() };
                    let mut dst = DstBuf::new(v);
                    if written < pos {
                        dst.push_range(bytes, written, pos);
                    }
                    let word = if COMPAT && (flags & FLAG_COMPAT_DECOMP) != 0 {
                        compat_mph(c)
                    } else {
                        decomp_mph(c)
                    };
                    dst.push_mph_utf8(word);
                    written = next_pos;
                    hit &= hit - 1;
                    continue;
                }
                let new_pos = normalize_nfd_dirty_run::<COMPAT, TIER_AVX2>(text, pos, next_pos, out, &mut written);
                if new_pos >= base + 32 {
                    base = new_pos;
                    continue 'chunks;
                }
                hit &= !0u32 << (new_pos - base);
                continue;
            }
            let (span_end, already_norm) = verify_nfd_span::<COMPAT>(bytes, id, next_pos);
            let new_pos = if !already_norm {
                normalize_nfd_dirty_run::<COMPAT, TIER_AVX2>(text, pos, span_end, out, &mut written)
            } else {
                span_end
            };
            if new_pos >= base + 32 {
                base = new_pos;
                continue 'chunks;
            }
            hit &= !0u32 << (new_pos - base);
        }
        base += 32;
    }

    if base < len && !tail_is_stage1_calm::<true, COMPAT>(bytes, base) {
        portable::nfd_from::<COMPAT>(text, base, out, &mut written);
    }

    if let Some(s) = out.as_mut() {
        s.push_str(&text[written..]);
    }
}

#[target_feature(enable = "avx2")]
pub(crate) fn nfd_compat<const COMPAT: bool>(text: &str) -> Cow<'_, str> {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<true, COMPAT>(text.as_bytes());
        if hit == text.len() {
            return Cow::Borrowed(text);
        }
        let mut out: Option<String> = None;
        let mut written = 0usize;
        portable::nfd_from::<COMPAT>(text, hit, &mut out, &mut written);
        return match out {
            None => Cow::Borrowed(text),
            Some(mut s) => {
                s.push_str(&text[written..]);
                Cow::Owned(s)
            }
        };
    }
    let mut out: Option<String> = None;
    nfd_compat_opt::<COMPAT>(text, &mut out);
    match out {
        None => Cow::Borrowed(text),
        Some(s) => Cow::Owned(s),
    }
}

#[target_feature(enable = "avx2")]
pub(crate) fn nfd_compat_into<const COMPAT: bool>(text: &str, dst: &mut String) {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<true, COMPAT>(text.as_bytes());
        if hit == text.len() {
            dst.push_str(text);
            return;
        }
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        let mut written = 0usize;
        portable::nfd_from::<COMPAT>(text, hit, &mut out, &mut written);
        let mut s = out.unwrap();
        s.push_str(&text[written..]);
        *dst = s;
        return;
    }
    dst.reserve(text.len());
    let mut out = Some(core::mem::take(dst));
    nfd_compat_opt::<COMPAT>(text, &mut out);
    *dst = out.unwrap();
}

#[target_feature(enable = "avx2")]
pub(crate) fn is_nfd_compat<const COMPAT: bool>(text: &str) -> bool {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<true, COMPAT>(text.as_bytes());
        return hit == text.len() || portable::is_nfd_from::<COMPAT>(text, hit);
    }
    let decomp_mask = if COMPAT {
        FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        FLAG_DECOMP
    };
    let bytes = text.as_bytes();
    let len = bytes.len();

    let limit = len - 34;
    let mut base = 0usize;

    'chunks: loop {
        let mut hit = find_next_hit::<true, COMPAT>(bytes, &mut base, limit);
        if hit == 0 {
            break;
        }

        while hit != 0 {
            let tz = hit.trailing_zeros() as usize;
            let pos = base + tz;
            let (c, next_pos) = decode_utf8(bytes, pos);
            let id = prop_id(c);
            let calm = if COMPAT { is_nfkd_calm(id) } else { is_nfd_calm(id) };
            if calm {
                hit &= hit - 1;
                continue;
            }
            let next_rel = next_pos - base;
            if next_rel < 32 && ((hit >> next_rel) & 1) == 0 {
                let (_, flags) = prop_meta(id);
                if (flags & decomp_mask) != 0 {
                    return false;
                }
                hit &= hit - 1;
                continue;
            }
            let (span_end, already_norm) = verify_nfd_span::<COMPAT>(bytes, id, next_pos);
            if !already_norm {
                return false;
            }
            if span_end >= base + 32 {
                base = span_end;
                continue 'chunks;
            }
            hit &= !0u32 << (span_end - base);
        }
        base += 32;
    }

    if base < len && !tail_is_stage1_calm::<true, COMPAT>(bytes, base) {
        return portable::is_nfd_from::<COMPAT>(text, base);
    }
    true
}
