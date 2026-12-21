//! AVX-512 / BITALG / VBMI2 + GFNI backend (64-byte vectors, short-string fast path, and streaming kernels).

mod hangul;
mod scan;
mod stream;

use alloc::borrow::Cow;
use alloc::string::String;
use core::arch::x86_64::*;

pub(crate) use hangul::{stream_hangul_nfc_avx512, stream_hangul_nfd_avx512};
use scan::*;
pub(crate) use stream::{
    stream_arabic_nfc_avx512, stream_greek_nfc_avx512, stream_greek_nfd_avx512, stream_kana_nfc_avx512,
    stream_kana_nfd_avx512, stream_latin_nfc_avx512, stream_latin_nfd_avx512, stream_tamil_nfc_avx512,
};

use crate::dirty::*;
use crate::portable;
use crate::tables::*;

/// Longest input the single-block short path takes.
const SHORT_MAX: usize = 64;

/// Whole-string NFC calm filter for `1..=SHORT_MAX` bytes: one masked block, no loop and no branch
/// on the length. Returns `true` iff the string is proven NFC; `false` means "ask the scalar path".
///
/// The loads are zero-masked past the end, so the block sees the string padded with `NUL`s, which
/// are calm and never complete a `(lead, mid)` key of a real lead (valid UTF-8 keeps every
/// continuation byte of a lead inside the string).
///
/// The answer is a `bool` and not the hit position on purpose: the scalar path restarts at 0, so
/// its work does not wait on this filter's latency when the branch on the answer predicts well
/// (a column of Korean NFD words is 10 % slower when the scalar path is handed the position).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn short_is_nfc(bytes: &[u8]) -> bool {
    let len = bytes.len();
    debug_assert!((1..=SHORT_MAX).contains(&len));
    let k = !0u64 >> (64 - len);
    let p = bytes.as_ptr();
    // SAFETY: masked-off lanes are not read (fault-suppressed), the rest lie inside `bytes`.
    let v0 = unsafe { _mm512_maskz_loadu_epi8(k, p.cast()) };
    if _mm512_movepi8_mask(v0) == 0 {
        return true;
    }
    let lead = _mm512_cmpge_epu8_mask(v0, _mm512_set1_epi8(0xC0u8 as i8));
    if _mm512_mask_bitshuffle_epi64_mask(lead, _mm512_set1_epi64(HOT_BITS_NFC as i64), v0) == 0 {
        return true;
    }
    let tbl = Stage2Vecs::load::<false, false>();
    // SAFETY: as above; `wrapping_add` because `p + 2` may pass one-past-the-end for `len == 1`.
    let v1 = unsafe { _mm512_maskz_loadu_epi8(k >> 1, p.wrapping_add(1).cast()) };
    let v2 = unsafe { _mm512_maskz_loadu_epi8(k >> 2, p.wrapping_add(2).cast()) };
    let s = stage2_nfc_vecs(v0, v1, v2, _mm512_set1_epi8(0xE0u8 as i8), &tbl);
    if s.raw == 0 {
        return true;
    }
    // Already-ordered Indic/Thai marks: nothing precedes lane 0 and nothing follows the string, so
    // both neighbour masks are empty and the lookbehind is the block itself shifted by 1..=3 lanes.
    // SAFETY: masked-off lanes are not read; lane `i` of the `-j` load is `bytes[i - j]`.
    filter_safe_e0_hits_with(&s, s.raw, 0, 0, || unsafe {
        (
            _mm512_maskz_loadu_epi8(k << 3, p.wrapping_sub(3).cast()),
            _mm512_maskz_loadu_epi8(k << 2, p.wrapping_sub(2).cast()),
            _mm512_maskz_loadu_epi8(k << 1, p.wrapping_sub(1).cast()),
        )
    }) == 0
}

/// [`short_is_nfc`] for NFD: `true` iff the string is proven NFD.
///
/// Text that is not NFD yet is the common input here, so the two exact "this decomposes" tests
/// (Latin `C3..C5` and Hangul syllables) answer `false` before the table refinement runs.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn short_is_nfd(bytes: &[u8]) -> bool {
    let len = bytes.len();
    debug_assert!((1..=SHORT_MAX).contains(&len));
    let k = !0u64 >> (64 - len);
    let p = bytes.as_ptr();
    // SAFETY: masked-off lanes are not read (fault-suppressed), the rest lie inside `bytes`.
    let v0 = unsafe { _mm512_maskz_loadu_epi8(k, p.cast()) };
    if _mm512_movepi8_mask(v0) == 0 {
        return true;
    }
    let lead = _mm512_cmpge_epu8_mask(v0, _mm512_set1_epi8(0xC0u8 as i8));
    if _mm512_mask_bitshuffle_epi64_mask(lead, _mm512_set1_epi64(HOT_BITS_NFD as i64), v0) == 0 {
        return true;
    }
    // SAFETY: as above; `wrapping_*` because the pointers may leave the allocation for tiny `len`.
    let v1 = unsafe { _mm512_maskz_loadu_epi8(k >> 1, p.wrapping_add(1).cast()) };

    // Latin-1 + Extended-A: `LATIN_NFD_MARK[row][b1 & 63]` has its top bit set iff `C3 + row, b1`
    // decomposes, so one `vpermb` per row is an exact answer for `U+00C0..=U+017F`.
    let c3 = _mm512_set1_epi8(0xC3u8 as i8);
    let latin = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v0, c3), _mm512_set1_epi8(2));
    if latin != 0 {
        let m3 = _mm512_mask_cmpeq_epi8_mask(latin, v0, c3);
        let m4 = _mm512_mask_cmpeq_epi8_mask(latin, v0, _mm512_set1_epi8(0xC4u8 as i8));
        let m5 = latin ^ m3 ^ m4;
        // SAFETY: each `LATIN_NFD_MARK` row is a 64-byte aligned `[u8; 64]`.
        let row = |r: usize| unsafe { _mm512_load_si512(LATIN_NFD_MARK[r].0.as_ptr().cast()) };
        let decomposes = _mm512_movepi8_mask(_mm512_maskz_permutexvar_epi8(m3, v1, row(0)))
            | _mm512_movepi8_mask(_mm512_maskz_permutexvar_epi8(m4, v1, row(1)))
            | _mm512_movepi8_mask(_mm512_maskz_permutexvar_epi8(m5, v1, row(2)));
        if decomposes != 0 {
            return false;
        }
    }

    let tbl = Stage2Vecs::load::<true, false>();
    let s = stage2_nfd_vecs(v0, v1, _mm512_set1_epi8(0xE0u8 as i8), &tbl, || unsafe {
        _mm512_maskz_loadu_epi8(k >> 2, p.wrapping_add(2).cast())
    });
    if s.raw == 0 {
        return true;
    }
    // A raw hit that did not come from the table is a Hangul syllable, which always decomposes.
    if (s.raw & !s.table) != 0 {
        return false;
    }
    // Nothing precedes lane 0 and nothing follows the string: both neighbour masks are empty and
    // the lookbehind is the block shifted by one lane, whose lane 0 reads as ASCII.
    // SAFETY: hit lanes are leads inside `bytes`, and valid UTF-8 keeps their second byte inside.
    let (hit, _) = filter_safe_nfd_like_hits_with::<false>(p, 0, tbl.g, &s, 0, 0, || {
        Some(unsafe { _mm512_maskz_loadu_epi8(k << 1, p.wrapping_sub(1).cast()) })
    });
    hit == 0
}

/// [`short_is_nfc`] for NFKC: `true` iff the string is proven NFKC.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn short_is_nfkc(bytes: &[u8]) -> bool {
    let len = bytes.len();
    debug_assert!((1..=SHORT_MAX).contains(&len));
    let k = !0u64 >> (64 - len);
    let p = bytes.as_ptr();
    // SAFETY: masked-off lanes are not read (fault-suppressed), the rest lie inside `bytes`.
    let v0 = unsafe { _mm512_maskz_loadu_epi8(k, p.cast()) };
    if _mm512_movepi8_mask(v0) == 0 {
        return true;
    }
    let c0 = _mm512_set1_epi8(0xC0u8 as i8);
    let lead = _mm512_cmpge_epu8_mask(v0, c0);
    if _mm512_mask_bitshuffle_epi64_mask(lead, _mm512_set1_epi64(HOT_BITS_NFKC as i64), v0) == 0 {
        return true;
    }
    let tbl = Stage2Vecs::load::<false, true>();
    // SAFETY: as above; `wrapping_add` because `p + 2` may pass one-past-the-end for `len == 1`.
    let v1 = unsafe { _mm512_maskz_loadu_epi8(k >> 1, p.wrapping_add(1).cast()) };
    let s = stage2_compat_vecs::<false>(v0, v1, c0, _mm512_set1_epi8(0xE0u8 as i8), &tbl, || unsafe {
        _mm512_maskz_loadu_epi8(k >> 2, p.wrapping_add(2).cast())
    });
    if s.raw == 0 {
        return true;
    }
    // SAFETY: hit lanes are leads inside `bytes`, and valid UTF-8 keeps their second byte inside.
    let (rem, _) = filter_safe_nfkc_hits_with(p, tbl.g, &s, 0, 0, true, || unsafe {
        (
            _mm512_maskz_loadu_epi8(k << 3, p.wrapping_sub(3).cast()),
            _mm512_maskz_loadu_epi8(k << 2, p.wrapping_sub(2).cast()),
            _mm512_maskz_loadu_epi8(k << 1, p.wrapping_sub(1).cast()),
        )
    });
    rem == 0
}

/// [`short_is_nfd`] for NFKD: `true` iff the string is proven NFKD.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn short_is_nfkd(bytes: &[u8]) -> bool {
    let len = bytes.len();
    debug_assert!((1..=SHORT_MAX).contains(&len));
    let k = !0u64 >> (64 - len);
    let p = bytes.as_ptr();
    // SAFETY: masked-off lanes are not read (fault-suppressed), the rest lie inside `bytes`.
    let v0 = unsafe { _mm512_maskz_loadu_epi8(k, p.cast()) };
    if _mm512_movepi8_mask(v0) == 0 {
        return true;
    }
    let c0 = _mm512_set1_epi8(0xC0u8 as i8);
    let lead = _mm512_cmpge_epu8_mask(v0, c0);
    if _mm512_mask_bitshuffle_epi64_mask(lead, _mm512_set1_epi64(HOT_BITS_NFKD as i64), v0) == 0 {
        return true;
    }
    // SAFETY: as above; `wrapping_*` because the pointers may leave the allocation for tiny `len`.
    let v1 = unsafe { _mm512_maskz_loadu_epi8(k >> 1, p.wrapping_add(1).cast()) };

    // Latin-1 + Extended-A: `LATIN_NFD_MARK[row][b1 & 63]` is nonzero iff `C3 + row, b1` has a
    // canonical (top bit) or compatibility (`== 1`, e.g. `Ĳ/ĳ/Ŀ/ŀ/ŉ/ſ`) decomposition.
    let c3 = _mm512_set1_epi8(0xC3u8 as i8);
    let latin = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v0, c3), _mm512_set1_epi8(2));
    if latin != 0 {
        let m3 = _mm512_mask_cmpeq_epi8_mask(latin, v0, c3);
        let m4 = _mm512_mask_cmpeq_epi8_mask(latin, v0, _mm512_set1_epi8(0xC4u8 as i8));
        let m5 = latin ^ m3 ^ m4;
        // SAFETY: each `LATIN_NFD_MARK` row is a 64-byte aligned `[u8; 64]`.
        let row = |r: usize| unsafe { _mm512_load_si512(LATIN_NFD_MARK[r].0.as_ptr().cast()) };
        let r0 = _mm512_maskz_permutexvar_epi8(m3, v1, row(0));
        let r1 = _mm512_maskz_permutexvar_epi8(m4, v1, row(1));
        let r2 = _mm512_maskz_permutexvar_epi8(m5, v1, row(2));
        let any = _mm512_or_si512(r0, _mm512_or_si512(r1, r2));
        if _mm512_test_epi8_mask(any, any) != 0 {
            return false;
        }
    }

    let tbl = Stage2Vecs::load::<true, true>();
    let s = stage2_compat_vecs::<true>(v0, v1, c0, _mm512_set1_epi8(0xE0u8 as i8), &tbl, || unsafe {
        _mm512_maskz_loadu_epi8(k >> 2, p.wrapping_add(2).cast())
    });
    if s.raw == 0 {
        return true;
    }
    // Any hit outside `(s.table | s.two_b)` is Hangul or an `E2`/`EF`/`F0` compat/mark hit that
    // `filter_safe_nfd_like_hits_with` never clears, so hand straight to the scalar path.
    if (s.raw & !(s.table | s.two_b)) != 0 {
        return false;
    }
    // SAFETY: hit lanes are leads inside `bytes`, and valid UTF-8 keeps their second byte inside.
    let (hit, _) = filter_safe_nfd_like_hits_with::<true>(p, 0, tbl.g, &s, 0, 0, || {
        Some(unsafe { _mm512_maskz_loadu_epi8(k << 1, p.wrapping_sub(1).cast()) })
    });
    hit == 0
}

/// `Some(proven)` when `text` takes the short path (`NFD` and `COMPAT` pick the form): `true`
/// means already normalized, `false` hands the whole string to the scalar path.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn short_proven<const NFD: bool, const COMPAT: bool>(text: &str) -> Option<bool> {
    if text.len() > SHORT_MAX {
        return None;
    }
    if text.is_empty() {
        return Some(true);
    }
    Some(match (NFD, COMPAT) {
        (false, false) => short_is_nfc(text.as_bytes()),
        (true, false) => short_is_nfd(text.as_bytes()),
        (false, true) => short_is_nfkc(text.as_bytes()),
        (true, true) => short_is_nfkd(text.as_bytes()),
    })
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn nfc_compat_opt<const COMPAT: bool>(text: &str, out: &mut Option<String>) {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut written = 0usize;

    if len < 66 {
        portable::nfc_from::<COMPAT>(text, 0, out, &mut written);
        if let Some(s) = out.as_mut() {
            s.push_str(&text[written..]);
        }
        return;
    }

    let calm_max = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let limit = len - 66;
    let mut base = 0usize;

    'chunks: loop {
        let mut hit = find_next_hit::<false, COMPAT>(bytes, &mut base, limit);
        if hit == 0 {
            break;
        }

        while hit != 0 {
            let tz = hit.trailing_zeros() as usize;
            let pos = base + tz;
            // Inline algebraic fast path for NFC/NFKC once output buffer exists: keep sparse Cyrillic
            // (`и/е + CC 86/88`) inline while routing dense Latin (`ascii + CC`) to `stream_latin_nfc_avx512`.
            if let Some(s) = out.as_mut() {
                let b0 = unsafe { *bytes.get_unchecked(pos) };
                if b0 == 0xCC && pos >= written + 2 && pos + 2 < len {
                    let next_b = unsafe { *bytes.get_unchecked(pos + 2) };
                    let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
                    let prev_b = unsafe { *bytes.get_unchecked(pos - 1) };
                    if unsafe { *bytes.get_unchecked(pos - 2) } == 0xD0 && (next_b < 0x80 || (next_b & 0xFE) == 0xD0) {
                        if (prev_b & !0x20) == 0x98 && b1 == 0x86 {
                            let v = unsafe { s.as_mut_vec() };
                            if written < pos - 2 {
                                v.extend_from_slice(&bytes[written..pos - 2]);
                            }
                            v.extend_from_slice(&[0xD0, prev_b + 1]);
                            written = pos + 2;
                            hit &= hit - 1;
                            continue;
                        }
                        if (prev_b & !0x20) == 0x95 && b1 == 0x88 {
                            let v = unsafe { s.as_mut_vec() };
                            if written < pos - 2 {
                                v.extend_from_slice(&bytes[written..pos - 2]);
                            }
                            if prev_b == 0x95 {
                                v.extend_from_slice(&[0xD0, 0x81]);
                            } else {
                                v.extend_from_slice(&[0xD1, 0x91]);
                            }
                            written = pos + 2;
                            hit &= hit - 1;
                            continue;
                        }
                    }
                }
            }
            // Inline zero-lookup affine Fullwidth ASCII (`U+FF01..=U+FF5E` -> `0x21..=0x7E`) &
            // `U+3000` -> `0x20` for isolated NFKC hits: zero `prop_id`, zero `compat_table` lookup!
            if COMPAT && tz + 3 < 64 && ((hit >> (tz + 3)) & 1) == 0 {
                let b0 = unsafe { *bytes.get_unchecked(pos) };
                if b0 == 0xEF {
                    let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
                    let b2 = unsafe { *bytes.get_unchecked(pos + 2) };
                    if (b1 == 0xBC && b2 >= 0x81) || (b1 == 0xBD && b2 <= 0x9E) {
                        let s = out.get_or_insert_with(|| {
                            let mut s = String::with_capacity(len + 32);
                            s.push_str(&text[..pos]);
                            written = pos;
                            s
                        });
                        let v = unsafe { s.as_mut_vec() };
                        if written < pos {
                            v.extend_from_slice(&bytes[written..pos]);
                        }
                        v.push(((b1 << 6) | (b2 & 0x3F)).wrapping_add(0x20));
                        written = pos + 3;
                        hit &= hit - 1;
                        continue;
                    }
                } else if b0 == 0xE3
                    && unsafe { *bytes.get_unchecked(pos + 1) == 0x80 && *bytes.get_unchecked(pos + 2) == 0x80 }
                {
                    let s = out.get_or_insert_with(|| {
                        let mut s = String::with_capacity(len + 32);
                        s.push_str(&text[..pos]);
                        written = pos;
                        s
                    });
                    let v = unsafe { s.as_mut_vec() };
                    if written < pos {
                        v.extend_from_slice(&bytes[written..pos]);
                    }
                    v.push(0x20);
                    written = pos + 3;
                    hit &= hit - 1;
                    continue;
                }
            }
            let (c, next_pos) = decode_utf8(bytes, pos);
            let id = prop_id(c);
            if id <= calm_max {
                hit &= hit - 1;
                continue;
            }
            let next_rel = next_pos - base;
            if next_rel < 64 && ((hit >> next_rel) & 1) == 0 {
                // Zero-rewind isolated homomorphic NFKC emission (`MPH_LEFT_RESET | MPH_ALREADY_NFC`):
                // emit directly into `out` without rewinding, `SpanBuf`, `compose_pair`, or exiting SIMD!
                if COMPAT && (prop_meta(id).1 & FLAG_COMPAT_DECOMP) != 0 {
                    let word = compat_mph(c);
                    if (word & (MPH_LEFT_RESET | MPH_ALREADY_NFC)) == (MPH_LEFT_RESET | MPH_ALREADY_NFC) {
                        let s = out.get_or_insert_with(|| {
                            let mut s = String::with_capacity(len + 32);
                            s.push_str(&text[..pos]);
                            written = pos;
                            s
                        });
                        let v = unsafe { s.as_mut_vec() };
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
                        let s = out.get_or_insert_with(|| {
                            let mut s = String::with_capacity(len + 32);
                            s.push_str(&text[..span_start]);
                            written = span_start;
                            s
                        });
                        let v = unsafe { s.as_mut_vec() };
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
                        let new_pos = normalize_dirty_run::<COMPAT, TIER_WIDE>(
                            text,
                            span_start,
                            next_pos,
                            known_comp,
                            out,
                            &mut written,
                        );
                        if new_pos >= base + 64 {
                            base = new_pos;
                            continue 'chunks;
                        }
                        hit &= !0u64 << (new_pos - base);
                        continue;
                    }
                }
            }
            let (span_start, span_end, already_ok) = verify_span::<COMPAT>(bytes, pos, c, id, next_pos);
            let new_pos = if !already_ok {
                normalize_dirty_run::<COMPAT, TIER_WIDE>(text, span_start, span_end, None, out, &mut written)
            } else {
                span_end
            };
            if new_pos >= base + 64 {
                base = new_pos;
                continue 'chunks;
            }
            hit &= !0u64 << (new_pos - base);
        }
        base += 64;
    }

    if base < len {
        portable::nfc_from::<COMPAT>(text, base, out, &mut written);
    }

    if let Some(s) = out.as_mut() {
        s.push_str(&text[written..]);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
pub(crate) fn nfc_compat<const COMPAT: bool>(text: &str) -> Cow<'_, str> {
    if let Some(proven) = short_proven::<false, COMPAT>(text) {
        if proven {
            return Cow::Borrowed(text);
        }
        let mut out: Option<String> = None;
        let mut written = 0usize;
        portable::nfc_from::<COMPAT>(text, 0, &mut out, &mut written);
        return match out {
            None => Cow::Borrowed(text),
            Some(mut s) => {
                s.push_str(&text[written..]);
                Cow::Owned(s)
            }
        };
    }
    let mut out: Option<String> = None;
    nfc_compat_opt::<COMPAT>(text, &mut out);
    match out {
        None => Cow::Borrowed(text),
        Some(s) => Cow::Owned(s),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
pub(crate) fn nfc_compat_into<const COMPAT: bool>(text: &str, dst: &mut String) {
    if let Some(proven) = short_proven::<false, COMPAT>(text) {
        if proven {
            dst.push_str(text);
            return;
        }
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        let mut written = 0usize;
        portable::nfc_from::<COMPAT>(text, 0, &mut out, &mut written);
        let mut s = out.unwrap();
        s.push_str(&text[written..]);
        *dst = s;
        return;
    }
    dst.reserve(text.len());
    let mut out = Some(core::mem::take(dst));
    nfc_compat_opt::<COMPAT>(text, &mut out);
    *dst = out.unwrap();
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
pub(crate) fn is_nfc_compat<const COMPAT: bool>(text: &str) -> bool {
    if let Some(proven) = short_proven::<false, COMPAT>(text) {
        return proven || portable::is_nfc_from::<COMPAT>(text, 0);
    }
    let bytes = text.as_bytes();
    let len = bytes.len();
    if len < 66 {
        return portable::is_nfc_from::<COMPAT>(text, 0);
    }

    let calm_max = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let limit = len - 66;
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
            if id <= calm_max {
                hit &= hit - 1;
                continue;
            }
            let (_, flags) = prop_meta(id);
            if (flags & 3) == QC_NO || (COMPAT && (flags & FLAG_COMPAT_DECOMP) != 0) {
                return false;
            }
            let next_rel = next_pos - base;
            if next_rel < 64 && ((hit >> next_rel) & 1) == 0 {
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
            let (span_start, span_end, already_ok) = verify_span::<COMPAT>(bytes, pos, c, id, next_pos);
            if !already_ok && !span_is_nfc_exact::<COMPAT>(bytes, span_start, span_end) {
                return false;
            }
            if span_end >= base + 64 {
                base = span_end;
                continue 'chunks;
            }
            hit &= !0u64 << (span_end - base);
        }
        base += 64;
    }

    if base < len {
        return portable::is_nfc_from::<COMPAT>(text, base);
    }
    true
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn nfd_compat_opt<const COMPAT: bool>(text: &str, out: &mut Option<String>) {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut written = 0usize;

    if len < 66 {
        portable::nfd_from::<COMPAT>(text, 0, out, &mut written);
        if let Some(s) = out.as_mut() {
            s.push_str(&text[written..]);
        }
        return;
    }

    let decomp_mask = if COMPAT {
        FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        FLAG_DECOMP
    };
    let limit = len - 66;
    let mut base = 0usize;

    'chunks: loop {
        let mut hit = find_next_hit::<true, COMPAT>(bytes, &mut base, limit);
        if hit == 0 {
            break;
        }

        while hit != 0 {
            let tz = hit.trailing_zeros() as usize;
            let pos = base + tz;
            // Inline algebraic fast path for NFD/NFKD once output buffer exists: keep sparse Cyrillic
            // (`й`/`Й`/`ё`/`Ё`) inline while routing Latin (`C3..C5`) to `stream_latin_nfd_avx512`.
            if let Some(s) = out.as_mut() {
                let b0 = unsafe { *bytes.get_unchecked(pos) };
                if b0 == 0xD0 && is_hard_nfd_boundary(bytes, pos + 2) {
                    let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
                    if b1 == 0xB9 || b1 == 0x99 {
                        let v = unsafe { s.as_mut_vec() };
                        if written < pos {
                            v.extend_from_slice(&bytes[written..pos]);
                        }
                        v.extend_from_slice(&[0xD0, b1 - 1, 0xCC, 0x86]);
                        written = pos + 2;
                        hit &= hit - 1;
                        continue;
                    }
                    if b1 == 0x81 {
                        let v = unsafe { s.as_mut_vec() };
                        if written < pos {
                            v.extend_from_slice(&bytes[written..pos]);
                        }
                        v.extend_from_slice(&[0xD0, 0x95, 0xCC, 0x88]);
                        written = pos + 2;
                        hit &= hit - 1;
                        continue;
                    }
                }
                if b0 == 0xD1
                    && unsafe { *bytes.get_unchecked(pos + 1) } == 0x91
                    && is_hard_nfd_boundary(bytes, pos + 2)
                {
                    let v = unsafe { s.as_mut_vec() };
                    if written < pos {
                        v.extend_from_slice(&bytes[written..pos]);
                    }
                    v.extend_from_slice(&[0xD0, 0xB5, 0xCC, 0x88]);
                    written = pos + 2;
                    hit &= hit - 1;
                    continue;
                }
            }
            // Inline zero-lookup affine Fullwidth ASCII (`U+FF01..=U+FF5E` -> `0x21..=0x7E`) &
            // `U+3000` -> `0x20` for isolated NFKD hits (zero `prop_id`, zero `compat_table` lookup!).
            if COMPAT && tz + 3 < 64 && ((hit >> (tz + 3)) & 1) == 0 {
                let b0 = unsafe { *bytes.get_unchecked(pos) };
                if b0 == 0xEF {
                    let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
                    let b2 = unsafe { *bytes.get_unchecked(pos + 2) };
                    if (b1 == 0xBC && b2 >= 0x81) || (b1 == 0xBD && b2 <= 0x9E) {
                        let s = out.get_or_insert_with(|| {
                            let mut s = String::with_capacity(len + len / 4 + 32);
                            s.push_str(&text[..pos]);
                            written = pos;
                            s
                        });
                        let v = unsafe { s.as_mut_vec() };
                        if written < pos {
                            v.extend_from_slice(&bytes[written..pos]);
                        }
                        v.push(((b1 << 6) | (b2 & 0x3F)).wrapping_add(0x20));
                        written = pos + 3;
                        hit &= hit - 1;
                        continue;
                    }
                } else if b0 == 0xE3
                    && unsafe { *bytes.get_unchecked(pos + 1) == 0x80 && *bytes.get_unchecked(pos + 2) == 0x80 }
                {
                    let s = out.get_or_insert_with(|| {
                        let mut s = String::with_capacity(len + len / 4 + 32);
                        s.push_str(&text[..pos]);
                        written = pos;
                        s
                    });
                    let v = unsafe { s.as_mut_vec() };
                    if written < pos {
                        v.extend_from_slice(&bytes[written..pos]);
                    }
                    v.push(0x20);
                    written = pos + 3;
                    hit &= hit - 1;
                    continue;
                }
            }
            let (c, next_pos) = decode_utf8(bytes, pos);
            let id = prop_id(c);
            let calm = if COMPAT { is_nfkd_calm(id) } else { is_nfd_calm(id) };
            if calm {
                hit &= hit - 1;
                continue;
            }
            let next_rel = next_pos - base;
            if next_rel < 64 && ((hit >> next_rel) & 1) == 0 {
                // Isolated NFD/NFKD-hot char (`next_pos` is proven calm by `hit`!).
                let (_, flags) = prop_meta(id);
                if (flags & decomp_mask) == 0 {
                    // Isolated non-decomp mark (`ccc > 0`): already NFD/NFKD!
                    hit &= hit - 1;
                    continue;
                }
                if c.wrapping_sub(0xC0) >= 192
                    && c != 0x01A0
                    && c != 0x01A1
                    && c != 0x01AF
                    && c != 0x01B0
                    && c.wrapping_sub(0x0380) >= 128
                    && c.wrapping_sub(0x1EA0) >= 90
                    && c.wrapping_sub(S_BASE) >= S_COUNT
                    && c.wrapping_sub(0x3040) >= 0xC0
                {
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
                let new_pos = normalize_nfd_dirty_run::<COMPAT, TIER_WIDE>(text, pos, next_pos, out, &mut written);
                if new_pos >= base + 64 {
                    base = new_pos;
                    continue 'chunks;
                }
                hit &= !0u64 << (new_pos - base);
                continue;
            }
            let (span_end, already_ok) = verify_nfd_span::<COMPAT>(bytes, id, next_pos);
            let new_pos = if !already_ok {
                normalize_nfd_dirty_run::<COMPAT, TIER_WIDE>(text, pos, span_end, out, &mut written)
            } else {
                span_end
            };
            if new_pos >= base + 64 {
                base = new_pos;
                continue 'chunks;
            }
            hit &= !0u64 << (new_pos - base);
        }
        base += 64;
    }

    if base < len {
        portable::nfd_from::<COMPAT>(text, base, out, &mut written);
    }

    if let Some(s) = out.as_mut() {
        s.push_str(&text[written..]);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
pub(crate) fn nfd_compat<const COMPAT: bool>(text: &str) -> Cow<'_, str> {
    if let Some(proven) = short_proven::<true, COMPAT>(text) {
        if proven {
            return Cow::Borrowed(text);
        }
        let mut out: Option<String> = None;
        let mut written = 0usize;
        portable::nfd_from::<COMPAT>(text, 0, &mut out, &mut written);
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
pub(crate) fn nfd_compat_into<const COMPAT: bool>(text: &str, dst: &mut String) {
    if let Some(proven) = short_proven::<true, COMPAT>(text) {
        if proven {
            dst.push_str(text);
            return;
        }
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        let mut written = 0usize;
        portable::nfd_from::<COMPAT>(text, 0, &mut out, &mut written);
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
pub(crate) fn is_nfd_compat<const COMPAT: bool>(text: &str) -> bool {
    if let Some(proven) = short_proven::<true, COMPAT>(text) {
        return proven || portable::is_nfd_from::<COMPAT>(text, 0);
    }
    let bytes = text.as_bytes();
    let len = bytes.len();
    if len < 66 {
        return portable::is_nfd_from::<COMPAT>(text, 0);
    }

    let decomp_mask = if COMPAT {
        FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        FLAG_DECOMP
    };
    let limit = len - 66;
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
            if next_rel < 64 && ((hit >> next_rel) & 1) == 0 {
                let (_, flags) = prop_meta(id);
                if (flags & decomp_mask) != 0 {
                    return false;
                }
                hit &= hit - 1;
                continue;
            }
            let (span_end, already_ok) = verify_nfd_span::<COMPAT>(bytes, id, next_pos);
            if !already_ok {
                return false;
            }
            if span_end >= base + 64 {
                base = span_end;
                continue 'chunks;
            }
            hit &= !0u64 << (span_end - base);
        }
        base += 64;
    }

    if base < len {
        return portable::is_nfd_from::<COMPAT>(text, base);
    }
    true
}
