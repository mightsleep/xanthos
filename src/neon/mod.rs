//! AArch64 NEON backend (16-byte vectors with 64 B/iter unrolled scanning, 2-instruction
//! `vqtbl4q_u8` Stage-1 lookup, overlapped short-string scanner, NFD/NFC sticky scanners,
//! and full-vector NEON streaming rewrite kernels for Hangul, Arabic, Tamil, Greek, Kana,
//! Latin, and Vietnamese).

mod arabic;
mod greek;
mod hangul;
mod scan;
mod stream;
mod tamil;
mod viet;

use alloc::borrow::Cow;
use alloc::string::String;
use core::arch::aarch64::*;

pub(crate) use arabic::stream_arabic_nfc_neon;
pub(crate) use greek::{stream_greek_nfc_neon, stream_greek_nfd_neon};
pub(crate) use hangul::{stream_hangul_nfc_neon, stream_hangul_nfd_neon};
use scan::*;
pub(crate) use stream::{stream_kana_nfc_neon, stream_kana_nfd_neon, stream_latin_nfc_neon, stream_latin_nfd_neon};
pub(crate) use tamil::stream_tamil_nfc_neon;
pub(crate) use viet::stream_viet_nfd_neon;

use crate::dirty::*;
use crate::portable;
use crate::tables::*;

// ---------------------------------------------------------------- NEON primitives

#[inline(always)]
fn b(x: u8) -> uint8x16_t {
    unsafe { vdupq_n_u8(x) }
}

#[inline(always)]
unsafe fn vld(p: *const u8) -> uint8x16_t {
    unsafe { vld1q_u8(p) }
}

/// True (`0xFF` lane) iff `a.wrapping_sub(lo) <= len` (2 native unsigned NEON instructions).
#[inline(always)]
fn in_range_u8(a: uint8x16_t, lo: u8, len: u8) -> uint8x16_t {
    unsafe { vcleq_u8(vsubq_u8(a, b(lo)), b(len)) }
}

/// True (`0xFF` lane) iff `a.wrapping_sub(lo) > len` (2 native unsigned NEON instructions).
#[inline(always)]
fn out_range_u8(a: uint8x16_t, lo: u8, len: u8) -> uint8x16_t {
    unsafe { vcgtq_u8(vsubq_u8(a, b(lo)), b(len)) }
}

/// Fast zero test using `umaxp` (`vpmaxq_u32` + single `fmov x, d`): 2× faster RThr on
/// Neoverse-N1 and 33% lower latency on Neoverse-V2 than cross-lane `umaxv`.
#[inline(always)]
fn is_zero(v: uint8x16_t) -> bool {
    unsafe {
        let u = vreinterpretq_u32_u8(v);
        vgetq_lane_u64(vreinterpretq_u64_u32(vpmaxq_u32(u, u)), 0) == 0
    }
}

/// Returns the index (`0..16`) of the first `0xFF` byte lane in a `0xFF`/`0x00` mask using the
/// `simdutf` `shrn #4` 4-bit-per-lane trick (2 instructions, 0 constant registers, 3× lower
/// latency than `movemask_16`).
#[inline(always)]
fn first_hit_16(v: uint8x16_t) -> Option<usize> {
    let m = unsafe { vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(v))), 0) };
    if m != 0 {
        Some((m.trailing_zeros() >> 2) as usize)
    } else {
        None
    }
}

/// Fast pure-ASCII test (`all bytes < 0x80`) using a single `umaxv`.
#[inline(always)]
fn is_ascii(v: uint8x16_t) -> bool {
    unsafe { vmaxvq_u8(v) < 0x80 }
}

static BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// Packs the high bit of every `0xFF`/`0x00` byte lane into a 16-bit mask (single GPR transfer).
#[inline(always)]
fn movemask_16(v: uint8x16_t) -> u16 {
    unsafe {
        let m = vandq_u8(v, vld1q_u8(BIT_WEIGHTS.as_ptr()));
        let p1 = vpaddq_u8(m, m);
        let p2 = vpaddq_u8(p1, p1);
        let p3 = vpaddq_u8(p2, p2);
        vgetq_lane_u16(vreinterpretq_u16_u8(p3), 0)
    }
}

/// Packs the high bit of any byte vector (even non-`0xFF`/`0x00` bytes) into a 16-bit mask.
#[inline(always)]
fn msb_mask_16(v: uint8x16_t) -> u16 {
    unsafe { movemask_16(vcltq_s8(vreinterpretq_s8_u8(v), vdupq_n_s8(0))) }
}

/// Builds a 64-byte `vqtbl4q_u8` lookup table from a 64-bit `HOT_BITS_*` mask (`0xFF` = hot).
const fn hot_lut_64(bits: u64) -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut k = 0;
    while k < 64 {
        if ((bits >> k) & 1) != 0 {
            t[k] = 0xFF;
        }
        k += 1;
    }
    t
}

#[repr(align(16))]
struct HotLut([u8; 64]);

static HOT_LUT_NFC: HotLut = HotLut(hot_lut_64(HOT_BITS_NFC));
static HOT_LUT_NFD: HotLut = HotLut(hot_lut_64(HOT_BITS_NFD));
static HOT_LUT_NFKC: HotLut = HotLut(hot_lut_64(HOT_BITS_NFKC));
static HOT_LUT_NFKD: HotLut = HotLut(hot_lut_64(HOT_BITS_NFKD));

#[inline(always)]
fn load_hot_tbl<const NFD: bool, const COMPAT: bool>() -> uint8x16x4_t {
    let lut = match (NFD, COMPAT) {
        (false, false) => &HOT_LUT_NFC.0,
        (true, false) => &HOT_LUT_NFD.0,
        (false, true) => &HOT_LUT_NFKC.0,
        (true, true) => &HOT_LUT_NFKD.0,
    };
    unsafe { vld1q_u8_x4(lut.as_ptr()) }
}

/// Stage-1 64-entry `hot_lead` lookup in 2 NEON instructions (`sub` + `tbl`):
/// `0xC0..=0xFF` maps to `0..=63` (looked up in `tbl`), while `0x00..=0xBF` wraps to `>= 64`
/// and `vqtbl4q_u8` zeroes out-of-range indices automatically.
#[inline(always)]
fn hot_lead_vec(v0: uint8x16_t, c0: uint8x16_t, tbl: uint8x16x4_t) -> uint8x16_t {
    unsafe { vqtbl4q_u8(tbl, vsubq_u8(v0, c0)) }
}

const SHORT_MAX: usize = 64;

#[repr(align(16))]
struct ShortBuf([u8; 96]);

#[inline(always)]
fn short_stage2_64<const NFD: bool, const COMPAT: bool>(tmp: &ShortBuf, len: usize) -> usize {
    let hot_tbl = load_hot_tbl::<NFD, COMPAT>();
    let c0 = b(0xC0);
    let tp = tmp.0.as_ptr();
    let chunks = len.div_ceil(16);
    debug_assert!((1..=4).contains(&chunks));

    unsafe {
        let mut hits = [Stage2Hit16::empty(b(0)); 4];
        for (k, slot) in hits.iter_mut().take(chunks).enumerate() {
            let p = tp.add(4 + k * 16);
            let v = vld(p);
            let m = movemask_16(hot_lead_vec(v, c0, hot_tbl));
            *slot = if m != 0 {
                stage2_eval_16::<NFD, COMPAT>(v, p, m)
            } else {
                Stage2Hit16::empty(v)
            };
        }
        for k in 0..chunks {
            if hits[k].raw == 0 {
                continue;
            }
            let prev_raw = if k > 0 { hits[k - 1].raw } else { 0 };
            let next_raw = if k + 1 < chunks { hits[k + 1].raw } else { 0 };
            let f = stage2_filter_16::<NFD>(tp, 4 + k * 16, &hits[k], prev_raw, next_raw);
            if f != 0 {
                return k * 16 + f.trailing_zeros() as usize;
            }
        }
    }
    len
}

/// Branchless-leaning NEON + 64-bit SWAR scanner for short strings (`0..=64 B`).
/// Returns `bytes.len()` if proven already normalized, or the byte offset of the first Stage-2 hit.
#[inline(always)]
fn short_scan_64<const NFD: bool, const COMPAT: bool>(bytes: &[u8]) -> usize {
    let len = bytes.len();
    debug_assert!(len <= SHORT_MAX);
    if len == 0 {
        return 0;
    }
    let p = bytes.as_ptr();
    unsafe {
        if len >= 32 {
            let v0 = vld(p);
            let v1 = vld(p.add(16));
            let v2 = vld(p.add(len - 32));
            let v3 = vld(p.add(len - 16));
            if is_ascii(vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3))) {
                return len;
            }
            let hot_tbl = load_hot_tbl::<NFD, COMPAT>();
            let c0 = b(0xC0);
            let h = vorrq_u8(
                vorrq_u8(hot_lead_vec(v0, c0, hot_tbl), hot_lead_vec(v1, c0, hot_tbl)),
                vorrq_u8(hot_lead_vec(v2, c0, hot_tbl), hot_lead_vec(v3, c0, hot_tbl)),
            );
            if is_zero(h) {
                return len;
            }
            let mut tmp = ShortBuf([0u8; 96]);
            let dp = tmp.0.as_mut_ptr();
            vst1q_u8(dp.add(4), v0);
            vst1q_u8(dp.add(20), v1);
            vst1q_u8(dp.add(4 + len - 32), v2);
            vst1q_u8(dp.add(4 + len - 16), v3);
            short_stage2_64::<NFD, COMPAT>(&tmp, len)
        } else if len >= 16 {
            let v0 = vld(p);
            let v1 = vld(p.add(len - 16));
            if is_ascii(vorrq_u8(v0, v1)) {
                return len;
            }
            let hot_tbl = load_hot_tbl::<NFD, COMPAT>();
            let c0 = b(0xC0);
            if is_zero(vorrq_u8(hot_lead_vec(v0, c0, hot_tbl), hot_lead_vec(v1, c0, hot_tbl))) {
                return len;
            }
            let mut tmp = ShortBuf([0u8; 96]);
            let dp = tmp.0.as_mut_ptr();
            vst1q_u8(dp.add(4), v0);
            vst1q_u8(dp.add(4 + len - 16), v1);
            short_stage2_64::<NFD, COMPAT>(&tmp, len)
        } else {
            let (w0, w1) = if len >= 8 {
                (portable::read_u64_le(bytes, 0), portable::read_u64_le(bytes, len - 8))
            } else {
                (portable::load_partial_u64(p, len), 0u64)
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
            let dp = tmp.0.as_mut_ptr();
            (dp.add(4) as *mut u64).write_unaligned(w0.to_le());
            if len >= 8 {
                (dp.add(4 + len - 8) as *mut u64).write_unaligned(w1.to_le());
            }
            short_stage2_64::<NFD, COMPAT>(&tmp, len)
        }
    }
}

/// Fast overlapped NEON Stage-0/1 check for the `1..=17 B` tail after the main 16 B loop.
#[inline(always)]
fn tail_is_stage1_calm<const NFD: bool, const COMPAT: bool>(bytes: &[u8], base: usize) -> bool {
    let len = bytes.len();
    let rem = len - base;
    if rem > 17 || len < 18 {
        return false;
    }
    let p = bytes.as_ptr();
    let hot_tbl = load_hot_tbl::<NFD, COMPAT>();
    let c0 = b(0xC0);
    unsafe {
        if rem <= 16 {
            let shift = base - (len - 16);
            let v = vld(p.add(len - 16));
            if (msb_mask_16(v) >> shift) == 0 {
                return true;
            }
            return (movemask_16(hot_lead_vec(v, c0, hot_tbl)) >> shift) == 0;
        }
        // `rem == 17` (`base == len - 17`): two overlapped 16 B loads cover `[base..len)`.
        let v0 = vld(p.add(base));
        let v1 = vld(p.add(len - 16));
        if is_ascii(vorrq_u8(v0, v1)) {
            return true;
        }
        is_zero(vorrq_u8(hot_lead_vec(v0, c0, hot_tbl), hot_lead_vec(v1, c0, hot_tbl)))
    }
}

// ---------------------------------------------------------------- Public entry points

fn nfc_compat_opt<const COMPAT: bool>(text: &str, out: &mut Out) {
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut written = 0usize;

    let limit = len - 18;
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
            if next_rel < 16 && ((hit >> next_rel) & 1) == 0 {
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
                        let new_pos = normalize_dirty_run::<COMPAT, TIER_NEON>(
                            text,
                            span_start,
                            next_pos,
                            known_comp,
                            out,
                            &mut written,
                        );
                        if new_pos >= base + 16 {
                            base = new_pos;
                            continue 'chunks;
                        }
                        hit &= !0u16 << (new_pos - base);
                        continue;
                    }
                }
            }
            let (span_start, span_end, already_norm) = verify_span::<COMPAT>(bytes, pos, c, id, next_pos);
            let new_pos = if !already_norm {
                normalize_dirty_run::<COMPAT, TIER_NEON>(text, span_start, span_end, None, out, &mut written)
            } else {
                span_end
            };
            if new_pos >= base + 16 {
                base = new_pos;
                continue 'chunks;
            }
            hit &= !0u16 << (new_pos - base);
        }
        base += 16;
    }

    if base < len && !tail_is_stage1_calm::<false, COMPAT>(bytes, base) {
        portable::nfc_from::<COMPAT>(text, base, out, &mut written);
    }

    if out.active {
        out.buf.push_str(&text[written..]);
    }
}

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

pub(crate) fn is_nfc_compat<const COMPAT: bool>(text: &str) -> bool {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<false, COMPAT>(text.as_bytes());
        return hit == text.len() || portable::is_nfc_from::<COMPAT>(text, hit);
    }
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let bytes = text.as_bytes();
    let len = bytes.len();
    let limit = len - 18;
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
            if next_rel < 16 && ((hit >> next_rel) & 1) == 0 {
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
            if span_end >= base + 16 {
                base = span_end;
                continue 'chunks;
            }
            hit &= !0u16 << (span_end - base);
        }
        base += 16;
    }

    if base < len && !tail_is_stage1_calm::<false, COMPAT>(bytes, base) {
        return portable::is_nfc_from::<COMPAT>(text, base);
    }
    true
}

fn nfd_compat_opt<const COMPAT: bool>(text: &str, out: &mut Option<String>) {
    let decomp_mask = if COMPAT {
        FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        FLAG_DECOMP
    };
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut written = 0usize;

    let limit = len - 18;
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
            if next_rel < 16 && ((hit >> next_rel) & 1) == 0 {
                let (_, flags) = prop_meta(id);
                if (flags & decomp_mask) == 0 {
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
                let new_pos = normalize_nfd_dirty_run::<COMPAT, TIER_NEON>(text, pos, next_pos, out, &mut written);
                if new_pos >= base + 16 {
                    base = new_pos;
                    continue 'chunks;
                }
                hit &= !0u16 << (new_pos - base);
                continue;
            }
            let (span_end, already_norm) = verify_nfd_span::<COMPAT>(bytes, id, next_pos);
            let new_pos = if !already_norm {
                normalize_nfd_dirty_run::<COMPAT, TIER_NEON>(text, pos, span_end, out, &mut written)
            } else {
                span_end
            };
            if new_pos >= base + 16 {
                base = new_pos;
                continue 'chunks;
            }
            hit &= !0u16 << (new_pos - base);
        }
        base += 16;
    }

    if base < len && !tail_is_stage1_calm::<true, COMPAT>(bytes, base) {
        portable::nfd_from::<COMPAT>(text, base, out, &mut written);
    }

    if let Some(s) = out.as_mut() {
        s.push_str(&text[written..]);
    }
}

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
    let limit = len - 18;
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
            if next_rel < 16 && ((hit >> next_rel) & 1) == 0 {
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
            if span_end >= base + 16 {
                base = span_end;
                continue 'chunks;
            }
            hit &= !0u16 << (span_end - base);
        }
        base += 16;
    }

    if base < len && !tail_is_stage1_calm::<true, COMPAT>(bytes, base) {
        return portable::is_nfd_from::<COMPAT>(text, base);
    }
    true
}
