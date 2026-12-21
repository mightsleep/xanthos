//! Full-vector AArch64 NEON Greek (`CE/CF` = `U+0380..=U+03FF`) `NFC <-> NFD/NFKD` streaming kernels.

use core::arch::aarch64::*;

use super::stream::{
    Align16, emit_exp2_32, emit_keep_32, hot_nibble_16, load_bit_weights, load_hot_nib, movemask_16x2_w,
    movemask_16x4_w, shift_up1_32,
};
use super::{b, in_range_u8, is_zero, vld};
use crate::dirty::*;
use crate::tables::*;

/// 16-byte `vqtbl1q_u8` rows of the 128-bit Greek bail set over `CE/CF 80..BF`, indexed by
/// `((b0 & 1) << 6) | (b1 & 63)`: `COMPAT = false` marks complex NFD chars (`meta == 2`),
/// `COMPAT = true` also marks NFKD-only compat (`meta == 1`).
const fn greek_bad_set16(compat: bool) -> Align16 {
    let mut t = [0u8; 16];
    let mut idx = 0usize;
    while idx < 128 {
        let meta = GREEK_NFD_META.0[idx];
        let dec = (meta & 0x80) != 0;
        let hit = !dec && (meta & if compat { 3 } else { 2 }) != 0;
        if hit {
            t[idx >> 3] |= 1 << (idx & 7);
        }
        idx += 1;
    }
    Align16(t)
}

static GREEK_BAD_SET: [Align16; 2] = [greek_bad_set16(false), greek_bad_set16(true)];

static BIT_LUT8: Align16 = Align16([1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0]);

/// Uppercase Greek tonos (`CE 91..A9` odd `b1` + `CC 81`), indexed by `(b1 >> 1) & 15`:
/// holds `out_b1 | (is_cf << 6)` (always `>= 0x80`) or `0` if non-composing.
static GREEK_81_UPPER: Align16 = {
    let mut t = [0u8; 16];
    t[(0x91 >> 1) & 15] = 0x86; // Α -> Ά (CE 86)
    t[(0x95 >> 1) & 15] = 0x88; // Ε -> Έ (CE 88)
    t[(0x97 >> 1) & 15] = 0x89; // Η -> Ή (CE 89)
    t[(0x99 >> 1) & 15] = 0x8A; // Ι -> Ί (CE 8A)
    t[(0x9F >> 1) & 15] = 0x8C; // Ο -> Ό (CE 8C)
    t[(0xA5 >> 1) & 15] = 0x8E; // Υ -> Ύ (CE 8E)
    t[(0xA9 >> 1) & 15] = 0x8F; // Ω -> Ώ (CE 8F)
    Align16(t)
};

/// Lowercase Greek tonos (`CE B1..BF` / `CF 85, 89` odd `b1` + `CC 81`), indexed by `(b1 >> 1) & 15`:
/// holds `out_b1 | (is_cf << 6)` (always `>= 0x80`) or `0` if non-composing.
static GREEK_81_LOWER: Align16 = {
    let mut t = [0u8; 16];
    t[(0xB1 >> 1) & 15] = 0xAC; // α -> ά (CE AC)
    t[(0xB5 >> 1) & 15] = 0xAD; // ε -> έ (CE AD)
    t[(0xB7 >> 1) & 15] = 0xAE; // η -> ή (CE AE)
    t[(0xB9 >> 1) & 15] = 0xAF; // ι -> ί (CE AF)
    t[(0xBF >> 1) & 15] = 0xCC; // ο -> ό (CF 8C = 0x8C | 0x40)
    t[(0x85 >> 1) & 15] = 0xCD; // υ -> ύ (CF 8D = 0x8D | 0x40)
    t[(0x89 >> 1) & 15] = 0xCE; // ω -> ώ (CF 8E = 0x8E | 0x40)
    Align16(t)
};

/// Greek NFD Group A (`CE 80..8F`), indexed by `b1 & 15`: holds base `out_b1` (`>= 0x91`, `out_b0 = CE`, `mark = 81`) or `0`.
static GREEK_NFD_A: Align16 = {
    let mut t = [0u8; 16];
    t[0x6] = 0x91; // Ά -> Α + 81
    t[0x8] = 0x95; // Έ -> Ε + 81
    t[0x9] = 0x97; // Ή -> Η + 81
    t[0xA] = 0x99; // Ί -> Ι + 81
    t[0xC] = 0x9F; // Ό -> Ο + 81
    t[0xE] = 0xA5; // Ύ -> Υ + 81
    t[0xF] = 0xA9; // Ώ -> Ω + 81
    Align16(t)
};

/// Greek NFD Group B: slots `0..=4` hold `CF 8A..8E` (indexed by `(b1 & 15) - 10`), slots `10..=15`
/// hold `CE AA..AF` (indexed by `b1 & 15`). `out_b0 = CF` iff `out_b1 < 0x90`, `mark = 88` iff `(b1 & 0xDE) == 0x8A`.
static GREEK_NFD_B: Align16 = {
    let mut t = [0u8; 16];
    t[0] = 0xB9; // CF 8A ϊ -> CE B9 + 88
    t[1] = 0x85; // CF 8B ϋ -> CF 85 + 88
    t[2] = 0xBF; // CF 8C ό -> CE BF + 81
    t[3] = 0x85; // CF 8D ύ -> CF 85 + 81
    t[4] = 0x89; // CF 8E ώ -> CF 89 + 81
    t[10] = 0x99; // CE AA Ϊ -> CE 99 + 88
    t[11] = 0xA5; // CE AB Ϋ -> CE A5 + 88
    t[12] = 0xB1; // CE AC ά -> CE B1 + 81
    t[13] = 0xB5; // CE AD έ -> CE B5 + 81
    t[14] = 0xB7; // CE AE ή -> CE B7 + 81
    t[15] = 0xB9; // CE AF ί -> CE B9 + 81
    Align16(t)
};

// Exhaustive compile-time proof over all 128 Greek `CE/CF 80..BF` code points.
const _: () = {
    let mut idx = 0usize;
    while idx < 128 {
        let b0 = 0xCEu8 + (idx >> 6) as u8;
        let b1 = 0x80u8 | (idx & 63) as u8;

        let mut out_b1 = 0u8;
        let mut in_b = false;
        if b0 == 0xCE && (b1 & 0xF0) == 0x80 {
            out_b1 = GREEK_NFD_A.0[(b1 & 15) as usize];
        } else if b0 == 0xCE && b1 >= 0xAA && b1 <= 0xAF {
            out_b1 = GREEK_NFD_B.0[(b1 & 15) as usize];
            in_b = true;
        } else if b0 == 0xCF && b1 >= 0x8A && b1 <= 0x8E {
            out_b1 = GREEK_NFD_B.0[((b1 & 15) - 10) as usize];
            in_b = true;
        }
        let meta = GREEK_NFD_META.0[idx];
        if (meta & 0x80) != 0 {
            assert!(out_b1 >= 0x80);
            assert!(out_b1 == GREEK_NFD_B1.0[idx]);
            let is_cf = out_b1 < 0x90;
            assert!(is_cf == ((meta & 0x40) != 0));
            let mark = if in_b && (b1 & 0xDE) == 0x8A { 0x88u8 } else { 0x81u8 };
            assert!(mark == (meta & 0xBF));
        } else {
            assert!(out_b1 == 0);
        }

        let is_odd = (b1 & 1) != 0;
        let is_upper = idx >= 0x11 && idx <= 0x29;
        let is_lower = idx >= 0x31 && idx <= 0x49;
        let nib = ((b1 >> 1) & 15) as usize;
        let c81 = if (idx & 0xFE) == 0x4A {
            0x90 + ((b1 & 1) << 5)
        } else if is_odd && is_upper {
            GREEK_81_UPPER.0[nib]
        } else if is_odd && is_lower {
            GREEK_81_LOWER.0[nib]
        } else {
            0
        };
        assert!(c81 == GREEK_NFC_81.0[idx]);

        let low_case = idx > 0x30;
        let idx_u = if low_case { idx - 0x20 } else { idx };
        let c88 = if idx_u == 0x19 {
            0xAA + if low_case { 0x20 } else { 0 }
        } else if idx_u == 0x25 {
            0xAB + if low_case { 0x20 } else { 0 }
        } else {
            0
        };
        assert!(c88 == GREEK_NFC_88.0[idx]);

        let mut c = 0usize;
        while c < 2 {
            let bad = ((GREEK_BAD_SET[c].0[idx >> 3] >> (idx & 7)) & 1) != 0;
            assert!(bad == ((meta & 0x80) == 0 && (meta & (2 + c as u8)) != 0));
            if c81 != 0 || c88 != 0 {
                assert!(!bad);
            }
            c += 1;
        }
        idx += 1;
    }
};

#[inline(always)]
fn greek_bad_mask(bad_set: uint8x16_t, blut: uint8x16_t, lead: uint8x16_t, trail: uint8x16_t) -> uint8x16_t {
    unsafe {
        let row = vorrq_u8(
            vandq_u8(vshrq_n_u8::<3>(trail), b(7)),
            vshlq_n_u8::<3>(vandq_u8(lead, b(1))),
        );
        let bit = vqtbl1q_u8(blut, vandq_u8(trail, b(7)));
        vtstq_u8(vqtbl1q_u8(bad_set, row), bit)
    }
}

/// Full-vector AArch64 NEON Greek (`CE/CF` = `U+0380..=U+03FF`) `NFC -> NFD/NFKD` streaming kernel:
/// 32 B/iter, expanding every simple accented Greek vowel `2 B -> 4 B` using 1-reg `vqtbl1q_u8`
/// lookups, a single `movemask_16x4_w` (1 V→GPR transfer per 32 B!), and `emit_exp2_32`.
#[inline(never)]
pub(crate) fn stream_greek_nfd_neon<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;

    let (col, row) = load_hot_nib::<true, COMPAT>();
    let w = load_bit_weights();
    let bad_set = unsafe { vld1q_u8(GREEK_BAD_SET[COMPAT as usize].0.as_ptr()) };
    let tbl_a = unsafe { vld1q_u8(GREEK_NFD_A.0.as_ptr()) };
    let tbl_b = unsafe { vld1q_u8(GREEK_NFD_B.0.as_ptr()) };
    let blut = unsafe { vld1q_u8(BIT_LUT8.0.as_ptr()) };
    let c0f = b(0x0F);
    let c_ce = b(0xCE);
    let c_cc = b(0xCC);
    let zero = b(0);
    let zero_s = unsafe { vdupq_n_s8(0) };

    // Carry from lane 31 of the previous 32 B block when a decomposing Greek char straddles blocks.
    let mut prev_mark = zero;
    let mut d = dst.dst;
    let mut end = dst.end;

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn eval_nfd_half(
        v0: uint8x16_t,
        v1: uint8x16_t,
        col: uint8x16_t,
        row: uint8x16_t,
        bad_set: uint8x16_t,
        tbl_a: uint8x16_t,
        tbl_b: uint8x16_t,
        blut: uint8x16_t,
        c0f: uint8x16_t,
        c_ce: uint8x16_t,
        zero_s: int8x16_t,
    ) -> (uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t) {
        unsafe {
            let hot = hot_nibble_16(v0, col, row, c0f);
            let grk = vceqq_u8(vandq_u8(v0, b(0xFE)), c_ce);
            let grk_ok = vbicq_u8(grk, greek_bad_mask(bad_set, blut, v0, v1));
            let bad = vbicq_u8(hot, grk_ok);

            let v1_lo = vandq_u8(v1, c0f);
            let is_ce = vceqq_u8(v0, c_ce);
            let is_cf = vceqq_u8(v0, b(0xCF));
            let in_a = vandq_u8(is_ce, vceqq_u8(vandq_u8(v1, b(0xF0)), b(0x80)));
            let in_ce_a = vandq_u8(is_ce, in_range_u8(v1, 0xAA, 5));
            let in_cf_8 = vandq_u8(is_cf, in_range_u8(v1, 0x8A, 4));
            let in_b = vorrq_u8(in_ce_a, in_cf_8);

            let b1_a = vandq_u8(in_a, vqtbl1q_u8(tbl_a, v1_lo));
            let idx_b = vsubq_u8(v1_lo, vandq_u8(in_cf_8, b(10)));
            let b1_b = vandq_u8(in_b, vqtbl1q_u8(tbl_b, idx_b));
            let out_b1 = vorrq_u8(b1_a, b1_b);
            let is_dec = vcltq_s8(vreinterpretq_s8_u8(out_b1), zero_s);

            let out_cf = vcltq_u8(out_b1, b(0x90));
            let out_b0 = vsubq_u8(c_ce, out_cf);

            let is_dial = vandq_u8(in_b, vceqq_u8(vandq_u8(v1, b(0xDE)), b(0x8A)));
            let mark_lead = vandq_u8(is_dec, vaddq_u8(b(0x81), vandq_u8(is_dial, b(7))));
            (bad, is_dec, out_b0, out_b1, mark_lead)
        }
    }

    while i + 33 <= len {
        if (end as usize - d as usize) < 80 {
            dst.dst = d;
            dst.grow(80);
            d = dst.dst;
            end = dst.end;
        }
        unsafe {
            // SAFETY: `i + 33 <= len`, so `i..i+33` are all in bounds.
            let p = ptr.add(i);
            let v0_lo = vld(p);
            let v0_hi = vld(p.add(16));
            let v1_lo = vextq_u8::<1>(v0_lo, v0_hi);
            let v1_hi = vld(p.add(17));

            let (bad_lo, dec_lo, b0_lo, b1_lo, ml_lo) =
                eval_nfd_half(v0_lo, v1_lo, col, row, bad_set, tbl_a, tbl_b, blut, c0f, c_ce, zero_s);
            let (bad_hi, dec_hi, b0_hi, b1_hi, ml_hi) =
                eval_nfd_half(v0_hi, v1_hi, col, row, bad_set, tbl_a, tbl_b, blut, c0f, c_ce, zero_s);

            let (mt_lo, mt_hi) = shift_up1_32(ml_lo, ml_hi, prev_mark);
            let tr_lo = vcltq_s8(vreinterpretq_s8_u8(mt_lo), zero_s);
            let tr_hi = vcltq_s8(vreinterpretq_s8_u8(mt_hi), zero_s);
            let is2_lo = vorrq_u8(dec_lo, tr_lo);
            let is2_hi = vorrq_u8(dec_hi, tr_hi);

            let packed = movemask_16x4_w(bad_lo, bad_hi, is2_lo, is2_hi, w);
            if (packed as u32) != 0 {
                break;
            }
            prev_mark = ml_hi;
            let is2_mask = (packed >> 32) as u32;
            if is2_mask == 0 {
                vst1q_u8(d, v0_lo);
                vst1q_u8(d.add(16), v0_hi);
                d = d.add(32);
            } else {
                let lo0 = vbslq_u8(tr_lo, c_cc, vbslq_u8(dec_lo, b0_lo, v0_lo));
                let lo1 = vbslq_u8(tr_hi, c_cc, vbslq_u8(dec_hi, b0_hi, v0_hi));
                let hi0 = vbslq_u8(tr_lo, mt_lo, b1_lo);
                let hi1 = vbslq_u8(tr_hi, mt_hi, b1_hi);
                // SAFETY: at least 80 B are reserved at `d`.
                d = emit_exp2_32(lo0, lo1, hi0, hi1, is2_mask, d);
            }
        }
        i += 32;
    }

    (i, d) = unsafe { greek_nfd_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// Full-vector AArch64 NEON Greek (`CE/CF xx + CC 81/88 -> CE/CF yy`) `NFD -> NFC/NFKC` streaming kernel:
/// fixed 28 B/iter stride (`q = i - 3`, owning lanes `3..31`), branchless tonos + dialytika ALU,
/// 2 V→GPR transfers per 28 B block (`movemask_16x4_w` + `movemask_16x2_w`), and `PACK8` contraction.
#[inline(never)]
pub(crate) fn stream_greek_nfc_neon<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const OWN_28: u32 = ((1u32 << 28) - 1) << 3;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 3 || i >= len || unsafe { *ptr.add(i) } == 0xCC {
        return;
    }

    let (col, row) = load_hot_nib::<false, COMPAT>();
    let w = load_bit_weights();
    let bad_set = unsafe { vld1q_u8(GREEK_BAD_SET[COMPAT as usize].0.as_ptr()) };
    let t81_hi = unsafe { vld1q_u8(GREEK_81_UPPER.0.as_ptr()) };
    let t81_lo = unsafe { vld1q_u8(GREEK_81_LOWER.0.as_ptr()) };
    let blut = unsafe { vld1q_u8(BIT_LUT8.0.as_ptr()) };
    let c0f = b(0x0F);
    let c_ce = b(0xCE);
    let c_cc = b(0xCC);
    let zero = b(0);
    let zero_s = unsafe { vdupq_n_s8(0) };

    let mut d = dst.dst;
    let mut end = dst.end;

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn eval_nfc_half(
        v: uint8x16_t,
        p1: uint8x16_t,
        p2: uint8x16_t,
        p3: uint8x16_t,
        col: uint8x16_t,
        row: uint8x16_t,
        bad_set: uint8x16_t,
        t81_hi: uint8x16_t,
        t81_lo: uint8x16_t,
        blut: uint8x16_t,
        c0f: uint8x16_t,
        c_ce: uint8x16_t,
        c_cc: uint8x16_t,
        zero_s: int8x16_t,
    ) -> (uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t) {
        unsafe {
            let hot = hot_nibble_16(v, col, row, c0f);
            let cc_v = vceqq_u8(v, c_cc);
            let grk = vceqq_u8(vandq_u8(v, b(0xFE)), c_ce);
            let grk_ok = vbicq_u8(grk, greek_bad_mask(bad_set, blut, v, p1));
            let bad_v = vbicq_u8(hot, vorrq_u8(cc_v, grk_ok));

            let cand = vandq_u8(grk, vceqq_u8(p2, c_cc));
            let idx7 = vorrq_u8(vandq_u8(p1, b(0x3F)), vandq_u8(vshlq_n_u8::<6>(v), b(0x40)));

            // `CC 81` (tonos): 2× 1-reg `vqtbl1q_u8` + `ϊ/ϋ` (`idx7 = 0x4A/0x4B`) -> `CE 90/B0`.
            let is_odd = vtstq_u8(p1, b(1));
            let is_upper = in_range_u8(idx7, 0x11, 0x18);
            let is_lower = in_range_u8(idx7, 0x31, 0x18);
            let nib = vandq_u8(vshrq_n_u8::<1>(p1), c0f);
            let v81_main = vandq_u8(
                is_odd,
                vorrq_u8(
                    vandq_u8(is_upper, vqtbl1q_u8(t81_hi, nib)),
                    vandq_u8(is_lower, vqtbl1q_u8(t81_lo, nib)),
                ),
            );
            let is_dial_lo = vceqq_u8(vandq_u8(idx7, b(0xFE)), b(0x4A));
            let v81_dial = vandq_u8(is_dial_lo, vorrq_u8(b(0x90), vandq_u8(vshlq_n_u8::<5>(p1), b(0x20))));
            let r81 = vandq_u8(vandq_u8(cand, vceqq_u8(p3, b(0x81))), vorrq_u8(v81_main, v81_dial));
            let p3_88 = vandq_u8(cand, vceqq_u8(p3, b(0x88)));
            let _ = zero_s;
            (r81, p3_88, idx7, cc_v, bad_v)
        }
    }

    #[inline(always)]
    fn dialytika_16(p3_88: uint8x16_t, idx7: uint8x16_t) -> uint8x16_t {
        unsafe {
            let low_case = vcgtq_u8(idx7, b(0x30));
            let idx_u = vsubq_u8(idx7, vandq_u8(low_case, b(0x20)));
            let is_iota = vceqq_u8(idx_u, b(0x19));
            let is_ups = vceqq_u8(idx_u, b(0x25));
            let v88 = vandq_u8(
                vorrq_u8(is_iota, is_ups),
                vaddq_u8(vsubq_u8(b(0xAA), is_ups), vandq_u8(low_case, b(0x20))),
            );
            vandq_u8(p3_88, v88)
        }
    }

    while i + 32 <= len {
        if (end as usize - d as usize) < 48 {
            dst.dst = d;
            dst.grow(48);
            d = dst.dst;
            end = dst.end;
        }
        unsafe {
            // SAFETY: `3 <= i` and `i + 32 <= len`, so `i-3..i+32` are all in bounds.
            let q = ptr.add(i - 3);
            let v_lo = vld(q);
            let v_hi = vld(q.add(16));
            let p1_lo = vextq_u8::<1>(v_lo, v_hi);
            let p2_lo = vextq_u8::<2>(v_lo, v_hi);
            let p3_lo = vextq_u8::<3>(v_lo, v_hi);
            let p1_hi = vld(q.add(17));
            let p2_hi = vld(q.add(18));
            let p3_hi = vld(q.add(19));

            let (mut res_lo, p88_lo, idx_lo, cc_lo, bad_lo) = eval_nfc_half(
                v_lo, p1_lo, p2_lo, p3_lo, col, row, bad_set, t81_hi, t81_lo, blut, c0f, c_ce, c_cc, zero_s,
            );
            let (mut res_hi, p88_hi, idx_hi, cc_hi, bad_hi) = eval_nfc_half(
                v_hi, p1_hi, p2_hi, p3_hi, col, row, bad_set, t81_hi, t81_lo, blut, c0f, c_ce, c_cc, zero_s,
            );
            // `CC 88` (dialytika) is rare (< 1% of Modern Greek blocks): skip 22 vector ALU ops when absent.
            if !is_zero(vorrq_u8(p88_lo, p88_hi)) {
                res_lo = vorrq_u8(res_lo, dialytika_16(p88_lo, idx_lo));
                res_hi = vorrq_u8(res_hi, dialytika_16(p88_hi, idx_hi));
            }
            let comp_lo = vcltq_s8(vreinterpretq_s8_u8(res_lo), zero_s);
            let comp_hi = vcltq_s8(vreinterpretq_s8_u8(res_hi), zero_s);

            let packed = movemask_16x4_w(comp_lo, comp_hi, cc_lo, cc_hi, w);
            let res_mask = packed as u32;
            let is_cc = (packed >> 32) as u32;
            let bad_all = movemask_16x2_w(bad_lo, bad_hi, w);

            let comp_base = res_mask & !(is_cc >> 4);
            let bad_cc = is_cc & !(comp_base << 2);
            let bad = (bad_all | bad_cc | (bad_cc << 1) | (bad_cc >> 1) | (bad_cc >> 2)) & OWN_28;

            let own = if bad == 0 {
                OWN_28
            } else {
                OWN_28 & ((1u32 << bad.trailing_zeros()) - 1)
            };
            let b0_lo = vsubq_u8(c_ce, vtstq_u8(res_lo, b(0x40)));
            let b0_hi = vsubq_u8(c_ce, vtstq_u8(res_hi, b(0x40)));
            let b1_lo = vandq_u8(res_lo, b(0xBF));
            let b1_hi = vandq_u8(res_hi, b(0xBF));
            let (comp_u1_lo, comp_u1_hi) = shift_up1_32(comp_lo, comp_hi, zero);
            let (b1_u1_lo, b1_u1_hi) = shift_up1_32(b1_lo, b1_hi, zero);
            let out_lo = vbslq_u8(comp_u1_lo, b1_u1_lo, vbslq_u8(comp_lo, b0_lo, v_lo));
            let out_hi = vbslq_u8(comp_u1_hi, b1_u1_hi, vbslq_u8(comp_hi, b0_hi, v_hi));
            let keep = own & !((comp_base << 2) | (comp_base << 3));
            // SAFETY: at least 48 B are reserved at `d`.
            d = emit_keep_32(out_lo, out_hi, keep, d);

            if bad != 0 {
                i += bad.trailing_zeros() as usize - 3;
                break;
            }
        }
        i += 28;
    }

    (i, d) = unsafe { greek_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}
