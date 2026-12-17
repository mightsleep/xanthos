//! Full-vector AVX2 Greek (`CE/CF` = `U+0380..=U+03FF`) `NFC <-> NFD/NFKD` streaming kernels.

use core::arch::x86_64::*;

use super::hangul::{HANGUL_NFC_HOT, LATIN_NFD_HOT};
use super::stream::{emit_exp2_32, emit_keep_32, shift_up1};
use super::{b, bit_lut, in_range_u8};
use crate::dirty::*;
use crate::tables::*;

/// `pshufb` rows of the 128-bit Greek bail set over `CE/CF 80..BF`, indexed by `((b0 & 1) << 6) | (b1 & 63)`:
/// `COMPAT = false` marks complex NFD chars (`meta == 2`), `COMPAT = true` also marks NFKD-only compat (`meta == 1`).
const fn greek_bad_set16(compat: bool) -> [u8; 16] {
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
    t
}

static GREEK_BAD_SET: [[u8; 16]; 2] = [greek_bad_set16(false), greek_bad_set16(true)];

/// Uppercase Greek tonos (`CE 91..A9` odd `b1` + `CC 81`), indexed by `(b1 >> 1) & 15`:
/// holds `out_b1 | (is_cf << 6)` (always `>= 0x80`) or `0` if non-composing.
#[repr(align(16))]
struct Align16([u8; 16]);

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

// Exhaustive compile-time proof over all 128 Greek `CE/CF 80..BF` code points:
// our 16-byte `vpshufb` tables and algebraic rules match `GREEK_NFD_META`, `GREEK_NFD_B1`,
// `GREEK_NFC_81`, and `GREEK_NFC_88` bit-for-bit.
const _: () = {
    let mut idx = 0usize;
    while idx < 128 {
        let b0 = 0xCEu8 + (idx >> 6) as u8;
        let b1 = 0x80u8 | (idx & 63) as u8;

        // 1. NFD proof:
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

        // 2. NFC `CC 81` proof (including `ϊ/ϋ` = `CF 8A/8B` + `CC 81` -> `ΐ/ΰ` = `CE 90/B0`):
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

        // 3. NFC `CC 88` proof:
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

        // 4. `GREEK_BAD_SET` never overlaps decomposing or composing entries.
        let mut c = 0usize;
        while c < 2 {
            let bad = ((GREEK_BAD_SET[c][idx >> 3] >> (idx & 7)) & 1) != 0;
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
#[target_feature(enable = "avx2")]
fn greek_bad_mask(bad_set: __m256i, blut: __m256i, lead: __m256i, trail: __m256i) -> __m256i {
    let row = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16::<3>(trail), b(7)),
        _mm256_slli_epi16::<3>(_mm256_and_si256(lead, b(1))),
    );
    let bit = _mm256_shuffle_epi8(blut, _mm256_and_si256(trail, b(7)));
    _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(bad_set, row), bit), bit)
}

/// Full-vector AVX2 Greek (`CE/CF` = `U+0380..=U+03FF`) `NFC -> NFD/NFKD` streaming kernel:
/// 32 B/iter, expanding every simple accented Greek vowel `2 B -> 4 B`
/// (`[out_b0, base_b1, 0xCC, 0x81/0x88]`) with two 16-byte `vpshufb` lookups and `EXP2_PACK`.
///
/// # Safety
/// Caller must guarantee `AVX2` and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_greek_nfd_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;

    let hot = &LATIN_NFD_HOT[COMPAT as usize];
    let col = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())) };
    let row = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())) };
    let bad_set =
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(GREEK_BAD_SET[COMPAT as usize].as_ptr().cast())) };
    let tbl_a = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(GREEK_NFD_A.0.as_ptr().cast())) };
    let tbl_b = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(GREEK_NFD_B.0.as_ptr().cast())) };
    let blut = bit_lut();
    let c0f = b(0x0F);
    let cf0 = b(0xF0);
    let c_ce = b(0xCE);
    let c_fe = b(0xFE);
    let c_80 = b(0x80);
    let c_cc = b(0xCC);
    let zero = _mm256_setzero_si256();

    // Carry from lane 31 of the previous 32 B block when a decomposing Greek char straddles blocks:
    // `prev_mark` holds `0x81` or `0x88` (bit 7 = 1) at decomposing lead lanes, else `0`.
    let mut prev_mark = zero;
    let mut d = dst.dst;
    let mut end = dst.end;

    while i + 33 <= len {
        if (end as usize - d as usize) < 80 {
            dst.dst = d;
            dst.grow(80);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `i + 33 <= len`, so `i..i+33` are all in bounds.
        let p = unsafe { ptr.add(i) };
        let v0 = unsafe { _mm256_loadu_si256(p.cast()) };
        let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };

        let copy_vec = _mm256_cmpeq_epi8(
            _mm256_and_si256(
                _mm256_shuffle_epi8(col, _mm256_and_si256(v0, c0f)),
                _mm256_shuffle_epi8(row, _mm256_and_si256(_mm256_srli_epi16::<4>(v0), c0f)),
            ),
            zero,
        );
        let grk_vec = _mm256_cmpeq_epi8(_mm256_and_si256(v0, c_fe), c_ce);
        let grk_ok = _mm256_andnot_si256(greek_bad_mask(bad_set, blut, v0, v1), grk_vec);
        let ok_vec = _mm256_or_si256(copy_vec, grk_ok);
        if _mm256_movemask_epi8(ok_vec) != -1i32 {
            break;
        }

        // Vectorized 2-table `vpshufb` lookup for all 18 decomposing Greek letters.
        let v1_lo = _mm256_and_si256(v1, c0f);
        let is_ce = _mm256_cmpeq_epi8(v0, c_ce);
        let is_cf = _mm256_cmpeq_epi8(v0, b(0xCF));
        let in_a = _mm256_and_si256(is_ce, _mm256_cmpeq_epi8(_mm256_and_si256(v1, cf0), c_80));
        let in_ce_a = _mm256_and_si256(is_ce, in_range_u8(v1, 0xAA, 5));
        let in_cf_8 = _mm256_and_si256(is_cf, in_range_u8(v1, 0x8A, 4));
        let in_b = _mm256_or_si256(in_ce_a, in_cf_8);

        let b1_a = _mm256_and_si256(in_a, _mm256_shuffle_epi8(tbl_a, v1_lo));
        let idx_b = _mm256_sub_epi8(v1_lo, _mm256_and_si256(in_cf_8, b(10)));
        let b1_b = _mm256_and_si256(in_b, _mm256_shuffle_epi8(tbl_b, idx_b));
        let out_b1 = _mm256_or_si256(b1_a, b1_b);
        // `out_b1` has bit 7 set (`0x85..=0xBF`) iff this lane is a decomposing Greek lead.
        let is_dec = _mm256_cmpgt_epi8(zero, out_b1);

        // `out_b0 = CF` iff `out_b1 < 0x90` (signed i8 comparison since `0x85, 0x89 < 0x90` in both signed & unsigned).
        let out_cf = _mm256_cmpgt_epi8(b(0x90), out_b1);
        let out_b0 = _mm256_sub_epi8(c_ce, out_cf);

        let is_dial = _mm256_and_si256(in_b, _mm256_cmpeq_epi8(_mm256_and_si256(v1, b(0xDE)), b(0x8A)));
        let mark_lead = _mm256_and_si256(is_dec, _mm256_add_epi8(b(0x81), _mm256_and_si256(is_dial, b(7))));

        let mark_trail = shift_up1(mark_lead, prev_mark);
        prev_mark = mark_lead;
        // `mark_trail` has bit 7 set iff the preceding lane was a decomposing Greek lead.
        let is_trail = _mm256_cmpgt_epi8(zero, mark_trail);

        let is2_mask = _mm256_movemask_epi8(_mm256_or_si256(is_dec, is_trail)) as u32;
        if is2_mask == 0 {
            unsafe { _mm256_storeu_si256(d.cast(), v0) };
            d = unsafe { d.add(32) };
        } else {
            let lo = _mm256_blendv_epi8(_mm256_blendv_epi8(v0, out_b0, is_dec), c_cc, is_trail);
            let hi = _mm256_blendv_epi8(out_b1, mark_trail, is_trail);
            // SAFETY: at least 80 B are reserved at `d`.
            d = unsafe { emit_exp2_32(lo, hi, is2_mask, d) };
        }
        i += 32;
    }

    (i, d) = unsafe { greek_nfd_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// Full-vector AVX2 Greek (`CE/CF xx + CC 81/88 -> CE/CF yy`) `NFD -> NFC/NFKC` streaming kernel:
/// fixed 28 B/iter stride (`q = i - 3`, owning lanes `3..31`), composing accented Greek vowels
/// with two 16-byte `vpshufb` lookups + conditional dialytika ALU and packing the `4 B -> 2 B`
/// contraction via `HANGUL_NFC_PACK8`. Constant `i += 28` removes all loop-carried latency on `i`.
///
/// # Safety
/// Caller must guarantee `AVX2`, `*idx >= 3`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_greek_nfc_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const OWN_28: u32 = ((1u32 << 28) - 1) << 3;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 3 || i >= len || unsafe { *ptr.add(i) } == 0xCC {
        return;
    }

    let hot = &HANGUL_NFC_HOT[COMPAT as usize];
    let col = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())) };
    let row = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())) };
    let bad_set =
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(GREEK_BAD_SET[COMPAT as usize].as_ptr().cast())) };
    let t81_hi = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(GREEK_81_UPPER.0.as_ptr().cast())) };
    let t81_lo = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(GREEK_81_LOWER.0.as_ptr().cast())) };
    let blut = bit_lut();
    let zero = _mm256_setzero_si256();

    let mut d = dst.dst;
    let mut end = dst.end;

    while i + 32 <= len {
        if (end as usize - d as usize) < 48 {
            dst.dst = d;
            dst.grow(48);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `3 <= i` and `i + 32 <= len`, so `i-3..i+32` are all in bounds.
        let q = unsafe { ptr.add(i - 3) };
        let v = unsafe { _mm256_loadu_si256(q.cast()) };
        let p1 = unsafe { _mm256_loadu_si256(q.add(1).cast()) };
        let p2 = unsafe { _mm256_loadu_si256(q.add(2).cast()) };
        let p3 = unsafe { _mm256_loadu_si256(q.add(3).cast()) };

        let copy_vec = _mm256_cmpeq_epi8(
            _mm256_and_si256(
                _mm256_shuffle_epi8(col, _mm256_and_si256(v, b(0x0F))),
                _mm256_shuffle_epi8(row, _mm256_and_si256(_mm256_srli_epi16::<4>(v), b(0x0F))),
            ),
            zero,
        );
        let cc_vec = _mm256_cmpeq_epi8(v, b(0xCC));
        let grk_vec = _mm256_cmpeq_epi8(_mm256_and_si256(v, b(0xFE)), b(0xCE));
        let grk_ok = _mm256_andnot_si256(greek_bad_mask(bad_set, blut, v, p1), grk_vec);

        // Compute composed `out_b1 | (is_cf << 6)` at base lane `k` for `[CE/CF, b1, CC, 81/88]`.
        let cand = _mm256_and_si256(grk_vec, _mm256_cmpeq_epi8(p2, b(0xCC)));
        let idx7 = _mm256_or_si256(
            _mm256_and_si256(p1, b(0x3F)),
            _mm256_and_si256(_mm256_slli_epi16::<6>(v), b(0x40)),
        );
        // `CC 81` (tonos): 2x `vpshufb` over `(b1 >> 1) & 15`, plus `ϊ/ϋ` (`idx7 = 0x4A/0x4B`) -> `CE 90/B0`.
        let is_odd = _mm256_cmpeq_epi8(_mm256_and_si256(p1, b(1)), b(1));
        let is_upper = in_range_u8(idx7, 0x11, 0x18);
        let is_lower = in_range_u8(idx7, 0x31, 0x18);
        let nib = _mm256_and_si256(_mm256_srli_epi16::<1>(p1), b(0x0F));
        let v81_main = _mm256_and_si256(
            is_odd,
            _mm256_or_si256(
                _mm256_and_si256(is_upper, _mm256_shuffle_epi8(t81_hi, nib)),
                _mm256_and_si256(is_lower, _mm256_shuffle_epi8(t81_lo, nib)),
            ),
        );
        let is_dial_lo = _mm256_cmpeq_epi8(_mm256_and_si256(idx7, b(0xFE)), b(0x4A));
        let v81_dial = _mm256_and_si256(
            is_dial_lo,
            _mm256_or_si256(b(0x90), _mm256_and_si256(_mm256_slli_epi16::<5>(p1), b(0x20))),
        );
        let mut res_vec = _mm256_and_si256(
            _mm256_and_si256(cand, _mm256_cmpeq_epi8(p3, b(0x81))),
            _mm256_or_si256(v81_main, v81_dial),
        );

        // `CC 88` (dialytika) is rare (< 1% of Modern Greek blocks): skip its ALU when absent.
        let p3_88 = _mm256_and_si256(cand, _mm256_cmpeq_epi8(p3, b(0x88)));
        if _mm256_movemask_epi8(p3_88) != 0 {
            let low_case = _mm256_cmpgt_epi8(idx7, b(0x30));
            let idx_u = _mm256_sub_epi8(idx7, _mm256_and_si256(low_case, b(0x20)));
            let is_iota = _mm256_cmpeq_epi8(idx_u, b(0x19));
            let is_ups = _mm256_cmpeq_epi8(idx_u, b(0x25));
            let v88 = _mm256_and_si256(
                _mm256_or_si256(is_iota, is_ups),
                _mm256_add_epi8(_mm256_sub_epi8(b(0xAA), is_ups), _mm256_and_si256(low_case, b(0x20))),
            );
            res_vec = _mm256_or_si256(res_vec, _mm256_and_si256(p3_88, v88));
        }

        // `res_vec` has bit 7 = 1 iff `[k, k+1, k+2, k+3]` is a composing Greek cluster.
        let res_mask = _mm256_movemask_epi8(res_vec) as u32;
        let is_cc = _mm256_movemask_epi8(cc_vec) as u32;
        let bad_all = !(_mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(copy_vec, cc_vec), grk_ok)) as u32);
        // Reject composing clusters immediately followed by another `CC` (e.g. `ΐ`/`ΰ`).
        // `bad_cc << 1` catches lane `3` (`81/88`) when a rejected cluster straddles from lane `0`.
        let comp_base = res_mask & !(is_cc >> 4);
        let bad_cc = is_cc & !(comp_base << 2);
        let bad = (bad_all | bad_cc | (bad_cc << 1) | (bad_cc >> 1) | (bad_cc >> 2)) & OWN_28;

        let own = if bad == 0 {
            OWN_28
        } else {
            OWN_28 & ((1u32 << bad.trailing_zeros()) - 1)
        };
        let is_cf = _mm256_cmpeq_epi8(_mm256_and_si256(res_vec, b(0x40)), b(0x40));
        let out_b0 = _mm256_sub_epi8(b(0xCE), is_cf);
        let out_b1 = _mm256_and_si256(res_vec, b(0xBF));
        let res_up1 = shift_up1(res_vec, zero);
        let b1_up1 = shift_up1(out_b1, zero);
        let out = _mm256_blendv_epi8(_mm256_blendv_epi8(v, out_b0, res_vec), b1_up1, res_up1);
        let keep = own & !((comp_base << 2) | (comp_base << 3));
        // SAFETY: at least 48 B are reserved at `d`.
        d = unsafe { emit_keep_32(out, keep, d) };

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 3;
            break;
        }
        i += 28;
    }

    (i, d) = unsafe { greek_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}
