//! Full-vector AVX2 Arabic (`D8/D9` = `U+0600..=U+067F`) `NFD -> NFC/NFKC` streaming kernel.

use core::arch::x86_64::*;

use super::hangul::HANGUL_NFC_HOT;
use super::stream::{emit_keep_32, shift_up1};
use super::{b, in_range_u8, out_range_u8};
use crate::dirty::*;
use crate::tables::*;

// Exhaustive compile-time proof over all 128 `D8/D9 80..BF` bases × `D9 93..=95` marks:
// our 5-pair register-only ALU matches `compose_const` bit-for-bit, and every `D9 93..=95` mark
// has `ccc > 0`, `QC_MAYBE`, `!decomp`, `!compat_decomp`.
const _: () = {
    const fn cp_2b(b0: u8, b1: u8) -> u32 {
        (((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32)
    }
    let mut m = 0x93u8;
    while m <= 0x95 {
        let mark_cp = cp_2b(0xD9, m);
        let mut idx = 0usize;
        while idx < 128 {
            let b0 = 0xD8u8 + (idx >> 6) as u8;
            let b1 = 0x80u8 | (idx & 63) as u8;
            let base_cp = cp_2b(b0, b1);
            let comp = compose_const(base_cp, mark_cp);
            let expected = if b0 == 0xD8 && b1 == 0xA7 {
                let ob1 = 0xA2u8 + (m - 0x93) + if m == 0x95 { 1 } else { 0 };
                cp_2b(0xD8, ob1)
            } else if b0 == 0xD9 && (b1 == 0x88 || b1 == 0x8A) && m == 0x94 {
                cp_2b(0xD8, b1 + 0x1C)
            } else {
                0
            };
            assert!(comp == expected);
            idx += 1;
        }
        m += 1;
    }
};

/// Full-vector AVX2 Arabic (`D8 A7 + D9 93..95 -> D8 A2/A3/A5`, `D9 88/8A + D9 94 -> D8 A4/A6`)
/// `NFD -> NFC/NFKC` streaming kernel: fixed 28 B/iter stride (`q = i - 3`, owning lanes `3..31`),
/// table-free register ALU + `HANGUL_NFC_PACK8` contraction.
///
/// # Safety
/// Caller must guarantee `AVX2`, `*idx >= 3`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_arabic_nfc_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const OWN_28: u32 = ((1u32 << 28) - 1) << 3;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 3 || i + 1 >= len {
        return;
    }
    if unsafe { *ptr.add(i) == 0xD9 && (*ptr.add(i + 1)).wrapping_sub(0x93) <= 2 } {
        return;
    }

    let hot = &HANGUL_NFC_HOT[COMPAT as usize];
    let col = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())) };
    let row = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())) };
    let zero = _mm256_setzero_si256();
    let c_d8 = b(0xD8);
    let c_d9 = b(0xD9);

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
        let is_d8 = _mm256_cmpeq_epi8(v, c_d8);
        let is_d9 = _mm256_cmpeq_epi8(v, c_d9);
        let d8_ok = _mm256_and_si256(is_d8, out_range_u8(p1, 0x90, 10));
        let d9_a0_af = in_range_u8(p1, 0xA0, 15);
        let d9_calm_b1 = if !COMPAT {
            _mm256_or_si256(out_range_u8(p1, 0x8B, 37), d9_a0_af)
        } else {
            _mm256_or_si256(in_range_u8(p1, 0x80, 10), d9_a0_af)
        };
        let d9_ok = _mm256_and_si256(is_d9, d9_calm_b1);
        let mark_vec = _mm256_and_si256(is_d9, in_range_u8(p1, 0x93, 2));

        // Base lanes `k` where `[v, p1, p2, p3]` is one of the 5 composing Arabic clusters.
        let p2_d9 = _mm256_cmpeq_epi8(p2, c_d9);
        let p3_93_95 = in_range_u8(p3, 0x93, 2);
        let p3_94 = _mm256_cmpeq_epi8(p3, b(0x94));

        // Alef (`D8 A7`) + `D9 93/94/95` -> `D8 A2/A3/A5`.
        let is_alef = _mm256_and_si256(_mm256_and_si256(is_d8, _mm256_cmpeq_epi8(p1, b(0xA7))), p2_d9);
        let comp_alef = _mm256_and_si256(is_alef, p3_93_95);
        let alef_b1 = _mm256_sub_epi8(
            _mm256_add_epi8(p3, b(0x0F)), // 93->A2, 94->A3, 95->A4
            _mm256_cmpeq_epi8(p3, b(0x95)), // +1 for 95 -> A5
        );

        // Waw (`D9 88`) / Yeh (`D9 8A`) + `D9 94` -> `D8 A4` / `D8 A6`.
        let is_wy = _mm256_and_si256(
            _mm256_and_si256(is_d9, _mm256_cmpeq_epi8(_mm256_and_si256(p1, b(0xFD)), b(0x88))),
            _mm256_and_si256(p2_d9, p3_94),
        );
        let wy_b1 = _mm256_add_epi8(p1, b(0x1C));

        let comp_vec = _mm256_or_si256(comp_alef, is_wy);
        let out_b1 = _mm256_blendv_epi8(wy_b1, alef_b1, comp_alef);

        let comp_mask = _mm256_movemask_epi8(comp_vec) as u32;
        let is_mark = _mm256_movemask_epi8(mark_vec) as u32;
        let ok_all = _mm256_or_si256(
            _mm256_or_si256(copy_vec, mark_vec),
            _mm256_or_si256(d8_ok, d9_ok),
        );
        let bad_all = !(_mm256_movemask_epi8(ok_all) as u32);

        // Reject composing clusters immediately followed by another mark or non-calm byte.
        let comp_base = comp_mask & !((is_mark | bad_all) >> 4);
        let bad_mark = is_mark & !(comp_base << 2);
        let bad = (bad_all | bad_mark | (bad_mark << 1) | (bad_mark >> 1) | (bad_mark >> 2)) & OWN_28;

        let own = if bad == 0 {
            OWN_28
        } else {
            OWN_28 & ((1u32 << bad.trailing_zeros()) - 1)
        };
        let comp_up1 = shift_up1(comp_vec, zero);
        let b1_up1 = shift_up1(out_b1, zero);
        let out = _mm256_blendv_epi8(_mm256_blendv_epi8(v, c_d8, comp_vec), b1_up1, comp_up1);
        let keep = own & !((comp_base << 2) | (comp_base << 3));
        // SAFETY: at least 48 B are reserved at `d`.
        d = unsafe { emit_keep_32(out, keep, d) };

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 3;
            break;
        }
        i += 28;
    }

    (i, d) = unsafe { arabic_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}
