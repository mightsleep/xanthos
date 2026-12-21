//! Full-vector AArch64 NEON Arabic (`D8/D9` = `U+0600..=U+067F`) `NFD -> NFC/NFKC` streaming kernel.

use core::arch::aarch64::*;

use super::stream::{
    emit_keep_32, hot_nibble_16, load_bit_weights, load_hot_nib, movemask_16x2_w, movemask_16x4_w, shift_up1_32,
};
use super::{b, in_range_u8, out_range_u8, vld};
use crate::dirty::*;
use crate::tables::*;

// Exhaustive compile-time proof over all 128 `D8/D9 80..BF` bases × `D9 93..=95` marks:
// our 5-pair register-only ALU matches `compose_const` bit-for-bit.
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
    // Proof that every `DB` byte passing `out_range_u8(p1, 0x96, 0x17)` is calm in both NFC and NFKC
    // (so Persian `ی` / `ه` etc. stream cleanly without bailing; any following `D9 93..95` still trips `bad_mark`).
    const fn prop_id_const(c: u32) -> u8 {
        let block = (c >> 6) as usize;
        let off = OFF_BLOCK_IDX + block * 2;
        let row = u16::from_le_bytes([DATA.0[off], DATA.0[off + 1]]) as usize;
        DATA.0[OFF_ROWS + (row << 6) + (c & 63) as usize]
    }
    let mut b1 = 0x80u8;
    while b1 < 0xC0 {
        if b1.wrapping_sub(0x96) > 0x17 {
            let cp = cp_2b(0xDB, b1);
            assert!(prop_id_const(cp) <= MAX_NFKC_CALM_ID);
        }
        b1 += 1;
    }
};

/// Full-vector AArch64 NEON Arabic (`D8 A7 + D9 93..95 -> D8 A2/A3/A5`, `D9 88/8A + D9 94 -> D8 A4/A6`)
/// `NFD -> NFC/NFKC` streaming kernel: fixed 28 B/iter stride (`q = i - 3`, owning lanes `3..31`),
/// table-free register ALU, 2-nibble `vqtbl1q_u8` hot check, only 2 V→GPR transfers per 28 B block
/// (`movemask_16x4_w` + `movemask_16x2_w`), and `PACK8` contraction.
#[inline(never)]
pub(crate) fn stream_arabic_nfc_neon<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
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

    let (col, row) = load_hot_nib::<false, COMPAT>();
    let w = load_bit_weights();
    let c0f = b(0x0F);
    let c_d8 = b(0xD8);
    let c_d9 = b(0xD9);
    let zero = b(0);

    let mut d = dst.dst;
    let mut end = dst.end;

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn eval_half<const COMPAT: bool>(
        v: uint8x16_t,
        p1: uint8x16_t,
        p2: uint8x16_t,
        p3: uint8x16_t,
        col: uint8x16_t,
        row: uint8x16_t,
        c0f: uint8x16_t,
        c_d8: uint8x16_t,
        c_d9: uint8x16_t,
    ) -> (uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t) {
        unsafe {
            let hot = hot_nibble_16(v, col, row, c0f);
            let is_d8 = vceqq_u8(v, c_d8);
            let is_d9 = vceqq_u8(v, c_d9);
            let d8_ok = vandq_u8(is_d8, out_range_u8(p1, 0x90, 10));
            let d9_a0_af = in_range_u8(p1, 0xA0, 15);
            let d9_calm_b1 = if !COMPAT {
                vorrq_u8(out_range_u8(p1, 0x8B, 37), d9_a0_af)
            } else {
                vorrq_u8(in_range_u8(p1, 0x80, 10), d9_a0_af)
            };
            let d9_ok = vandq_u8(is_d9, d9_calm_b1);
            let db_ok = vandq_u8(vceqq_u8(v, b(0xDB)), out_range_u8(p1, 0x96, 0x17));
            let mark_v = vandq_u8(is_d9, in_range_u8(p1, 0x93, 2));
            let bad_v = vbicq_u8(hot, vorrq_u8(vorrq_u8(mark_v, db_ok), vorrq_u8(d8_ok, d9_ok)));

            let p2_d9 = vceqq_u8(p2, c_d9);
            let p3_93_95 = in_range_u8(p3, 0x93, 2);
            let p3_94 = vceqq_u8(p3, b(0x94));

            // Alef (`D8 A7`) + `D9 93/94/95` -> `D8 A2/A3/A5`.
            let is_alef = vandq_u8(vandq_u8(is_d8, vceqq_u8(p1, b(0xA7))), p2_d9);
            let comp_alef = vandq_u8(is_alef, p3_93_95);
            let alef_b1 = vsubq_u8(vaddq_u8(p3, b(0x0F)), vceqq_u8(p3, b(0x95)));

            // Waw (`D9 88`) / Yeh (`D9 8A`) + `D9 94` -> `D8 A4` / `D8 A6`.
            let is_wy = vandq_u8(
                vandq_u8(is_d9, vceqq_u8(vandq_u8(p1, b(0xFD)), b(0x88))),
                vandq_u8(p2_d9, p3_94),
            );
            let wy_b1 = vaddq_u8(p1, b(0x1C));

            let comp_v = vorrq_u8(comp_alef, is_wy);
            let out_b1 = vbslq_u8(comp_alef, alef_b1, wy_b1);
            (comp_v, mark_v, bad_v, out_b1)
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

            let (comp_lo, mark_lo, bad_lo, b1_lo) =
                eval_half::<COMPAT>(v_lo, p1_lo, p2_lo, p3_lo, col, row, c0f, c_d8, c_d9);
            let (comp_hi, mark_hi, bad_hi, b1_hi) =
                eval_half::<COMPAT>(v_hi, p1_hi, p2_hi, p3_hi, col, row, c0f, c_d8, c_d9);

            let cm = movemask_16x4_w(comp_lo, comp_hi, mark_lo, mark_hi, w);
            let comp_mask = cm as u32;
            let is_mark = (cm >> 32) as u32;
            let bad_all = movemask_16x2_w(bad_lo, bad_hi, w);

            // Reject composing clusters immediately followed by another mark or non-calm byte.
            let comp_base = comp_mask & !((is_mark | bad_all) >> 4);
            let bad_mark = is_mark & !(comp_base << 2);
            let bad = (bad_all | bad_mark | (bad_mark << 1) | (bad_mark >> 1) | (bad_mark >> 2)) & OWN_28;

            let own = if bad == 0 {
                OWN_28
            } else {
                OWN_28 & ((1u32 << bad.trailing_zeros()) - 1)
            };
            let (comp_u1_lo, comp_u1_hi) = shift_up1_32(comp_lo, comp_hi, zero);
            let (b1_u1_lo, b1_u1_hi) = shift_up1_32(b1_lo, b1_hi, zero);
            let out_lo = vbslq_u8(comp_u1_lo, b1_u1_lo, vbslq_u8(comp_lo, c_d8, v_lo));
            let out_hi = vbslq_u8(comp_u1_hi, b1_u1_hi, vbslq_u8(comp_hi, c_d8, v_hi));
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

    (i, d) = unsafe { arabic_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}
