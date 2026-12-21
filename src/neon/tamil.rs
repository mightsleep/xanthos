//! Full-vector AArch64 NEON Tamil (`E0 AE/AF` = `U+0B80..=U+0BFF`) `NFD -> NFC/NFKC` streaming kernel.

use core::arch::aarch64::*;

use super::stream::{
    emit_keep_24_from4, hot_nibble_16, load_bit_weights, load_hot_nib, movemask_16x2_w, movemask_16x4_w, shift_up2_32,
};
use super::{b, in_range_u8, vld};
use crate::dirty::*;
use crate::tables::*;

// Exhaustive compile-time proof over all 128 Tamil code points `U+0B80..=U+0BFF` (`E0 AE/AF 80..BF`).
const _: () = {
    const fn prop_id_const(c: u32) -> u8 {
        let block = (c >> 6) as usize;
        let off = OFF_BLOCK_IDX + block * 2;
        let row = u16::from_le_bytes([DATA.0[off], DATA.0[off + 1]]) as usize;
        DATA.0[OFF_ROWS + (row << 6) + (c & 63) as usize]
    }
    const fn meta_const(id: u8) -> (u8, u8) {
        let off = OFF_META + (id as usize) * 2;
        (DATA.0[off], DATA.0[off + 1])
    }
    const fn cp_ta(b1: u8, b2: u8) -> u32 {
        (((b1 & 63) as u32) << 6) | ((b2 & 63) as u32)
    }

    let mut idx = 0usize;
    while idx < 128 {
        let b1 = 0xAEu8 + (idx >> 6) as u8;
        let b2 = 0x80u8 | (idx & 63) as u8;
        let c = cp_ta(b1, b2);
        let id = prop_id_const(c);
        let m = meta_const(id);
        assert!((m.1 & FLAG_COMPAT_DECOMP) == 0);
        let is_special = (b1 == 0xAE && b2 == 0xBE) || (b1 == 0xAF && (b2 == 0x8D || b2 == 0x97));
        assert!((id > MAX_NFKC_CALM_ID) == is_special);
        let is_decomp = (b1 == 0xAE && b2 == 0x94) || (b1 == 0xAF && b2 >= 0x8A && b2 <= 0x8C);
        assert!(((m.1 & FLAG_DECOMP) != 0) == is_decomp);
        assert!((m.0 != 0) == (b1 == 0xAF && b2 == 0x8D));

        let c_aa = compose_const(c, 0x0BBE);
        let exp_aa = if b1 == 0xAF && (b2 == 0x86 || b2 == 0x87) {
            cp_ta(0xAF, b2 + 4)
        } else {
            0
        };
        assert!(c_aa == exp_aa);

        let c_au = compose_const(c, 0x0BD7);
        let exp_au = if b1 == 0xAE && b2 == 0x92 {
            cp_ta(0xAE, b2 + 2)
        } else if b1 == 0xAF && b2 == 0x86 {
            cp_ta(0xAF, b2 + 6)
        } else {
            0
        };
        assert!(c_au == exp_au);
        assert!(compose_const(c, 0x0BCD) == 0);
        idx += 1;
    }
};

/// Full-vector AArch64 NEON Tamil (`E0 AE/AF`) `NFD -> NFC/NFKC` streaming kernel:
/// fixed 24 B/iter stride (`q = i - 4`, owning lanes `4..28`), keeping neighbor checks
/// (`safe_prev_aa/vir << 3`, `next_special >> 6`, `comp_base << 3`) in NEON registers via `vextq_u8`
/// so only **2** V→GPR transfers (`movemask_16x4_w` + `movemask_16x2_w`) run per 24 B block and
/// `emit_keep_24_from4` runs only **3** 8-byte `PACK8` shuffles.
#[inline(never)]
pub(crate) fn stream_tamil_nfc_neon<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const OWN_24: u32 = ((1u32 << 24) - 1) << 4;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 4 || i + 2 >= len {
        return;
    }
    unsafe {
        if *ptr.add(i) == 0xE0 {
            let b1 = *ptr.add(i + 1);
            let b2 = *ptr.add(i + 2);
            if (b1 == 0xAE && b2 == 0xBE) || (b1 == 0xAF && (b2 == 0x97 || b2 == 0x8D)) {
                return;
            }
        }
    }

    let (col, row) = load_hot_nib::<false, COMPAT>();
    let w = load_bit_weights();
    let c0f = b(0x0F);
    let c_e0 = b(0xE0);
    let c_ae = b(0xAE);
    let c_af = b(0xAF);
    let zero = b(0);

    let mut d = dst.dst;
    let mut end = dst.end;

    struct HalfOut {
        comp: uint8x16_t,
        delta: uint8x16_t,
        aa: uint8x16_t,
        vir: uint8x16_t,
        au: uint8x16_t,
        bad_all: uint8x16_t,
        safe_vir: uint8x16_t,
        safe_aa: uint8x16_t,
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn eval_half(
        v: uint8x16_t,
        p1: uint8x16_t,
        p2: uint8x16_t,
        p3: uint8x16_t,
        p4: uint8x16_t,
        p5: uint8x16_t,
        col: uint8x16_t,
        row: uint8x16_t,
        c0f: uint8x16_t,
        c_e0: uint8x16_t,
        c_ae: uint8x16_t,
        c_af: uint8x16_t,
    ) -> HalfOut {
        unsafe {
            let hot = hot_nibble_16(v, col, row, c0f);
            let is_e0 = vceqq_u8(v, c_e0);
            let is_ae = vandq_u8(is_e0, vceqq_u8(p1, c_ae));
            let is_af = vandq_u8(is_e0, vceqq_u8(p1, c_af));
            let is_ta = vorrq_u8(is_ae, is_af);
            let bad_all = vbicq_u8(hot, is_ta);

            let aa = vandq_u8(is_ae, vceqq_u8(p2, b(0xBE)));
            let vir = vandq_u8(is_af, vceqq_u8(p2, b(0x8D)));
            let au = vandq_u8(is_af, vceqq_u8(p2, b(0x97)));

            let decomp = vorrq_u8(
                vandq_u8(is_ae, vceqq_u8(p2, b(0x94))),
                vandq_u8(is_af, in_range_u8(p2, 0x8A, 2)),
            );
            let p2_ascii = vcgeq_s8(vreinterpretq_s8_u8(p2), vdupq_n_s8(0));
            let safe_prev_ta = vbicq_u8(is_ta, vorrq_u8(decomp, vir));

            let next_e0 = vceqq_u8(p3, c_e0);
            let next_aa = vandq_u8(next_e0, vandq_u8(vceqq_u8(p4, c_ae), vceqq_u8(p5, b(0xBE))));
            let next_au = vandq_u8(next_e0, vandq_u8(vceqq_u8(p4, c_af), vceqq_u8(p5, b(0x97))));

            let is_e_ee = vandq_u8(is_af, in_range_u8(p2, 0x86, 1));
            let is_e_only = vandq_u8(is_af, vceqq_u8(p2, b(0x86)));
            let is_o = vandq_u8(is_ae, vceqq_u8(p2, b(0x92)));

            let comp_aa = vandq_u8(is_e_ee, next_aa); // +4
            let comp_o_au = vandq_u8(is_o, next_au); // +2
            let comp_e_au = vandq_u8(is_e_only, next_au); // +6
            let comp = vorrq_u8(comp_aa, vorrq_u8(comp_o_au, comp_e_au));
            let delta = vorrq_u8(
                vandq_u8(comp_aa, b(4)),
                vorrq_u8(vandq_u8(comp_o_au, b(2)), vandq_u8(comp_e_au, b(6))),
            );

            let safe_vir = vorrq_u8(safe_prev_ta, p2_ascii);
            let safe_aa = vorrq_u8(vbicq_u8(safe_prev_ta, is_e_ee), p2_ascii);
            HalfOut {
                comp,
                delta,
                aa,
                vir,
                au,
                bad_all,
                safe_vir,
                safe_aa,
            }
        }
    }

    while i + 34 <= len {
        if (end as usize - d as usize) < 48 {
            dst.dst = d;
            dst.grow(48);
            d = dst.dst;
            end = dst.end;
        }
        unsafe {
            // SAFETY: `4 <= i` and `i + 34 <= len`, so `i-4..i+33` are all in bounds.
            let q = ptr.add(i - 4);
            let v_lo = vld(q);
            let v_hi = vld(q.add(16));
            let p1_lo = vextq_u8::<1>(v_lo, v_hi);
            let p2_lo = vextq_u8::<2>(v_lo, v_hi);
            let p3_lo = vextq_u8::<3>(v_lo, v_hi);
            let p4_lo = vextq_u8::<4>(v_lo, v_hi);
            let p5_lo = vextq_u8::<5>(v_lo, v_hi);
            let p1_hi = vld(q.add(17));
            let p2_hi = vld(q.add(18));
            let p3_hi = vld(q.add(19));
            let p4_hi = vld(q.add(20));
            let p5_hi = vld(q.add(21));

            let h0 = eval_half(v_lo, p1_lo, p2_lo, p3_lo, p4_lo, p5_lo, col, row, c0f, c_e0, c_ae, c_af);
            let h1 = eval_half(v_hi, p1_hi, p2_hi, p3_hi, p4_hi, p5_hi, col, row, c0f, c_e0, c_ae, c_af);

            // Vector-domain neighbor checks (zero extra V→GPR transfers!).
            let spec0 = vorrq_u8(vorrq_u8(h0.bad_all, h0.vir), vorrq_u8(h0.aa, h0.au));
            let spec1 = vorrq_u8(vorrq_u8(h1.bad_all, h1.vir), vorrq_u8(h1.aa, h1.au));
            let spec_dn6_0 = vextq_u8::<6>(spec0, spec1);
            let spec_dn6_1 = vextq_u8::<6>(spec1, zero);
            let cb0 = vbicq_u8(h0.comp, spec_dn6_0);
            let cb1 = vbicq_u8(h1.comp, spec_dn6_1);

            let cb_u3_0 = vextq_u8::<13>(zero, cb0);
            let cb_u3_1 = vextq_u8::<13>(cb0, cb1);
            let saa_u3_0 = vextq_u8::<13>(zero, h0.safe_aa);
            let saa_u3_1 = vextq_u8::<13>(h0.safe_aa, h1.safe_aa);
            let svir_u3_0 = vextq_u8::<13>(zero, h0.safe_vir);
            let svir_u3_1 = vextq_u8::<13>(h0.safe_vir, h1.safe_vir);

            let bv0 = vorrq_u8(h0.bad_all, h0.vir);
            let bv1 = vorrq_u8(h1.bad_all, h1.vir);
            let bv_dn3_0 = vextq_u8::<3>(bv0, bv1);
            let bv_dn3_1 = vextq_u8::<3>(bv1, zero);

            let bad_aa_au_0 = vbicq_u8(vorrq_u8(vbicq_u8(h0.aa, saa_u3_0), h0.au), cb_u3_0);
            let bad_aa_au_1 = vbicq_u8(vorrq_u8(vbicq_u8(h1.aa, saa_u3_1), h1.au), cb_u3_1);
            let bad_vir_0 = vorrq_u8(vbicq_u8(h0.vir, svir_u3_0), vandq_u8(h0.vir, bv_dn3_0));
            let bad_vir_1 = vorrq_u8(vbicq_u8(h1.vir, svir_u3_1), vandq_u8(h1.vir, bv_dn3_1));
            let bad_m_0 = vorrq_u8(bad_aa_au_0, bad_vir_0);
            let bad_m_1 = vorrq_u8(bad_aa_au_1, bad_vir_1);

            let packed = movemask_16x4_w(cb0, cb1, bad_m_0, bad_m_1, w);
            let comp_base = packed as u32;
            let bad_m = (packed >> 32) as u32;
            let bad_all = movemask_16x2_w(h0.bad_all, h1.bad_all, w);

            let bad =
                (bad_all | bad_m | (bad_m << 1) | (bad_m << 2) | (bad_m >> 1) | (bad_m >> 2) | (bad_m >> 3)) & OWN_24;
            let own = if bad == 0 {
                OWN_24
            } else {
                OWN_24 & ((1u32 << bad.trailing_zeros()) - 1)
            };

            let (d_u2_lo, d_u2_hi) = shift_up2_32(h0.delta, h1.delta, zero);
            let out_lo = vaddq_u8(v_lo, d_u2_lo);
            let out_hi = vaddq_u8(v_hi, d_u2_hi);
            let keep = own & !((comp_base << 3) | (comp_base << 4) | (comp_base << 5));
            // SAFETY: at least 48 B are reserved at `d` and `keep` only has bits in `4..28`.
            d = emit_keep_24_from4(out_lo, out_hi, keep, d);

            if bad != 0 {
                i += bad.trailing_zeros() as usize - 4;
                break;
            }
        }
        i += 24;
    }

    (i, d) = unsafe { tamil_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}
