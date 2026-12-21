//! Full-vector AVX2 Tamil (`E0 AE/AF` = `U+0B80..=U+0BFF`) `NFD -> NFC/NFKC` streaming kernel.

use core::arch::x86_64::*;

use super::hangul::HANGUL_NFC_HOT;
use super::stream::{emit_keep_32, shift_up2};
use super::{b, in_range_u8};
use crate::dirty::*;
use crate::tables::*;

// Exhaustive compile-time proof over all 128 Tamil code points `U+0B80..=U+0BFF` (`E0 AE/AF 80..BF`):
// - Zero compatibility decompositions in the entire block.
// - Non-calm (`id > MAX_NFKC_CALM_ID`) chars are strictly `{0BBE (AE BE), 0BCD (AF 8D), 0BD7 (AF 97)}`.
// - `has_canon_decomp` (`(id & 2) != 0`) chars are strictly `{0B94 (AE 94), 0BCA..0BCC (AF 8A..8C)}`.
// - All 4 primary compositions in the block match `+2/+4/+6` on `b2` bit-for-bit.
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

        // Check composition with `0BBE` (`AE BE`), `0BD7` (`AF 97`), and `0BCD` (`AF 8D`).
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

/// Full-vector AVX2 Tamil (`E0 AE/AF`) `NFD -> NFC/NFKC` streaming kernel:
/// fixed 24 B/iter stride (`q = i - 4`, owning lanes `4..28`), composing all 4 two-part Tamil
/// vowels (`6 B -> 3 B`) with a single `vpaddb` on `b2` + `HANGUL_NFC_PACK8` while streaming
/// standalone `ா` (`E0 AE BE`) and virama `்` (`E0 AF 8D`) inline with zero table loads.
///
/// # Safety
/// Caller must guarantee `AVX2`, `*idx >= 4`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_tamil_nfc_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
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

    let hot = &HANGUL_NFC_HOT[COMPAT as usize];
    let col = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())) };
    let row = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())) };
    let zero = _mm256_setzero_si256();
    let c_e0 = b(0xE0);
    let c_ae = b(0xAE);
    let c_af = b(0xAF);

    let mut d = dst.dst;
    let mut end = dst.end;

    while i + 34 <= len {
        if (end as usize - d as usize) < 48 {
            dst.dst = d;
            dst.grow(48);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `4 <= i` and `i + 34 <= len`, so `i-4..i+33` are all in bounds.
        let q = unsafe { ptr.add(i - 4) };
        let v = unsafe { _mm256_loadu_si256(q.cast()) };
        let p1 = unsafe { _mm256_loadu_si256(q.add(1).cast()) };
        let p2 = unsafe { _mm256_loadu_si256(q.add(2).cast()) };
        let p3 = unsafe { _mm256_loadu_si256(q.add(3).cast()) };
        let p4 = unsafe { _mm256_loadu_si256(q.add(4).cast()) };
        let p5 = unsafe { _mm256_loadu_si256(q.add(5).cast()) };

        let copy_vec = _mm256_cmpeq_epi8(
            _mm256_and_si256(
                _mm256_shuffle_epi8(col, _mm256_and_si256(v, b(0x0F))),
                _mm256_shuffle_epi8(row, _mm256_and_si256(_mm256_srli_epi16::<4>(v), b(0x0F))),
            ),
            zero,
        );
        let is_e0 = _mm256_cmpeq_epi8(v, c_e0);
        let is_ae = _mm256_and_si256(is_e0, _mm256_cmpeq_epi8(p1, c_ae));
        let is_af = _mm256_and_si256(is_e0, _mm256_cmpeq_epi8(p1, c_af));
        let is_ta = _mm256_or_si256(is_ae, is_af);

        let aa_vec = _mm256_and_si256(is_ae, _mm256_cmpeq_epi8(p2, b(0xBE)));
        let vir_vec = _mm256_and_si256(is_af, _mm256_cmpeq_epi8(p2, b(0x8D)));
        let au_vec = _mm256_and_si256(is_af, _mm256_cmpeq_epi8(p2, b(0x97)));

        // Non-decomposable Tamil starters (safe before standalone `ா` or `்`).
        let decomp_vec = _mm256_or_si256(
            _mm256_and_si256(is_ae, _mm256_cmpeq_epi8(p2, b(0x94))),
            _mm256_and_si256(is_af, in_range_u8(p2, 0x8A, 2)),
        );
        let p2_ascii = _mm256_cmpgt_epi8(p2, b(-1i8 as u8));
        let safe_prev_ta = _mm256_andnot_si256(_mm256_or_si256(decomp_vec, vir_vec), is_ta);
        let safe_prev_vir = _mm256_movemask_epi8(_mm256_or_si256(safe_prev_ta, p2_ascii)) as u32;

        // Composing 6-byte clusters starting at base lane `k`:
        let next_e0 = _mm256_cmpeq_epi8(p3, c_e0);
        let next_aa = _mm256_and_si256(next_e0, _mm256_and_si256(_mm256_cmpeq_epi8(p4, c_ae), _mm256_cmpeq_epi8(p5, b(0xBE))));
        let next_au = _mm256_and_si256(next_e0, _mm256_and_si256(_mm256_cmpeq_epi8(p4, c_af), _mm256_cmpeq_epi8(p5, b(0x97))));

        let is_e_ee = _mm256_and_si256(is_af, in_range_u8(p2, 0x86, 1));
        let is_e_only = _mm256_and_si256(is_af, _mm256_cmpeq_epi8(p2, b(0x86)));
        let is_o = _mm256_and_si256(is_ae, _mm256_cmpeq_epi8(p2, b(0x92)));

        let comp_aa = _mm256_and_si256(is_e_ee, next_aa); // +4
        let comp_o_au = _mm256_and_si256(is_o, next_au); // +2
        let comp_e_au = _mm256_and_si256(is_e_only, next_au); // +6
        let comp_vec = _mm256_or_si256(comp_aa, _mm256_or_si256(comp_o_au, comp_e_au));

        let delta = _mm256_or_si256(
            _mm256_and_si256(comp_aa, b(4)),
            _mm256_or_si256(_mm256_and_si256(comp_o_au, b(2)), _mm256_and_si256(comp_e_au, b(6))),
        );

        let comp_mask = _mm256_movemask_epi8(comp_vec) as u32;
        let is_aa = _mm256_movemask_epi8(aa_vec) as u32;
        let is_vir = _mm256_movemask_epi8(vir_vec) as u32;
        let is_au = _mm256_movemask_epi8(au_vec) as u32;
        let bad_all = !(_mm256_movemask_epi8(_mm256_or_si256(copy_vec, is_ta)) as u32);

        // Standalone `ா` (`E0 AE BE`) is valid iff preceded by a safe non-{ெ, ே} Tamil char or ASCII.
        let safe_prev_aa = _mm256_movemask_epi8(_mm256_or_si256(
            _mm256_andnot_si256(is_e_ee, safe_prev_ta),
            p2_ascii,
        )) as u32;
        // Reject composing clusters immediately followed by any non-calm/special char.
        let next_special = bad_all | is_vir | is_aa | is_au;
        let comp_base = comp_mask & !(next_special >> 6);

        let bad_aa = is_aa & !(comp_base << 3) & !(safe_prev_aa << 3);
        let bad_au = is_au & !(comp_base << 3);
        let bad_vir = is_vir & (!(safe_prev_vir << 3) | ((bad_all | is_vir) >> 3));
        let bad_m = bad_aa | bad_au | bad_vir;
        let bad = (bad_all
            | bad_m
            | (bad_m << 1)
            | (bad_m << 2)
            | (bad_m >> 1)
            | (bad_m >> 2)
            | (bad_m >> 3))
            & OWN_24;

        let own = if bad == 0 {
            OWN_24
        } else {
            OWN_24 & ((1u32 << bad.trailing_zeros()) - 1)
        };
        let out = _mm256_add_epi8(v, shift_up2(delta, zero));
        let keep = own & !((comp_base << 3) | (comp_base << 4) | (comp_base << 5));
        // SAFETY: at least 48 B are reserved at `d`.
        d = unsafe { emit_keep_32(out, keep, d) };

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 4;
            break;
        }
        i += 24;
    }

    (i, d) = unsafe { tamil_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}
