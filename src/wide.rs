//! AVX-512 / BITALG / VBMI2 + GFNI backend (64-byte vectors and fixed-stride Hangul kernels).

use alloc::borrow::Cow;
use alloc::string::String;
use core::arch::x86_64::*;

use crate::dirty::*;
use crate::portable;
use crate::tables::*;

// Hangul `NFC -> NFD/NFKD`: fixed 60 B stride, every input byte owns 3 output slots.
//
//   ASCII, bytes of NFD-calm characters   -> [b, -, -]
//   Hangul syllable lead                  -> [E1, 84, 80 + L]
//   its 2nd byte                          -> [E1, 85, A1 + V]
//   its 3rd byte                          -> [E1, 86 | 87, T byte], dropped when T = 0
//
// Block `i` owns input bytes `i..i+60`, read through a 64 B window at `i - 2` (lanes 2..62), so the
// 2nd/3rd byte of a syllable always sees its lead and every lead sees its own 2nd/3rd byte. Nothing
// but `i += 60` and the output pointer is carried between blocks, so blocks overlap out of order.
//
// Arithmetic, all in the window: `h = gf2p8affine(b0, 0x0102) ^ b1 = ((b0 - EA) << 6) | (b1 & 3F)`,
// `unpack(4 * (b2 & 3F), h)` gives u16 words `256h + 4x = 4s + 0x3000` (`s` = syllable index),
// flat parallel division `L = mulhi(4s, 57066) >> 11`, `q = mulhi(4s, 37450) >> 6`,
// `4T = 4s - 112q`, `V = q - 21L`, packed back in order.
// `S_COUNT = 19 * 588`, so an `EA..ED` lead is a syllable iff `L < 19`.

const NFD_STRIDE: usize = 60;
const NFD_LANES: u64 = ((1u64 << 60) - 1) << 2;

/// Output segment `seg` interleaves input lanes `2 + 20 seg ..+20` as `[p0, p1, p2]` triples:
/// slots 0/1 through `vpermt2b(p0, idx, p1)`, slot 2 through a merge-masked `vpermb` of `p2`.
const fn hangul_nfd_seg_idx(seg: usize, slot2: bool) -> [u8; 64] {
    let mut a = [0u8; 64];
    let mut j = 0usize;
    while j < 60 {
        let q = (2 + 20 * seg + j / 3) as u8;
        a[j] = if slot2 || j % 3 == 0 { q } else { 64 + q };
        j += 1;
    }
    a
}
static HANGUL_NFD_IDX01: [[u8; 64]; 3] = [
    hangul_nfd_seg_idx(0, false),
    hangul_nfd_seg_idx(1, false),
    hangul_nfd_seg_idx(2, false),
];
static HANGUL_NFD_IDX2: [[u8; 64]; 3] = [
    hangul_nfd_seg_idx(0, true),
    hangul_nfd_seg_idx(1, true),
    hangul_nfd_seg_idx(2, true),
];
/// Bits `3j` (`j < 20`): one per lane of a segment; `slot << 1 | slot << 2` is `pdep(.., P) * 6`.
const HANGUL_NFD_PDEP: u64 = {
    let mut m = 0u64;
    let mut j = 0;
    while j < 20 {
        m |= 1 << (3 * j);
        j += 1;
    }
    m
};
const HANGUL_NFD_SLOT2: u64 = HANGUL_NFD_PDEP << 2;

/// `vpermb` index moving lane `j - k` to lane `j`.
const fn hangul_nfd_lane_shift(k: u8) -> [u8; 64] {
    let mut a = [0u8; 64];
    let mut j = 0u8;
    while j < 64 {
        a[j as usize] = j.saturating_sub(k);
        j += 1;
    }
    a
}
static HANGUL_NFD_SH1: [u8; 64] = hangul_nfd_lane_shift(1);
static HANGUL_NFD_SH2: [u8; 64] = hangul_nfd_lane_shift(2);

/// Scalar model of `gf2p8affineqb` for the compile-time proofs below.
const fn gf2p8affine_u8(x: u8, a: u64, b: u8) -> u8 {
    let mut r = 0u8;
    let mut bit = 0;
    while bit < 8 {
        let row = (a >> (8 * (7 - bit))) as u8;
        r |= (((row & x).count_ones() & 1) as u8) << bit;
        bit += 1;
    }
    r ^ b
}
const GF_HANGUL_H: u64 = 0x0102; // bits 1, 0 -> bits 7, 6
const GF_SHR2: u64 = 0x0408_1020_4080_0000; // x >> 2
const GF_BIT7_TO_0: u64 = 0x8000_0000_0000_0000; // bit 7 -> bit 0

// Compile-time proofs for the fixed-stride Hangul NFD kernel.
const _: () = {
    // A. `h` for every Hangul-range lead and continuation byte.
    let mut b0 = 0xEAu32;
    while b0 <= 0xED {
        let mut b1 = 0x80u32;
        while b1 <= 0xBF {
            let h = gf2p8affine_u8(b0 as u8, GF_HANGUL_H, 0) ^ b1 as u8;
            assert!(h as u32 == (((b0 - 0xEA) << 6) | (b1 & 0x3F)));
            b1 += 1;
        }
        b0 += 1;
    }
    // B. Division and validity over every `(h, x)` the unpack can form: `L < 19` exactly on syllables,
    //    and then `L`, `V`, `4T` are exact.
    let mut h = 0u32;
    while h < 256 {
        let mut x = 0u32;
        while x < 64 {
            let s4 = ((256 * h + 4 * x).wrapping_sub(0x3000)) & 0xFFFF;
            let l = ((s4 * 57_066) >> 16) >> 11;
            let q = ((s4 * 37_450) >> 16) >> 6;
            let t4 = (s4.wrapping_sub(q * 112)) & 0xFFFF;
            let v = (q.wrapping_sub(l * 21)) & 0xFFFF;
            let syllable = h >= 0x30 && 64 * (h - 0x30) + x < S_COUNT;
            assert!((l < 19) == syllable);
            if syllable {
                let s = 64 * (h - 0x30) + x;
                assert!(l == s / N_COUNT && v == (s % N_COUNT) / T_COUNT && t4 == 4 * (s % T_COUNT));
            }
            x += 1;
        }
        h += 1;
    }
    // C. T bytes from `y = 4T + 9C`: `(y >> 2) | 80` and `86 | 87` by bit 7.
    let mut t = 1u32;
    while t < T_COUNT {
        let y = (4 * t + 0x9C) as u8;
        let cp = T_BASE + t;
        assert!(gf2p8affine_u8(y, GF_SHR2, 0x80) as u32 == (0x80 | (cp & 0x3F)));
        assert!(gf2p8affine_u8(y, GF_BIT7_TO_0, 0x87) as u32 == (0x80 | ((cp >> 6) & 0x3F)));
        t += 1;
    }
    // D. Interleave tables: segment `seg`, triple `m`, slot `r` reads lane `2 + 20 seg + m`.
    let mut seg = 0usize;
    while seg < 3 {
        let mut j = 0usize;
        while j < 60 {
            let q = 2 + 20 * seg + j / 3;
            let r = j % 3;
            assert!(HANGUL_NFD_IDX01[seg][j] as usize == if r == 0 { q } else { 64 + q });
            assert!(HANGUL_NFD_IDX2[seg][j] as usize == q);
            assert!(((HANGUL_NFD_SLOT2 >> j) & 1) == (r == 2) as u64);
            j += 1;
        }
        seg += 1;
    }
};

/// Fixed-stride AVX-512 VBMI2 + GFNI Hangul `NFC -> NFD/NFKD` streaming kernel (see above).
///
/// Entry: `*idx` is a character boundary. Emits the normalization of `bytes[*idx..new]` into `dst`
/// and leaves `*idx = new` on a character boundary; stops at the first character that is neither
/// ASCII, a Hangul syllable, nor calm, or when fewer than 64 bytes remain past the block.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vbmi2,gfni,bmi2,popcnt")]
pub(crate) fn stream_hangul_nfd_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let mut i = *idx;
    if i < 2 {
        return;
    }

    let hot_bits = _mm512_set1_epi64((if COMPAT { HOT_BITS_NFKD } else { HOT_BITS_NFD }) as i64);
    let sh1 = unsafe { _mm512_loadu_si512(HANGUL_NFD_SH1.as_ptr().cast()) };
    let sh2 = unsafe { _mm512_loadu_si512(HANGUL_NFD_SH2.as_ptr().cast()) };
    let c_c0 = _mm512_set1_epi8(0xC0u8 as i8);
    let c_ea = _mm512_set1_epi8(0xEAu8 as i8);
    let c_4 = _mm512_set1_epi8(4);
    let c_3f = _mm512_set1_epi8(0x3F);
    let c_3000 = _mm512_set1_epi16(0x3000);
    let c_57066 = _mm512_set1_epi16(57_066u16 as i16);
    let c_37450 = _mm512_set1_epi16(37_450u16 as i16);
    let c_112 = _mm512_set1_epi16(112);
    let c_21 = _mm512_set1_epi16(21);
    let c_80 = _mm512_set1_epi8(0x80u8 as i8);
    let c_93 = _mm512_set1_epi8(0x93u8 as i8);
    let c_a1 = _mm512_set1_epi8(0xA1u8 as i8);
    let c_9c = _mm512_set1_epi8(0x9Cu8 as i8);
    let c_e1 = _mm512_set1_epi8(0xE1u8 as i8);
    let c_84 = _mm512_set1_epi8(0x84u8 as i8);
    let c_85 = _mm512_set1_epi8(0x85u8 as i8);
    let gf_h = _mm512_set1_epi64(GF_HANGUL_H as i64);
    let gf_shr2 = _mm512_set1_epi64(GF_SHR2 as i64);
    let gf_bit7 = _mm512_set1_epi64(GF_BIT7_TO_0 as i64);

    let mut d = dst.dst;
    while i + 64 <= len {
        if (dst.end as usize - d as usize) < 192 {
            dst.dst = d;
            dst.grow(192);
            d = dst.dst;
        }
        // SAFETY: `2 <= i` and `i + 64 <= len`, so all three windows `i-2..i+64` are in bounds.
        let (b0, b1, b2) = unsafe {
            let p = ptr.add(i - 2);
            (
                _mm512_loadu_si512(p.cast()),
                _mm512_loadu_si512(p.add(1).cast()),
                _mm512_loadu_si512(p.add(2).cast()),
            )
        };

        // Lane roles, early (from bytes alone).
        let ascii = !_mm512_movepi8_mask(b0);
        let lead = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(b0, c_ea), c_4); // `EA..ED`
        let role1 = lead << 1;
        let role2 = lead << 2;
        let leads = _mm512_cmpge_epu8_mask(b0, c_c0);
        let copyable = !ascii & !_mm512_mask_bitshuffle_epi64_mask(leads, hot_bits, b0);
        let copy = copyable & !(role1 | role2);

        // `L`, `V`, `4T` for every lane (meaningful on syllable leads).
        let h = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8::<0>(b0, gf_h), b1);
        let x2 = _mm512_and_si512(b2, c_3f);
        let x4 = _mm512_add_epi8(_mm512_add_epi8(x2, x2), _mm512_add_epi8(x2, x2));
        let div = |w: __m512i| {
            let s4 = _mm512_sub_epi16(w, c_3000);
            let l = _mm512_srli_epi16::<11>(_mm512_mulhi_epu16(s4, c_57066));
            let q = _mm512_srli_epi16::<6>(_mm512_mulhi_epu16(s4, c_37450));
            let t4 = _mm512_sub_epi16(s4, _mm512_mullo_epi16(q, c_112));
            let v = _mm512_sub_epi16(q, _mm512_mullo_epi16(l, c_21));
            (l, v, t4)
        };
        let (l_lo, v_lo, t_lo) = div(_mm512_unpacklo_epi8(x4, h));
        let (l_hi, v_hi, t_hi) = div(_mm512_unpackhi_epi8(x4, h));
        let lb = _mm512_add_epi8(_mm512_packus_epi16(l_lo, l_hi), c_80);
        let vb = _mm512_add_epi8(_mm512_packus_epi16(v_lo, v_hi), c_a1);
        let t4 = _mm512_packus_epi16(t_lo, t_hi);
        let y = _mm512_add_epi8(t4, c_9c);
        let tnz = _mm512_test_epi8_mask(t4, t4) & lead;

        // Validity, late: only trims what is kept, never what is computed.
        let invalid = lead & _mm512_cmpge_epu8_mask(lb, c_93);
        let bad = !((ascii | lead | copyable) & !invalid) & NFD_LANES;
        let own = if bad == 0 {
            NFD_LANES
        } else {
            NFD_LANES & ((1u64 << bad.trailing_zeros()) - 1)
        };

        let vb_sh = _mm512_permutexvar_epi8(sh1, vb);
        let y_sh = _mm512_permutexvar_epi8(sh2, y);
        let t_b2 = _mm512_gf2p8affine_epi64_epi8::<0x80>(y_sh, gf_shr2);
        let t_b1 = _mm512_gf2p8affine_epi64_epi8::<0x87>(y_sh, gf_bit7);

        let p0 = _mm512_mask_blend_epi8(ascii | copy, c_e1, b0);
        let p1 = _mm512_mask_mov_epi8(_mm512_mask_mov_epi8(c_84, role1, c_85), role2, t_b1);
        let p2 = _mm512_mask_mov_epi8(_mm512_mask_mov_epi8(lb, role1, vb_sh), role2, t_b2);

        let hk = lead | role1 | (role2 & (tnz << 2));
        let k0 = (ascii | copy | hk) & own;
        let k12 = hk & own;

        for seg in 0..3 {
            let sh = 2 + 20 * seg;
            let keep = _pdep_u64((k0 >> sh) & 0xF_FFFF, HANGUL_NFD_PDEP)
                | (_pdep_u64((k12 >> sh) & 0xF_FFFF, HANGUL_NFD_PDEP) * 6);
            // SAFETY: tables are 64 B; `d` has >= 192 B of capacity, each store writes 64 B and
            // advances by at most 60.
            unsafe {
                let mut o = _mm512_permutex2var_epi8(p0, _mm512_loadu_si512(HANGUL_NFD_IDX01[seg].as_ptr().cast()), p1);
                o = _mm512_mask_permutexvar_epi8(
                    o,
                    HANGUL_NFD_SLOT2,
                    _mm512_loadu_si512(HANGUL_NFD_IDX2[seg].as_ptr().cast()),
                    p2,
                );
                _mm512_storeu_si512(d.cast(), _mm512_maskz_compress_epi8(keep, o));
                d = d.add(keep.count_ones() as usize);
            }
        }

        // Control, not data: the clean path steps by a constant and never waits for `bad`.
        if bad != 0 {
            i += bad.trailing_zeros() as usize - 2;
            break;
        }
        i += NFD_STRIDE;
    }

    // A clean block may end inside a character it started (its tail bytes belong to the next
    // block): retract that character's output, 3 bytes per owned byte for a syllable and 1 for a
    // copied character, and stop at its start.
    if i < len {
        let mut j = i;
        while (unsafe { *bytes.get_unchecked(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            let per = if unsafe { *bytes.get_unchecked(j) }.wrapping_sub(0xEA) <= 3 {
                3
            } else {
                1
            };
            d = unsafe { d.sub(per * (i - j)) };
            i = j;
        }
    }
    dst.dst = d;
    *idx = i;
}

// Hangul `NFD -> NFC/NFKC`: fixed 48 B stride, every input byte owns at most 1 output byte.
//
//   ASCII, bytes of NFC/NFKC-calm characters -> [b]        (kept)
//   Hangul `L` bytes `p, p+1, p+2`           -> [e0,e1,e2] (kept, `valid_l * 7`)
//   Hangul `V` bytes `p+3..p+5`              -> dropped
//   Hangul `T` bytes `p+6..p+8` (if `has_t`) -> dropped
//
// Block `i` owns input bytes `i..i+48`, read through a 64 B window at `i - 8` (lanes `8..56`):
// lanes `0..8` see any `L` started in the previous block whose `V`/`T` tail reaches into `8..16`,
// and lanes `56..64` provide lookahead for `is_v >> 3` and `is_t >> 6` up to lane `55`. Nothing
// but `i += 48` and the output pointer is carried between blocks, and each block emits with a
// single `vpcompressb` store.

const NFC_STRIDE: usize = 48;
const NFC_LANES: u64 = ((1u64 << 48) - 1) << 8;

const GF_BIT0_TO_6: u64 = 0x0100; // bit 0 -> bit 6 (`0x86 -> 0x00`, `0x87 -> 0x40`)

// Compile-time proofs for the fixed-stride Hangul NFC kernel.
const _: () = {
    // A. `0xE1` is hot in both NFC and NFKC, so lone jamo never enter `copyable`.
    assert!(((HOT_BITS_NFC >> (0xE1 - 0xC0)) & 1) != 0);
    assert!(((HOT_BITS_NFKC >> (0xE1 - 0xC0)) & 1) != 0);
    // B. `low = gf2p8affine(b1, GF_HANGUL_H, 0x80) ^ b2` gives the exact low byte of `U+1100..11FF`
    //    for every `b1 in 0x84..=0x87`, `b2 in 0x80..=0xBF`, unifying `L/V/T` into 3 single-range tests.
    let mut b1 = 0x84u32;
    while b1 <= 0x87 {
        let mut b2 = 0x80u32;
        while b2 <= 0xBF {
            let low = gf2p8affine_u8(b1 as u8, GF_HANGUL_H, 0x80) ^ b2 as u8;
            let cp = 0x1000 | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
            assert!(cp == 0x1100 + low as u32);
            assert!((low <= 0x12) == (cp >= L_BASE && cp < L_BASE + L_COUNT));
            assert!((low.wrapping_sub(0x61) <= 20) == (cp >= V_BASE && cp < V_BASE + V_COUNT));
            assert!((low.wrapping_sub(0xA8) <= 26) == (cp > T_BASE && cp < T_BASE + T_COUNT));
            b2 += 1;
        }
        b1 += 1;
    }
    // C. Branchless `t_idx` from `(t1, t2)` via GFNI (`bit0 -> bit6`).
    let mut t = 1u32;
    while t < T_COUNT {
        let cp = T_BASE + t;
        let t1 = (0x80 | ((cp >> 6) & 0x3F)) as u8;
        let t2 = (0x80 | (cp & 0x3F)) as u8;
        let got = t2.wrapping_sub(0xA7).wrapping_add(gf2p8affine_u8(t1, GF_BIT0_TO_6, 0));
        assert!(got as u32 == t);
        t += 1;
    }
    // D. Composition + zero-shift `mulhi_epu16` (`16` = `>> 12`, `1024` = `>> 6`) UTF-8 encoding
    //    across all 11,172 Hangul syllables.
    let mut l = 0u32;
    while l < L_COUNT {
        let mut v = 0u32;
        while v < V_COUNT {
            let mut t = 0u32;
            while t < T_COUNT {
                let cp = S_BASE + l * N_COUNT + v * T_COUNT + t;
                let e0 = ((cp * 16) >> 16) | 0xE0;
                let e1 = (((cp * 1024) >> 16) & 0x3F) | 0x80;
                let e2 = (cp & 0x3F) | 0x80;
                assert!(e0 == (0xE0 | (cp >> 12)));
                assert!(e1 == (0x80 | ((cp >> 6) & 0x3F)));
                assert!(e2 == (0x80 | (cp & 0x3F)));
                t += 1;
            }
            v += 1;
        }
        l += 1;
    }
};

/// Fixed-stride AVX-512 VBMI2 + GFNI Hangul `NFD -> NFC/NFKC` streaming kernel (see above).
///
/// Entry: `*idx >= 8` is a character boundary at a Hangul `L` jamo. Emits the normalization of
/// `bytes[*idx..new]` into `dst` and leaves `*idx = new` on a safe NFC/NFKC boundary (EOF,
/// ASCII, `L`, or a retracted calm starter so no subsequent `verify_span` can rewind past `new`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vbmi2,gfni,popcnt")]
pub(crate) fn stream_hangul_nfc_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 8 {
        return;
    }

    let hot_bits = _mm512_set1_epi64((if COMPAT { HOT_BITS_NFKC } else { HOT_BITS_NFC }) as i64);
    let sh1 = unsafe { _mm512_loadu_si512(HANGUL_NFD_SH1.as_ptr().cast()) };
    let sh2 = unsafe { _mm512_loadu_si512(HANGUL_NFD_SH2.as_ptr().cast()) };

    let b512 = |x: u8| _mm512_set1_epi8(x as i8);
    let c_c0 = b512(0xC0);
    let c_e1 = b512(0xE1);
    let c_fc = b512(0xFC);
    let c_84 = b512(0x84);
    let c_12 = b512(0x12);
    let c_61 = b512(0x61);
    let c_20 = b512(20);
    let c_a8 = b512(0xA8);
    let c_26 = b512(26);
    let c_a1 = b512(0xA1);
    let c_80 = b512(0x80);
    let c_a7 = b512(0xA7);
    let c_e0 = b512(0xE0);
    let zero = _mm512_setzero_si512();

    let c_ac00 = _mm512_set1_epi16(S_BASE as u16 as i16);
    let c_588 = _mm512_set1_epi16(N_COUNT as i16);
    let c_28 = _mm512_set1_epi16(T_COUNT as i16);
    let c_16 = _mm512_set1_epi16(16);
    let c_1024 = _mm512_set1_epi16(1024);
    let c_3f_16 = _mm512_set1_epi16(0x3F);
    let gf_h = _mm512_set1_epi64(GF_HANGUL_H as i64);
    let gf_b0_6 = _mm512_set1_epi64(GF_BIT0_TO_6 as i64);

    let mut d = dst.dst;
    while i + 64 <= len {
        if (dst.end as usize - d as usize) < 64 {
            dst.dst = d;
            dst.grow(64);
            d = dst.dst;
        }
        // SAFETY: `8 <= i` and `i + 64 <= len`, so `p..p+72` (`i-8..i+64`) are all in bounds.
        let (b0, b1, b2, b5, b7, b8) = unsafe {
            let p = ptr.add(i - 8);
            (
                _mm512_loadu_si512(p.cast()),
                _mm512_loadu_si512(p.add(1).cast()),
                _mm512_loadu_si512(p.add(2).cast()),
                _mm512_loadu_si512(p.add(5).cast()),
                _mm512_loadu_si512(p.add(7).cast()),
                _mm512_loadu_si512(p.add(8).cast()),
            )
        };

        let ascii = !_mm512_movepi8_mask(b0);
        // Collapse `b0 == E1 && b1 in 84..87` into 1 mask compare and `U+1100..11FF` into 1 byte `low`.
        let e1_err = _mm512_or_si512(
            _mm512_xor_si512(b0, c_e1),
            _mm512_xor_si512(_mm512_and_si512(b1, c_fc), c_84),
        );
        let is_e1_blk = _mm512_cmpeq_epi8_mask(e1_err, zero);
        let low = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8::<0x80>(b1, gf_h), b2);
        let is_l = _mm512_mask_cmple_epu8_mask(is_e1_blk, low, c_12);
        let is_v = _mm512_mask_cmple_epu8_mask(is_e1_blk, _mm512_sub_epi8(low, c_61), c_20);
        let is_t = _mm512_mask_cmple_epu8_mask(is_e1_blk, _mm512_sub_epi8(low, c_a8), c_26);

        let valid_l = is_l & (is_v >> 3);
        let has_t = valid_l & (is_t >> 6);
        // Adjacent `valid_l` bits are >= 6 apart, so `* 7` never carries.
        let l_bytes = valid_l.wrapping_mul(7);
        // L + V bytes are 6 in a row and `has_t` bits are >= 9 apart: `* 0x3F` and `* 0x1C0` never carry.
        let syl_bytes = valid_l.wrapping_mul(0x3F) | has_t.wrapping_mul(0x1C0);

        let leads = _mm512_cmpge_epu8_mask(b0, c_c0);
        let copyable = !ascii & !_mm512_mask_bitshuffle_epi64_mask(leads, hot_bits, b0);
        let copy = copyable & !syl_bytes;
        let bad = !(ascii | copyable | syl_bytes) & NFC_LANES;
        let own = if bad == 0 {
            NFC_LANES
        } else {
            NFC_LANES & ((1u64 << bad.trailing_zeros()) - 1)
        };

        // Compose `L + V (+ T) -> (e0, e1, e2)` for every lane (zero vector shifts!).
        // On `is_l` lanes, `low` is already `l_idx` (`0..18`).
        let l8 = low;
        let v8 = _mm512_sub_epi8(b5, c_a1);
        let t_raw = _mm512_add_epi8(
            _mm512_sub_epi8(b8, c_a7),
            _mm512_gf2p8affine_epi64_epi8::<0>(b7, gf_b0_6),
        );
        let t8 = _mm512_maskz_mov_epi8(has_t, t_raw);

        let compose = |l: __m512i, v: __m512i, t: __m512i| {
            let lv = _mm512_add_epi16(_mm512_mullo_epi16(l, c_588), _mm512_mullo_epi16(v, c_28));
            let cp = _mm512_add_epi16(c_ac00, _mm512_add_epi16(lv, t));
            (
                _mm512_mulhi_epu16(cp, c_16),
                _mm512_and_si512(_mm512_mulhi_epu16(cp, c_1024), c_3f_16),
                _mm512_and_si512(cp, c_3f_16),
            )
        };
        let (e0_lo, e1_lo, e2_lo) = compose(
            _mm512_unpacklo_epi8(l8, zero),
            _mm512_unpacklo_epi8(v8, zero),
            _mm512_unpacklo_epi8(t8, zero),
        );
        let (e0_hi, e1_hi, e2_hi) = compose(
            _mm512_unpackhi_epi8(l8, zero),
            _mm512_unpackhi_epi8(v8, zero),
            _mm512_unpackhi_epi8(t8, zero),
        );
        let e0 = _mm512_or_si512(_mm512_packus_epi16(e0_lo, e0_hi), c_e0);
        let e1 = _mm512_or_si512(_mm512_packus_epi16(e1_lo, e1_hi), c_80);
        let e2 = _mm512_or_si512(_mm512_packus_epi16(e2_lo, e2_hi), c_80);

        let e1_sh = _mm512_permutexvar_epi8(sh1, e1);
        let e2_sh = _mm512_permutexvar_epi8(sh2, e2);

        let mut out = _mm512_mask_mov_epi8(b0, valid_l, e0);
        out = _mm512_mask_mov_epi8(out, valid_l << 1, e1_sh);
        out = _mm512_mask_mov_epi8(out, valid_l << 2, e2_sh);

        let keep = (ascii | copy | l_bytes) & own;
        // SAFETY: `d` has >= 64 B of capacity; `keep` has at most 48 bits set.
        unsafe {
            _mm512_storeu_si512(d.cast(), _mm512_maskz_compress_epi8(keep, out));
            d = d.add(keep.count_ones() as usize);
        }

        // Control, not data: the clean path steps by a constant and never waits for `bad`.
        if bad != 0 {
            i += bad.trailing_zeros() as usize - 8;
            break;
        }
        i += NFC_STRIDE;
    }

    // SAFETY: `bytes[start_i..i]` was streamed into the output ending at `d` (calm and `L` bytes
    // 1:1, `V`/`T` dropped), `start_i` is an `L` character boundary and `i <= len`.
    (i, d) = unsafe { hangul_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// Japanese Kana `NFD -> NFC/NFKC` streaming kernel (AVX-512 VBMI2 `vpcompressb`):
/// processes 60 B blocks of ASCII, Kanji (`E4..E9`), calm `E3` (+ `EF >= B9` for NFC), and
/// algebraic `Kana + E3 82 99/9A` pairs in-place via `vpaddb` + `vpcompressb`.
///
/// # Safety
/// Caller must guarantee `AVX-512F/BW/VL/VBMI/BITALG/VBMI2 + POPCNT`, `*idx >= 3`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vbmi2,popcnt")]
pub(crate) unsafe fn stream_kana_nfc_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const LANES_60: u64 = (1u64 << 60) - 1;
    const LANES_61: u64 = (1u64 << 61) - 1;
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    let dak_base_vec = _mm512_set1_epi64((KANA_DAKUTEN_64 >> 1) as i64);
    let han_base_vec = _mm512_set1_epi64((KANA_HANDAKUTEN_64 >> 2) as i64);

    let mut d = dst.dst;
    let mut end = dst.end;

    while i + 66 <= len {
        if (end as usize - d as usize) < 80 {
            dst.dst = d;
            dst.grow(80);
            d = dst.dst;
            end = dst.end;
        }
        let p = unsafe { ptr.add(i) };
        let v0 = unsafe { _mm512_loadu_si512(p.cast()) };
        let v1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
        let v2 = unsafe { _mm512_loadu_si512(p.add(2).cast()) };

        let is_e3 = _mm512_cmpeq_epi8_mask(v0, b(0xE3));
        let e3_82 = _mm512_mask_cmpeq_epi8_mask(is_e3, v1, b(0x82));
        let m_dak_all = _mm512_mask_cmpeq_epi8_mask(e3_82, v2, b(0x99)) & LANES_61;
        let m_han_all = _mm512_mask_cmpeq_epi8_mask(e3_82, v2, b(0x9A)) & LANES_61;
        let m_mark_all = m_dak_all | m_han_all;

        let leads = _mm512_cmpge_epu8_mask(v0, b(0xC0)) & LANES_60;
        let calm_kanji = _mm512_mask_cmple_epu8_mask(leads, _mm512_sub_epi8(v0, b(0xE4)), b(5));
        let ef_calm = if !COMPAT {
            _mm512_mask_cmpge_epu8_mask(_mm512_mask_cmpeq_epi8_mask(leads, v0, b(0xEF)), v1, b(0xB9))
        } else {
            0
        };
        let e3_leads = leads & is_e3;
        let (ef_fw, sp_3000) = if COMPAT {
            let is_ef = _mm512_mask_cmpeq_epi8_mask(leads, v0, b(0xEF));
            let is_bc = _mm512_mask_cmpge_epu8_mask(_mm512_mask_cmpeq_epi8_mask(is_ef, v1, b(0xBC)), v2, b(0x81));
            let is_bd = _mm512_mask_cmple_epu8_mask(_mm512_mask_cmpeq_epi8_mask(is_ef, v1, b(0xBD)), v2, b(0x9E));
            let sp = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(e3_leads, v1, b(0x80)), v2, b(0x80));
            (is_bc | is_bd, sp)
        } else {
            (0, 0)
        };
        let fw_all = ef_fw | sp_3000;
        let e3_calm = if !COMPAT {
            let e3_bad80 = _mm512_mask_cmple_epu8_mask(
                _mm512_mask_cmpeq_epi8_mask(e3_leads, v1, b(0x80)),
                _mm512_sub_epi8(v2, b(0xAA)),
                b(5),
            );
            e3_leads & !e3_bad80 & !m_mark_all
        } else {
            let p80 = _mm512_mask_cmple_epu8_mask(
                _mm512_mask_cmpeq_epi8_mask(e3_leads, v1, b(0x80)),
                _mm512_sub_epi8(v2, b(0x81)),
                b(0x28),
            );
            let p81 = _mm512_mask_cmpeq_epi8_mask(e3_leads, v1, b(0x81));
            let p82 = _mm512_mask_cmpgt_epu8_mask(e3_82 & e3_leads, _mm512_sub_epi8(v2, b(0x99)), b(6));
            let p83 = _mm512_mask_cmpneq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(e3_leads, v1, b(0x83)), v2, b(0xBF));
            let p90 = _mm512_mask_cmpge_epu8_mask(e3_leads, v1, b(0x90));
            p80 | p81 | p82 | p83 | p90
        };
        if (leads & !calm_kanji & !ef_calm & !e3_calm & !m_mark_all & !fw_all) != 0 {
            break;
        }

        if (m_mark_all | fw_all) == 0 {
            unsafe { _mm512_storeu_si512(d.cast(), v0) };
            d = unsafe { d.add(60) };
            i += 60;
            continue;
        }

        if (m_mark_all & 7) != 0 || (m_mark_all & (m_mark_all << 3)) != 0 {
            break;
        }
        let mut stride = if (m_mark_all & (7u64 << 58)) != 0 {
            55 + (m_mark_all >> 58).trailing_zeros() as usize
        } else {
            60
        };
        if COMPAT && (fw_all & (3u64 << (stride - 2))) != 0 {
            stride = (stride - 2) + ((fw_all >> (stride - 2)) & 3).trailing_zeros() as usize;
        }
        if (m_mark_all & (3u64 << (stride - 2))) != 0 {
            break;
        }
        let win = (1u64 << stride) - 1;
        let m_dak = m_dak_all & win;
        let m_han = m_han_all & win;
        let m_mark = m_dak | m_han;
        let fw = fw_all & win;
        if (m_mark | fw) == 0 {
            unsafe { _mm512_storeu_si512(d.cast(), v0) };
            d = unsafe { d.add(stride) };
            i += stride;
            continue;
        }

        let mut out = v0;
        let mut drop = 0u64;
        if m_mark != 0 {
            // Verify all `m_mark` lanes compose algebraically with `[k-3..k]`.
            let vm3 = unsafe { _mm512_loadu_si512(p.sub(3).cast()) };
            let vm2 = unsafe { _mm512_loadu_si512(p.sub(2).cast()) };
            let vm1 = unsafe { _mm512_loadu_si512(p.sub(1).cast()) };
            let prev_e3 = _mm512_mask_cmpeq_epi8_mask(m_mark, vm3, b(0xE3));
            let is_81 = _mm512_mask_cmpeq_epi8_mask(prev_e3, vm2, b(0x81));
            let is_82 = _mm512_mask_cmpeq_epi8_mask(prev_e3, vm2, b(0x82));
            let is_83 = _mm512_mask_cmpeq_epi8_mask(prev_e3, vm2, b(0x83));
            let ge_a0 = _mm512_mask_cmpge_epu8_mask(is_82 | is_83, vm1, b(0xA0));
            let is_kana_64 = is_81 | (is_82 & ge_a0) | (is_83 & !ge_a0);
            let h = _mm512_xor_si512(vm1, _mm512_slli_epi16::<4>(_mm512_and_si512(vm2, b(2))));
            let ok_dak = _mm512_mask_bitshuffle_epi64_mask(is_kana_64 & m_dak, dak_base_vec, h);
            let ok_han = if m_han != 0 {
                _mm512_mask_bitshuffle_epi64_mask(is_kana_64 & m_han, han_base_vec, h)
            } else {
                0
            };
            if (ok_dak | ok_han) != m_mark {
                break;
            }

            let m_ta = _mm512_mask_cmpeq_epi8_mask(is_82 & m_dak, vm1, b(0xBF));
            out = _mm512_mask_add_epi8(out, m_dak >> 1, out, b(1));
            if m_han != 0 {
                out = _mm512_mask_add_epi8(out, m_han >> 1, out, b(2));
            }
            if m_ta != 0 {
                out = _mm512_mask_add_epi8(out, m_ta >> 2, out, b(1));
                out = _mm512_mask_sub_epi8(out, m_ta >> 1, out, b(0x40));
            }
            drop |= m_mark | (m_mark << 1) | (m_mark << 2);
        }
        if COMPAT && fw != 0 {
            // Contract Fullwidth ASCII (`EF BC 81..BF` / `EF BD 80..9E`) and `U+3000` (`E3 80 80`)
            // from 3 B -> 1 B ASCII in parallel via `vpcompressb`.
            let ef_w = ef_fw & win;
            let sp_w = sp_3000 & win;
            if ef_w != 0 {
                let hi = _mm512_and_si512(_mm512_slli_epi16::<6>(v1), b(0x40));
                let lo = _mm512_and_si512(v2, b(0x3F));
                let ascii = _mm512_add_epi8(_mm512_or_si512(hi, lo), b(0x20));
                out = _mm512_mask_mov_epi8(out, ef_w, ascii);
            }
            if sp_w != 0 {
                out = _mm512_mask_mov_epi8(out, sp_w, b(0x20));
            }
            drop |= (fw << 1) | (fw << 2);
        }
        let keep = win & !drop;
        unsafe { _mm512_mask_compressstoreu_epi8(d.cast(), keep, out) };
        d = unsafe { d.add(keep.count_ones() as usize) };
        i += stride;
    }

    (i, d) = unsafe { kana_nfc_exit_retract::<COMPAT>(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// Japanese Kana `NFC -> NFD/NFKD` streaming kernel (AVX-512):
/// classifies 60 B blocks of ASCII, Kanji (`E4..E9`), calm `E3 80..83` (+ `EF >= B9` for NFD),
/// and algebraic voiced Kana via 2× `vpermb`, copying clean stretches 60 B at a time and emitting
/// voiced Kana with a single 8 B unaligned store.
///
/// # Safety
/// Caller must guarantee `AVX-512F/BW/VL/VBMI` and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn stream_kana_nfd_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const LANES_60: u64 = (1u64 << 60) - 1;
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    let noncalm_tbl = unsafe { _mm512_load_si512(E3_NFD_NONCALM_ZMM.0.as_ptr().cast()) };
    let voiced_tbl = unsafe { _mm512_load_si512(E3_KANA_ALG_VOICED_ZMM.0.as_ptr().cast()) };
    let x = 0x8040_2010_0804_0201u64 as i64;
    let bit_lut = _mm512_setr_epi64(x, 0, x, 0, x, 0, x, 0);
    let compat_off = b(if COMPAT { 32 } else { 0 });

    let mut d = dst.dst;
    let mut end = dst.end;

    while i + 76 <= len {
        if (end as usize - d as usize) < 144 {
            dst.dst = d;
            dst.grow(144);
            d = dst.dst;
            end = dst.end;
        }
        let p = unsafe { ptr.add(i) };
        let v0 = unsafe { _mm512_loadu_si512(p.cast()) };
        let v1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
        let v2 = unsafe { _mm512_loadu_si512(p.add(2).cast()) };

        let leads = _mm512_cmpge_epu8_mask(v0, b(0xC0)) & LANES_60;
        let kanji = _mm512_mask_cmple_epu8_mask(leads, _mm512_sub_epi8(v0, b(0xE4)), b(5));
        let ef_calm = if !COMPAT {
            _mm512_mask_cmpge_epu8_mask(_mm512_mask_cmpeq_epi8_mask(leads, v0, b(0xEF)), v1, b(0xB9))
        } else {
            0
        };
        let ef_fw = if COMPAT {
            let is_ef = _mm512_mask_cmpeq_epi8_mask(leads, v0, b(0xEF));
            let is_bc = _mm512_mask_cmpge_epu8_mask(_mm512_mask_cmpeq_epi8_mask(is_ef, v1, b(0xBC)), v2, b(0x81));
            let is_bd = _mm512_mask_cmple_epu8_mask(_mm512_mask_cmpeq_epi8_mask(is_ef, v1, b(0xBD)), v2, b(0x9E));
            is_bc | is_bd
        } else {
            0
        };
        let e3 = _mm512_mask_cmpeq_epi8_mask(leads, v0, b(0xE3));
        if (leads & !kanji & !ef_calm & !ef_fw & !e3) != 0 {
            break;
        }

        let mut voiced = 0u64;
        let mut han = 0u64;
        let mut sp_3000 = 0u64;
        if e3 != 0 {
            let e3_cjk_a = _mm512_mask_cmpge_epu8_mask(e3, v1, b(0x90));
            let e3_chk = e3 ^ e3_cjk_a;
            if e3_chk != 0 {
                let sub = _mm512_sub_epi8(v1, b(0x80));
                if _mm512_mask_cmpgt_epu8_mask(e3_chk, sub, b(3)) != 0 {
                    break;
                }
                let marks = _mm512_mask_cmple_epu8_mask(
                    _mm512_mask_cmpeq_epi8_mask(e3_chk, v1, b(0x82)),
                    _mm512_sub_epi8(v2, b(0x99)),
                    b(1),
                );
                if marks != 0 {
                    break;
                }
                if COMPAT {
                    sp_3000 =
                        _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(e3_chk, v1, b(0x80)), v2, b(0x80));
                }
                let idx = _mm512_or_si512(
                    _mm512_and_si512(_mm512_slli_epi16(sub, 3), b(0x18)),
                    _mm512_and_si512(_mm512_srli_epi16(v2, 3), b(7)),
                );
                let bmsk = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(v2, b(7)));
                let noncalm = _mm512_mask_test_epi8_mask(
                    e3_chk,
                    _mm512_permutexvar_epi8(_mm512_or_si512(idx, compat_off), noncalm_tbl),
                    bmsk,
                );
                voiced = _mm512_mask_test_epi8_mask(e3_chk, _mm512_permutexvar_epi8(idx, voiced_tbl), bmsk);
                if (noncalm & !voiced & !sp_3000) != 0 {
                    break;
                }
                if voiced != 0 {
                    han = _mm512_mask_test_epi8_mask(
                        voiced,
                        _mm512_permutexvar_epi8(_mm512_or_si512(idx, b(32)), voiced_tbl),
                        bmsk,
                    );
                }
            }
        }

        let fw = ef_fw | sp_3000;
        let hot = voiced | fw;
        let stride = if (hot & (3u64 << 58)) != 0 {
            58 + (hot >> 58).trailing_zeros() as usize
        } else {
            60
        };
        let win = (1u64 << stride) - 1;
        let hot_w = hot & win;

        if hot_w == 0 {
            unsafe { _mm512_storeu_si512(d.cast(), v0) };
            d = unsafe { d.add(stride) };
            i += stride;
            continue;
        }

        let mut prev = 0usize;
        let mut vm = hot_w;
        while vm != 0 {
            let tz = vm.trailing_zeros() as usize;
            vm &= vm - 1;
            let run = tz - prev;
            if run != 0 {
                unsafe {
                    if run <= 16 {
                        (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                    } else {
                        core::ptr::copy_nonoverlapping(p.add(prev), d, run);
                    }
                    d = d.add(run);
                }
            }
            let b1 = unsafe { *p.add(tz + 1) };
            let b2 = unsafe { *p.add(tz + 2) };
            if COMPAT && ((fw >> tz) & 1) != 0 {
                let ascii = if unsafe { *p.add(tz) } == 0xE3 {
                    0x20u8
                } else {
                    ((b1 << 6) | (b2 & 0x3F)).wrapping_add(0x20)
                };
                unsafe {
                    *d = ascii;
                    d = d.add(1);
                }
                prev = tz + 3;
                continue;
            }
            let delta = 1u8 + (((han >> tz) & 1) as u8);
            let (o1, o2) = if b1 == 0x83 && b2 == 0x80 {
                (0x82u8, 0xBFu8)
            } else {
                (b1, b2 - delta)
            };
            let mark = 0x98u8 + delta;
            let word = 0x0000_0082_E300_00E3u64 | ((o1 as u64) << 8) | ((o2 as u64) << 16) | ((mark as u64) << 40);
            unsafe {
                (d as *mut u64).write_unaligned(word.to_le());
                d = d.add(6);
            }
            prev = tz + 3;
        }
        let rem = stride - prev;
        if rem != 0 {
            unsafe {
                if rem <= 16 {
                    (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                } else {
                    core::ptr::copy_nonoverlapping(p.add(prev), d, rem);
                }
                d = d.add(rem);
            }
        }
        i += stride;
    }

    (i, d) = unsafe { kana_nfd_exit_retract::<COMPAT>(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

const LATIN_NFD_STRIDE: usize = 62;
const LATIN_NFD_LANES: u64 = ((1u64 << 62) - 1) << 1;

const fn latin_nfd_seg_idx(seg: usize) -> [u8; 64] {
    let mut a = [0u8; 64];
    let mut j = 0usize;
    while j < 62 {
        a[j] = if j % 2 == 0 { (1 + 31 * seg + j / 2) as u8 } else { 64 };
        j += 1;
    }
    a
}
static LATIN_NFD_IDX: [[u8; 64]; 2] = [latin_nfd_seg_idx(0), latin_nfd_seg_idx(1)];

/// Fixed-stride AVX-512 VBMI2 Latin (`C3..C5` = `U+00C0..=U+017F`) `NFC -> NFD/NFKD` streaming
/// kernel: 62 B/iter, expanding every decomposable `C3..C5` from 2 B -> 3 B (`[base, 0xCC, mark]`)
/// via 4 permutes over `LATIN_NFD_{BASE,MARK}` and 2× `vpermt2b + pdep + vpcompressb`.
///
/// # Safety
/// Caller must guarantee `AVX-512 BITALG + VBMI2 + BMI2 + POPCNT`, `*idx >= 1`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vbmi2,bmi2,popcnt")]
pub(crate) unsafe fn stream_latin_nfd_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 1 {
        return;
    }

    let hot_bits = _mm512_set1_epi64((if COMPAT { HOT_BITS_NFKD } else { HOT_BITS_NFD }) as i64);
    let sh1 = unsafe { _mm512_loadu_si512(HANGUL_NFD_SH1.as_ptr().cast()) };
    let base_c3 = unsafe { _mm512_load_si512(LATIN_NFD_BASE[0].0.as_ptr().cast()) };
    let base_c4 = unsafe { _mm512_load_si512(LATIN_NFD_BASE[1].0.as_ptr().cast()) };
    let base_c5 = unsafe { _mm512_load_si512(LATIN_NFD_BASE[2].0.as_ptr().cast()) };
    let mark_c3 = unsafe { _mm512_load_si512(LATIN_NFD_MARK[0].0.as_ptr().cast()) };
    let mark_c4 = unsafe { _mm512_load_si512(LATIN_NFD_MARK[1].0.as_ptr().cast()) };
    let mark_c5 = unsafe { _mm512_load_si512(LATIN_NFD_MARK[2].0.as_ptr().cast()) };
    let seg_idx0 = unsafe { _mm512_loadu_si512(LATIN_NFD_IDX[0].as_ptr().cast()) };
    let seg_idx1 = unsafe { _mm512_loadu_si512(LATIN_NFD_IDX[1].as_ptr().cast()) };

    let bv = |x: u8| _mm512_set1_epi8(x as i8);
    let c_c0 = bv(0xC0);
    let c_c3 = bv(0xC3);
    let c_c4 = bv(0xC4);
    let c_fe = bv(0xFE);
    let c_3f = bv(0x3F);
    let c_40 = bv(0x40);
    let c_cc = bv(0xCC);
    let c_01 = bv(1);

    let mut d = dst.dst;
    let mut end = dst.end;
    while i + 64 <= len {
        if (end as usize - d as usize) < 128 {
            dst.dst = d;
            dst.grow(128);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `1 <= i` and `i + 64 <= len`, so `i-1..i+64` are all in bounds.
        let (b0, b1) = unsafe {
            let p = ptr.add(i - 1);
            (_mm512_loadu_si512(p.cast()), _mm512_loadu_si512(p.add(1).cast()))
        };

        let ascii = !_mm512_movepi8_mask(b0);
        let m_c3 = _mm512_cmpeq_epi8_mask(b0, c_c3);
        let m_c45 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(b0, c_fe), c_c4);
        let m_lat = m_c3 | m_c45;
        let leads = _mm512_cmpge_epu8_mask(b0, c_c0);
        let copyable = !ascii & !_mm512_mask_bitshuffle_epi64_mask(leads, hot_bits, b0);

        let idx45 = _mm512_or_si512(
            _mm512_and_si512(b1, c_3f),
            _mm512_and_si512(_mm512_slli_epi16::<6>(b0), c_40),
        );
        let base = _mm512_mask_permutexvar_epi8(_mm512_permutex2var_epi8(base_c4, idx45, base_c5), m_c3, b1, base_c3);
        let mark = _mm512_mask_permutexvar_epi8(_mm512_permutex2var_epi8(mark_c4, idx45, mark_c5), m_c3, b1, mark_c3);
        let is_dec = m_lat & _mm512_movepi8_mask(mark);
        let bad_compat = if COMPAT {
            _mm512_mask_cmpeq_epi8_mask(m_lat, mark, c_01)
        } else {
            0
        };
        let bad = !(ascii | copyable | (m_lat & !bad_compat)) & LATIN_NFD_LANES;
        let own = if bad == 0 {
            LATIN_NFD_LANES
        } else {
            LATIN_NFD_LANES & ((1u64 << bad.trailing_zeros()) - 1)
        };

        let mark_sh1 = _mm512_permutexvar_epi8(sh1, mark);
        let p0 = _mm512_mask_mov_epi8(_mm512_mask_mov_epi8(b0, is_dec, base), is_dec << 1, mark_sh1);

        for (seg, sidx) in [(0usize, seg_idx0), (1usize, seg_idx1)] {
            let sh = 1 + 31 * seg;
            let m_own = (own >> sh) & 0x7FFF_FFFF;
            let m_dec = ((is_dec & own) >> sh) & 0x7FFF_FFFF;
            let keep = _pdep_u64(m_own, 0x5555_5555_5555_5555) | _pdep_u64(m_dec, 0xAAAA_AAAA_AAAA_AAAA);
            let o = _mm512_permutex2var_epi8(p0, sidx, c_cc);
            unsafe {
                _mm512_storeu_si512(d.cast(), _mm512_maskz_compress_epi8(keep, o));
                d = d.add(keep.count_ones() as usize);
            }
        }

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 1;
            break;
        }
        i += LATIN_NFD_STRIDE;
    }

    (i, d) = unsafe { latin_nfd_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

const LATIN_NFC_STRIDE: usize = 58;
const LATIN_NFC_OWN: u64 = ((1u64 << 58) - 1) << 2;
const LATIN_NFC_CAND: u64 = ((1u64 << 60) - 1) << 1;

static LATIN_NFC_SH_DN1: [u8; 64] = {
    let mut a = [0u8; 64];
    let mut j = 0usize;
    while j < 64 {
        a[j] = if j < 63 { (j + 1) as u8 } else { 63 };
        j += 1;
    }
    a
};

/// Zero-gather fixed-stride AVX-512 VBMI2 Latin (`ASCII letter + CC 80..BF -> C3..C5`)
/// `NFD -> NFC/NFKC` streaming kernel: 58 B/iter using the 128-slot compile-time displacement
/// perfect hash (`slot = (G[mark] + (ascii & 31)) & 127`) via pure `vpermb`/`vpermt2b` + a single
/// `vpcompressb` store.
///
/// # Safety
/// Caller must guarantee `AVX-512 BITALG + VBMI2 + POPCNT`, `*idx >= 3`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vbmi2,popcnt")]
pub(crate) unsafe fn stream_latin_nfc_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 3 || i >= len || unsafe { *ptr.add(i) } == 0xCC {
        return;
    }

    let hot_bits = _mm512_set1_epi64((if COMPAT { HOT_BITS_NFKC } else { HOT_BITS_NFC }) as i64);
    let g_vec = unsafe { _mm512_load_si512(LATIN_NFC_G.0.as_ptr().cast()) };
    let ver_lo = unsafe { _mm512_load_si512(LATIN_NFC_VER.0.as_ptr().cast()) };
    let ver_hi = unsafe { _mm512_load_si512(LATIN_NFC_VER.0.as_ptr().add(64).cast()) };
    let o0_lo = unsafe { _mm512_load_si512(LATIN_NFC_O0.0.as_ptr().cast()) };
    let o0_hi = unsafe { _mm512_load_si512(LATIN_NFC_O0.0.as_ptr().add(64).cast()) };
    let o1_lo = unsafe { _mm512_load_si512(LATIN_NFC_O1.0.as_ptr().cast()) };
    let o1_hi = unsafe { _mm512_load_si512(LATIN_NFC_O1.0.as_ptr().add(64).cast()) };
    let sh_dn1 = unsafe { _mm512_loadu_si512(LATIN_NFC_SH_DN1.as_ptr().cast()) };

    let bv = |x: u8| _mm512_set1_epi8(x as i8);
    let c_c0 = bv(0xC0);
    let c_cc = bv(0xCC);
    let c_df = bv(0xDF);
    let c_41 = bv(0x41);
    let c_1a = bv(26);
    let c_1f = bv(0x1F);
    let c_20 = bv(0x20);
    let c_3f = bv(0x3F);
    let c_40 = bv(0x40);
    let c_7f = bv(0x7F);
    let c_80 = bv(0x80);
    let c_c3 = bv(0xC3);
    let c_01 = bv(1);

    let mut d = dst.dst;
    let mut end = dst.end;
    while i + 64 <= len {
        if (end as usize - d as usize) < 64 {
            dst.dst = d;
            dst.grow(64);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `3 <= i` and `i + 64 <= len`, so `i-3..i+63` are all in bounds.
        let (pm1, v, p1) = unsafe {
            let p = ptr.add(i - 3);
            (
                _mm512_loadu_si512(p.cast()),
                _mm512_loadu_si512(p.add(1).cast()),
                _mm512_loadu_si512(p.add(2).cast()),
            )
        };

        let ascii = !_mm512_movepi8_mask(v);
        let is_cc = _mm512_cmpeq_epi8_mask(v, c_cc);
        let leads = _mm512_cmpge_epu8_mask(v, c_c0);
        let copyable = !ascii & !_mm512_mask_bitshuffle_epi64_mask(leads, hot_bits, v);
        let prev_alpha = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(_mm512_and_si512(pm1, c_df), c_41), c_1a);

        // 128-slot perfect displacement hash across all 64 lanes simultaneously (zero gather!).
        let g = _mm512_permutexvar_epi8(p1, g_vec);
        let slot = _mm512_and_si512(_mm512_add_epi8(g, _mm512_and_si512(pm1, c_1f)), c_7f);
        let vm = _mm512_permutex2var_epi8(ver_lo, slot, ver_hi);
        let m_idx = _mm512_and_si512(p1, c_3f);
        let is_lower = _mm512_test_epi8_mask(pm1, c_20);
        let forbid = _mm512_mask_blend_epi8(is_lower, c_80, c_40);
        let ver_ok = _mm512_cmpeq_epi8_mask(_mm512_and_si512(vm, c_3f), m_idx) & !_mm512_test_epi8_mask(vm, forbid);

        let bad_all = !(ascii | copyable | is_cc);
        let bad_cc = is_cc & (!prev_alpha | !ver_ok | (is_cc << 2) | (is_cc >> 2) | (bad_all >> 2));
        let bad = (bad_all | bad_cc | (bad_cc >> 1)) & LATIN_NFC_OWN;
        let m_comp = (is_cc & !bad_cc) & LATIN_NFC_CAND;

        let o0 = _mm512_permutex2var_epi8(o0_lo, slot, o0_hi);
        let o1_u = _mm512_permutex2var_epi8(o1_lo, slot, o1_hi);
        let is_c3 = _mm512_cmpeq_epi8_mask(o0, c_c3);
        let delta = _mm512_mask_blend_epi8(is_c3, c_01, c_20);
        let o1 = _mm512_mask_add_epi8(o1_u, is_lower, o1_u, delta);
        let o0_dn1 = _mm512_permutexvar_epi8(sh_dn1, o0);

        let out = _mm512_mask_mov_epi8(_mm512_mask_mov_epi8(v, m_comp >> 1, o0_dn1), m_comp, o1);
        let own = if bad == 0 {
            LATIN_NFC_OWN
        } else {
            LATIN_NFC_OWN & ((1u64 << bad.trailing_zeros()) - 1)
        };
        let keep = own & !(m_comp << 1);
        unsafe {
            _mm512_storeu_si512(d.cast(), _mm512_maskz_compress_epi8(keep, out));
            d = d.add(keep.count_ones() as usize);
        }

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 2;
            break;
        }
        i += LATIN_NFC_STRIDE;
    }

    (i, d) = unsafe { latin_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

#[derive(Copy, Clone)]
struct Stage2Vecs {
    hot: __m512i,
    g: __m512i,
    v_lo: __m512i,
    v_hi: __m512i,
    lo_lo: __m512i,
    lo_hi: __m512i,
    len_lo: __m512i,
    len_hi: __m512i,
}

impl Stage2Vecs {
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
    fn load<const NFD: bool, const COMPAT: bool>() -> Self {
        let (hot_bits, off_g, off_v, off_lo, off_len) = match (NFD, COMPAT) {
            (false, false) => (HOT_BITS_NFC, OFF_G, OFF_V, OFF_LO, OFF_LEN),
            (true, false) => (HOT_BITS_NFD, OFF_NFD_G, OFF_NFD_V, OFF_NFD_LO, OFF_NFD_LEN),
            (false, true) => (HOT_BITS_NFKC, OFF_NFKC_G, OFF_NFKC_V, OFF_NFKC_LO, OFF_NFKC_LEN),
            (true, true) => (HOT_BITS_NFKD, OFF_NFKD_G, OFF_NFKD_V, OFF_NFKD_LO, OFF_NFKD_LEN),
        };
        // SAFETY: `DATA` is 64-byte aligned and offsets are within `BIN_LEN`.
        unsafe {
            let p = DATA.0.as_ptr();
            Self {
                hot: _mm512_set1_epi64(hot_bits as i64),
                g: _mm512_load_si512(p.add(off_g).cast()),
                v_lo: _mm512_load_si512(p.add(off_v).cast()),
                v_hi: _mm512_load_si512(p.add(off_v + 64).cast()),
                lo_lo: _mm512_load_si512(p.add(off_lo).cast()),
                lo_hi: _mm512_load_si512(p.add(off_lo + 64).cast()),
                len_lo: _mm512_load_si512(p.add(off_len).cast()),
                len_hi: _mm512_load_si512(p.add(off_len + 64).cast()),
            }
        }
    }
}

#[derive(Copy, Clone)]
struct Stage2Hit {
    raw: u64,
    table: u64,
    two_b: u64,
    long: u64,
    v0: __m512i,
    v1: __m512i,
    v2: __m512i,
}

impl Stage2Hit {
    #[inline(always)]
    fn empty(v0: __m512i) -> Self {
        Self {
            raw: 0,
            table: 0,
            two_b: 0,
            long: 0,
            v0,
            v1: v0,
            v2: v0,
        }
    }
}

#[derive(Copy, Clone)]
struct BitTest512 {
    next: __m512i,
}

impl BitTest512 {
    #[inline(always)]
    fn from_next(next: __m512i) -> Self {
        Self { next }
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bitalg")]
    fn test(self, lane_mask: u64, bits: u64) -> u64 {
        _mm512_mask_bitshuffle_epi64_mask(lane_mask, _mm512_set1_epi64(bits as i64), self.next)
    }

    /// Refines up to 3 distinct active keys in `rem` against `off_hot` (and optional `off_decomp`
    /// for pure-mark detection), returning `(false_positives, pure_marks)`.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bitalg")]
    fn refine_keys(
        self,
        mut rem: u64,
        key_vec: __m512i,
        off_hot: usize,
        off_decomp: Option<usize>,
        mut key_at: impl FnMut(usize) -> (u8, usize),
    ) -> (u64, u64) {
        let mut fp = 0u64;
        let mut pure = 0u64;
        for _ in 0..3 {
            let tz = rem.trailing_zeros() as usize;
            let (k_byte, idx) = key_at(tz);
            let ms = _mm512_mask_cmpeq_epi8_mask(rem, key_vec, _mm512_set1_epi8(k_byte as i8));
            let hot_s = self.test(ms, read_u64(off_hot + idx * 8));
            fp |= ms & !hot_s;
            if let Some(off_d) = off_decomp
                && hot_s != 0
            {
                let decomp_s = self.test(hot_s, read_u64(off_d + idx * 8));
                pure |= hot_s & !decomp_s;
            }
            rem ^= ms;
            if rem == 0 {
                break;
            }
        }
        (fp, pure)
    }
}

#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
fn hangul_syl_mask(v0: __m512i, v1: __m512i) -> u64 {
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    _mm512_cmple_epu8_mask(_mm512_sub_epi8(v0, b(0xEB)), b(1))
        | _mm512_mask_cmpge_epu8_mask(_mm512_cmpeq_epi8_mask(v0, b(0xEA)), v1, b(0xB0))
        | _mm512_mask_cmple_epu8_mask(_mm512_cmpeq_epi8_mask(v0, b(0xED)), v1, b(0x9E))
}

/// Strips calm Thai vowels (`E0 B8 B4..B7`) and CJK punctuation (`E3 80 81..A9`) from compat
/// Stage-2 hits in SIMD so they never fall into scalar `nfk{c,d}_hot_bits`.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
fn strip_thai_cjk_compat(mut table_hit: u64, v0: __m512i, v1: __m512i, v2: __m512i) -> u64 {
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let e0_b8 = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(table_hit, v0, b(0xE0)), v1, b(0xB8));
    if e0_b8 != 0 {
        table_hit &= !_mm512_mask_cmple_epu8_mask(e0_b8, _mm512_sub_epi8(v2, b(0xB4)), b(3));
    }
    let e3_80 = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(table_hit, v0, b(0xE3)), v1, b(0x80));
    if e3_80 != 0 {
        table_hit &= !_mm512_mask_cmple_epu8_mask(e3_80, _mm512_sub_epi8(v2, b(0x81)), b(0x28));
    }
    table_hit
}

/// Branchless Stage-2 128-slot `(lead, mid)` interval check for a single 64-byte NFC chunk.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn stage2_nfc_64(v0: __m512i, p: *const u8, e0: __m512i, tbl: &Stage2Vecs) -> Stage2Hit {
    // SAFETY: caller guarantees `p + 66 <= bytes.as_ptr() + bytes.len()`.
    let v1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
    let v2 = unsafe { _mm512_loadu_si512(p.add(2).cast()) };
    stage2_nfc_vecs(v0, v1, v2, e0, tbl)
}

/// [`stage2_nfc_64`] on already-loaded `(v0, v1, v2)` = bytes at `+0`, `+1`, `+2`.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn stage2_nfc_vecs(v0: __m512i, v1: __m512i, v2: __m512i, e0: __m512i, tbl: &Stage2Vecs) -> Stage2Hit {
    let long = _mm512_cmpge_epu8_mask(v0, e0);
    let off = _mm512_permutexvar_epi8(v0, tbl.g);
    let slot = _mm512_mask_add_epi8(off, long, off, v1);
    let owner = _mm512_permutex2var_epi8(tbl.v_lo, slot, tbl.v_hi);
    let lo = _mm512_permutex2var_epi8(tbl.lo_lo, slot, tbl.lo_hi);
    let len = _mm512_permutex2var_epi8(tbl.len_lo, slot, tbl.len_hi);
    let matched = _mm512_cmpeq_epi8_mask(owner, v0);
    let next = _mm512_mask_mov_epi8(v1, long, v2);
    let raw = _mm512_mask_cmple_epu8_mask(matched, _mm512_sub_epi8(next, lo), len);
    Stage2Hit {
        raw,
        table: 0,
        two_b: 0,
        long,
        v0,
        v1,
        v2,
    }
}

/// Stage-2 NFD check for a single 64-byte chunk: 128-slot table + Hangul range.
/// Splits `long == 0` (2-byte scripts like `ar`, `ru`, `latin1` skip `v2`, `mask_add`,
/// `mask_mov`, and Hangul checks) from `long != 0`.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn stage2_nfd_64(v0: __m512i, p: *const u8, e0: __m512i, tbl: &Stage2Vecs) -> Stage2Hit {
    // SAFETY: caller guarantees `p + 66 <= bytes.as_ptr() + bytes.len()`.
    let v1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
    stage2_nfd_vecs(v0, v1, e0, tbl, || unsafe { _mm512_loadu_si512(p.add(2).cast()) })
}

/// [`stage2_nfd_64`] on already-loaded `(v0, v1)` = bytes at `+0`, `+1`; `load_v2` supplies the
/// bytes at `+2` and runs only when a 3/4-byte lead is present.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn stage2_nfd_vecs(
    v0: __m512i,
    v1: __m512i,
    e0: __m512i,
    tbl: &Stage2Vecs,
    load_v2: impl FnOnce() -> __m512i,
) -> Stage2Hit {
    let long = _mm512_cmpge_epu8_mask(v0, e0);
    let off = _mm512_permutexvar_epi8(v0, tbl.g);
    if long == 0 {
        let owner = _mm512_permutex2var_epi8(tbl.v_lo, off, tbl.v_hi);
        let lo = _mm512_permutex2var_epi8(tbl.lo_lo, off, tbl.lo_hi);
        let len = _mm512_permutex2var_epi8(tbl.len_lo, off, tbl.len_hi);
        let matched = _mm512_cmpeq_epi8_mask(owner, v0);
        let table = _mm512_mask_cmple_epu8_mask(matched, _mm512_sub_epi8(v1, lo), len);
        return Stage2Hit {
            raw: table,
            table,
            two_b: 0,
            long: 0,
            v0,
            v1,
            v2: v0,
        };
    }
    let v2 = load_v2();
    let slot = _mm512_mask_add_epi8(off, long, off, v1);
    let owner = _mm512_permutex2var_epi8(tbl.v_lo, slot, tbl.v_hi);
    let lo = _mm512_permutex2var_epi8(tbl.lo_lo, slot, tbl.lo_hi);
    let len = _mm512_permutex2var_epi8(tbl.len_lo, slot, tbl.len_hi);
    let matched = _mm512_cmpeq_epi8_mask(owner, v0);
    let next = _mm512_mask_mov_epi8(v1, long, v2);
    let table = _mm512_mask_cmple_epu8_mask(matched, _mm512_sub_epi8(next, lo), len);
    let hangul = hangul_syl_mask(v0, v1);
    Stage2Hit {
        raw: table | hangul,
        table,
        two_b: 0,
        long,
        v0,
        v1,
        v2,
    }
}

/// Exact 2-byte UTF-8 (`C0..DF`) membership test against a 64B-aligned 256-byte bit table
/// (`[u64; 32]`: `C0..CF` in `[0..128]`, `D0..DF` in `[128..256]`) using at most 2× `vpermt2b`.
/// Zero false positives across all 2,048 two-byte code points (`U+0080..=U+07FF`).
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn exact_2b_bits(two_b: u64, v0: __m512i, v1: __m512i, off: usize) -> u64 {
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let hi16 = _mm512_mask_test_epi8_mask(two_b, v0, b(0x10));
    let lo16 = two_b ^ hi16;
    // `vpermt2b` ignores bit 7 of each index byte, so `ternarylogic::<0xCA>(0x78, v0 << 3, v1 >> 3)`
    // computes `((v0 & 0x0F) << 3) | ((v1 >> 3) & 0x07)` in a single instruction.
    let idx = _mm512_ternarylogic_epi32::<0xCA>(b(0x78), _mm512_slli_epi16::<3>(v0), _mm512_srli_epi16::<3>(v1));
    let x = 0x8040_2010_0804_0201u64 as i64;
    let bit_lut = _mm512_setr_epi64(x, 0, x, 0, x, 0, x, 0);
    let bmsk = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(v1, b(7)));
    // SAFETY: `off` is 64-byte aligned and `off + 256 <= BIN_LEN` (const-asserted in `tables.rs`).
    let ptr = unsafe { DATA.0.as_ptr().add(off) };
    let mut out = 0u64;
    if lo16 != 0 {
        let t0 = unsafe { _mm512_load_si512(ptr.cast()) };
        let t1 = unsafe { _mm512_load_si512(ptr.add(64).cast()) };
        let bval = _mm512_permutex2var_epi8(t0, idx, t1);
        out |= _mm512_mask_test_epi8_mask(lo16, bval, bmsk);
    }
    if hi16 != 0 {
        let t2 = unsafe { _mm512_load_si512(ptr.add(128).cast()) };
        let t3 = unsafe { _mm512_load_si512(ptr.add(192).cast()) };
        let bval = _mm512_permutex2var_epi8(t2, idx, t3);
        out |= _mm512_mask_test_epi8_mask(hi16, bval, bmsk);
    }
    out
}

/// Stage-2 NFKC (`NFD = false`) / NFKD (`NFD = true`) check for a single 64-byte chunk:
/// evaluates all 2-byte leads (`C0..DF`) with zero false positives via `vpermt2b`, skipping `v2`
/// and the 128-slot table completely on 2-byte scripts.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn stage2_compat_64<const NFD: bool>(
    v0: __m512i,
    p: *const u8,
    c0: __m512i,
    e0: __m512i,
    tbl: &Stage2Vecs,
) -> Stage2Hit {
    // SAFETY: caller guarantees `p + 66 <= bytes.as_ptr() + bytes.len()`.
    let v1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
    stage2_compat_vecs::<NFD>(v0, v1, c0, e0, tbl, || unsafe { _mm512_loadu_si512(p.add(2).cast()) })
}

/// [`stage2_compat_64`] on caller-supplied `(v0, v1)` and a lazy `v2` (loaded only when a 3/4-byte
/// lead is present), so both the streaming loop and the masked short path share it.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn stage2_compat_vecs<const NFD: bool>(
    v0: __m512i,
    v1: __m512i,
    c0: __m512i,
    e0: __m512i,
    tbl: &Stage2Vecs,
    load_v2: impl FnOnce() -> __m512i,
) -> Stage2Hit {
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let off_e2_lo = if NFD { OFF_NFKD_E2_LO } else { OFF_NFKC_E2_LO };
    let off_e2_len = if NFD { OFF_NFKD_E2_LEN } else { OFF_NFKC_E2_LEN };
    let off_f0_lo = if NFD { OFF_NFKD_F0_LO } else { OFF_NFKC_F0_LO };
    let off_f0_len = if NFD { OFF_NFKD_F0_LEN } else { OFF_NFKC_F0_LEN };
    let off_2b_hot = if NFD {
        OFF_NFKD_2B_HOT_BITS
    } else {
        OFF_NFKC_2B_HOT_BITS
    };

    let long = _mm512_cmpge_epu8_mask(v0, e0);
    let two_b = _mm512_cmpge_epu8_mask(v0, c0) & !long;

    let mut v2 = v0;
    let mut table_hit = 0u64;
    let mut extra = 0u64;

    if long != 0 {
        v2 = load_v2();
        let m_e2 = _mm512_mask_cmpeq_epi8_mask(long, v0, b(0xE2));
        let m_ef = _mm512_mask_cmpeq_epi8_mask(long, v0, b(0xEF));
        let m_f0 = _mm512_mask_cmpeq_epi8_mask(long, v0, b(0xF0));
        let special = m_e2 | m_ef | m_f0;
        if (long ^ special) != 0 {
            let off = _mm512_permutexvar_epi8(v0, tbl.g);
            let slot = _mm512_add_epi8(off, v1);
            let owner = _mm512_permutex2var_epi8(tbl.v_lo, slot, tbl.v_hi);
            let lo = _mm512_permutex2var_epi8(tbl.lo_lo, slot, tbl.lo_hi);
            let len = _mm512_permutex2var_epi8(tbl.len_lo, slot, tbl.len_hi);
            let matched = _mm512_cmpeq_epi8_mask(owner, v0);
            table_hit = _mm512_mask_cmple_epu8_mask(matched, _mm512_sub_epi8(v2, lo), len);
            if table_hit != 0 {
                table_hit = strip_thai_cjk_compat(table_hit, v0, v1, v2);
            }
            if NFD {
                extra |= hangul_syl_mask(v0, v1);
            }
        }
        if special != 0 {
            if m_e2 != 0 {
                let e2_80 = _mm512_mask_cmpeq_epi8_mask(m_e2, v1, b(0x80));
                if e2_80 != 0 {
                    extra |= BitTest512::from_next(v2).test(e2_80, NFKC_E2_80_BITS);
                }
                let e2_other = m_e2 ^ e2_80;
                if e2_other != 0 {
                    let e2_lo = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(off_e2_lo).cast()) };
                    let e2_len = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(off_e2_len).cast()) };
                    extra |= _mm512_mask_cmple_epu8_mask(
                        e2_other,
                        _mm512_sub_epi8(v2, _mm512_permutexvar_epi8(v1, e2_lo)),
                        _mm512_permutexvar_epi8(v1, e2_len),
                    );
                }
            }
            if m_ef != 0 {
                let ge_a4 = _mm512_mask_cmpge_epu8_mask(m_ef, v1, b(0xA4));
                let vs = _mm512_mask_cmplt_epu8_mask(_mm512_mask_cmpeq_epi8_mask(ge_a4, v1, b(0xB8)), v2, b(0x90));
                extra |= ge_a4 & !vs;
            }
            if m_f0 != 0 {
                let f0_9f = _mm512_mask_cmpeq_epi8_mask(m_f0, v1, b(0x9F));
                extra |= _mm512_mask_cmple_epu8_mask(f0_9f, _mm512_sub_epi8(v2, b(0x84)), b(5))
                    | _mm512_mask_cmpeq_epi8_mask(f0_9f, v2, b(0xAF));
                let f0_other = m_f0 ^ f0_9f;
                if f0_other != 0 {
                    let f0_lo = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(off_f0_lo).cast()) };
                    let f0_len = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(off_f0_len).cast()) };
                    extra |= _mm512_mask_cmple_epu8_mask(
                        f0_other,
                        _mm512_sub_epi8(v2, _mm512_permutexvar_epi8(v1, f0_lo)),
                        _mm512_permutexvar_epi8(v1, f0_len),
                    );
                }
            }
        }
    }

    let two_b_hit = if two_b != 0 {
        exact_2b_bits(two_b, v0, v1, off_2b_hot)
    } else {
        0
    };

    Stage2Hit {
        raw: table_hit | two_b_hit | extra,
        table: table_hit,
        two_b: two_b_hit,
        long,
        v0,
        v1,
        v2,
    }
}

#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn stage2_eval<const NFD: bool, const COMPAT: bool>(
    v0: __m512i,
    p: *const u8,
    c0: __m512i,
    e0: __m512i,
    tbl: &Stage2Vecs,
) -> Stage2Hit {
    match (NFD, COMPAT) {
        (false, false) => stage2_nfc_64(v0, p, e0, tbl),
        (true, false) => stage2_nfd_64(v0, p, e0, tbl),
        (_, true) => stage2_compat_64::<NFD>(v0, p, c0, e0, tbl),
    }
}

/// SIMD fast-clear for already-NFC `E0` marks (Devanagari virama `094D` & nukta `093C`, Tamil
/// `0BCD` & `0BBE`, and isolated + 2-mark Thai clusters `0E38..0E3A` + `0E48..0E4B`).
///
/// Reuses already-loaded `(v0, v1, v2)` and returns as soon as all `E0` hits are cleared so each
/// script only runs its own check.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn filter_safe_e0_hits(ptr: *const u8, base: usize, h: &Stage2Hit, hit: u64, prev_raw: u64, next_raw: u64) -> u64 {
    if base < 3 {
        return hit;
    }
    // SAFETY: `base >= 3` and `base + 64 <= bytes.len()`.
    filter_safe_e0_hits_with(h, hit, prev_raw, next_raw, || unsafe {
        let p = ptr.add(base);
        (
            _mm512_loadu_si512(p.sub(3).cast()),
            _mm512_loadu_si512(p.sub(2).cast()),
            _mm512_loadu_si512(p.sub(1).cast()),
        )
    })
}

/// [`filter_safe_e0_hits`] with the lookbehind (bytes at `-3`, `-2`, `-1`) supplied by `load_prev`,
/// which runs only when an `E0` hit exists. A lookbehind lane of `0` reads as ASCII, which is what
/// the start of a string needs: a lone mark there has nothing to compose or reorder with.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn filter_safe_e0_hits_with(
    h: &Stage2Hit,
    hit: u64,
    prev_raw: u64,
    next_raw: u64,
    load_prev: impl FnOnce() -> (__m512i, __m512i, __m512i),
) -> u64 {
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let e0_hit = _mm512_mask_cmpeq_epi8_mask(hit, h.v0, b(0xE0));
    if e0_hit == 0 {
        return hit;
    }

    let (pm3, pm2, pm1) = load_prev();

    let prev_adj = (hit << 2) | (hit << 3) | (hit << 4) | (prev_raw >> 62) | (prev_raw >> 61) | (prev_raw >> 60);
    let next_adj = (hit >> 3) | (next_raw << 61);
    let start_ok = e0_hit & !prev_adj;
    let iso = start_ok & !next_adj;

    let prev_ascii = _mm512_mask_cmplt_epu8_mask(start_ok, pm1, b(0x80));
    let prev_e0 = _mm512_mask_cmpeq_epi8_mask(start_ok, pm3, b(0xE0));
    let mut rem_e0 = e0_hit;

    // 1. Tamil `0BCD` (`E0 AF 8D`) & `0BBE` (`E0 AE BE`) after inert `E0 AE 95..=BD` or ASCII.
    let ta_mark = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(iso, h.v1, b(0xAF)), h.v2, b(0x8D))
        | _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(iso, h.v1, b(0xAE)), h.v2, b(0xBE));
    if ta_mark != 0 {
        let prev_ta_ae = _mm512_mask_cmpeq_epi8_mask(prev_e0 & ta_mark, pm2, b(0xAE));
        let prev_ta_inert =
            prev_ascii | _mm512_mask_cmple_epu8_mask(prev_ta_ae, _mm512_sub_epi8(pm1, b(0x95)), b(0xBD - 0x95));
        rem_e0 &= !(ta_mark & prev_ta_inert);
        if rem_e0 == 0 {
            return hit & !e0_hit;
        }
    }

    // 2. Devanagari virama `094D` (`E0 A5 8D`) & nukta `093C` (`E0 A4 BC`) after safe `E0 A4` or ASCII.
    let hi_virama =
        _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(iso & rem_e0, h.v1, b(0xA5)), h.v2, b(0x8D));
    let hi_nukta = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(iso & rem_e0, h.v1, b(0xA4)), h.v2, b(0xBC));
    let hi_any = hi_virama | hi_nukta;
    if hi_any != 0 {
        let pa4 = _mm512_mask_cmpeq_epi8_mask(prev_e0 & hi_any, pm2, b(0xA4));
        let bad_decomp = _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xA9))
            | _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xB1))
            | _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xB4))
            | _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xBC));
        let ok_v = hi_virama & (prev_ascii | (pa4 & !bad_decomp));
        let ok_n = if hi_nukta != 0 {
            let bad_comp = bad_decomp
                | _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xA8))
                | _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xB0))
                | _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xB3));
            hi_nukta & (prev_ascii | (pa4 & !bad_comp))
        } else {
            0
        };
        rem_e0 &= !(ok_v | ok_n);
        if rem_e0 == 0 {
            return hit & !e0_hit;
        }
    }

    // 3. Thai marks `0E38..0E3A` (`E0 B8 B8..BA`, ccc <= 103) and `0E48..0E4B` (`E0 B9 88..8B`, ccc = 107).
    let th_lo = _mm512_mask_cmple_epu8_mask(
        _mm512_mask_cmpeq_epi8_mask(rem_e0, h.v1, b(0xB8)),
        _mm512_sub_epi8(h.v2, b(0xB8)),
        b(2),
    );
    let th_hi = _mm512_mask_cmple_epu8_mask(
        _mm512_mask_cmpeq_epi8_mask(rem_e0, h.v1, b(0xB9)),
        _mm512_sub_epi8(h.v2, b(0x88)),
        b(3),
    );
    if (th_lo | th_hi) != 0 {
        let prev_th = prev_ascii | _mm512_mask_cmpeq_epi8_mask(prev_e0, _mm512_and_si512(pm2, b(0xFE)), b(0xB8));
        let mut ok_th = (th_lo | th_hi) & iso & prev_th;
        let pair = th_lo & start_ok & prev_th & (th_hi >> 3) & !(hit >> 6) & 0x03FF_FFFF_FFFF_FFFFu64;
        ok_th |= pair | (pair << 3);
        rem_e0 &= !ok_th;
    }

    (hit & !e0_hit) | rem_e0
}

/// Exact SIMD NFD (`COMPAT = false`) / NFKD (`COMPAT = true`) hit refiner & isolated-mark filter:
/// 1. Refines active table slots (and 2-byte leads for NFKD) against exact 64-bit `hot`/`decomp`
///    bitmasks, eliminating 100% of interval false positives.
/// 2. Identifies pure `!has_decomp` marks (`ccc > 0`) and clears isolated marks (with ASCII
///    lookbehind) as well as 2-mark Thai clusters `(0E38..0E3A)+(0E48..0E4B)`.
///
/// Returns `(remaining_hit_for_scalar, exact_real_hit_for_prev_real)`.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn filter_safe_nfd_like_hits<const COMPAT: bool>(
    ptr: *const u8,
    base: usize,
    g_vec: __m512i,
    h: &Stage2Hit,
    prev_real: u64,
    next_raw: u64,
) -> (u64, u64) {
    filter_safe_nfd_like_hits_with::<COMPAT>(ptr, base, g_vec, h, prev_real, next_raw, || {
        // SAFETY: `base >= 1` and `base + 63 <= bytes.len()`.
        (base >= 1).then(|| unsafe { _mm512_loadu_si512(ptr.add(base - 1).cast()) })
    })
}

/// Inline 3-byte table refiner for NFKD (`h.table` -> `(false_positives, pure_marks)`).
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn refine_nfkd_table(p: *const u8, g_vec: __m512i, v0: __m512i, v1: __m512i, v2: __m512i, rem: u64) -> (u64, u64) {
    let slot7 = _mm512_and_si512(
        _mm512_add_epi8(_mm512_permutexvar_epi8(v0, g_vec), v1),
        _mm512_set1_epi8(0x7F),
    );
    BitTest512::from_next(v2).refine_keys(rem, slot7, OFF_NFKD_HOT_BITS, Some(OFF_NFKD_DECOMP_BITS), |tz| unsafe {
        let b0 = *p.add(tz);
        let g = *DATA.0.get_unchecked(OFF_NFKD_G + (b0 & 63) as usize);
        let s = g.wrapping_add(*p.add(tz + 1)) & 127;
        (s, s as usize)
    })
}

/// Inline 3-byte table refiner for NFKC (`rem_t` -> `false_positives`).
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn refine_nfkc_table(p: *const u8, g_vec: __m512i, v0: __m512i, v1: __m512i, v2: __m512i, rem_t: u64) -> u64 {
    let slot7 = _mm512_and_si512(
        _mm512_add_epi8(_mm512_permutexvar_epi8(v0, g_vec), v1),
        _mm512_set1_epi8(0x7F),
    );
    BitTest512::from_next(v2)
        .refine_keys(rem_t, slot7, OFF_NFKC_HOT_BITS, None, |tz| unsafe {
            let b0 = *p.add(tz);
            let g = *DATA.0.get_unchecked(OFF_NFKC_G + (b0 & 63) as usize);
            let s = g.wrapping_add(*p.add(tz + 1)) & 127;
            (s, s as usize)
        })
        .0
}

/// [`filter_safe_nfd_like_hits`] with the 1-byte lookbehind supplied by `load_pm1`, which runs only
/// when a pure mark survives refinement; `None` keeps every mark adjacent to a preceding hit. The
/// hit bytes themselves are still read through `ptr.add(base + i)`.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn filter_safe_nfd_like_hits_with<const COMPAT: bool>(
    ptr: *const u8,
    base: usize,
    g_vec: __m512i,
    h: &Stage2Hit,
    prev_real: u64,
    next_raw: u64,
    load_pm1: impl FnOnce() -> Option<__m512i>,
) -> (u64, u64) {
    if (h.table | h.two_b) == 0 {
        return (h.raw, h.raw);
    }
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let mut real_hit = h.raw;
    let mut pure_mark = 0u64;

    if !COMPAT {
        let off = _mm512_permutexvar_epi8(h.v0, g_vec);
        let (slot7, next) = if h.long == 0 {
            (_mm512_and_si512(off, b(0x7F)), h.v1)
        } else {
            (
                _mm512_and_si512(_mm512_mask_add_epi8(off, h.long, off, h.v1), b(0x7F)),
                _mm512_mask_mov_epi8(h.v1, h.long, h.v2),
            )
        };
        let (fp, pm) = BitTest512::from_next(next).refine_keys(
            h.table,
            slot7,
            OFF_NFD_HOT_BITS,
            Some(OFF_NFD_DECOMP_BITS),
            |tz| unsafe {
                let b0 = *ptr.add(base + tz);
                let g = *DATA.0.get_unchecked(OFF_NFD_G + (b0 & 63) as usize);
                let s = if b0 >= 0xE0 {
                    g.wrapping_add(*ptr.add(base + tz + 1)) & 127
                } else {
                    g & 127
                };
                (s, s as usize)
            },
        );
        real_hit &= !fp;
        pure_mark |= pm;
    } else {
        if h.table != 0 {
            let (fp, pm) = refine_nfkd_table(unsafe { ptr.add(base) }, g_vec, h.v0, h.v1, h.v2, h.table);
            real_hit &= !fp;
            pure_mark |= pm;
        }
        if h.two_b != 0 {
            // `h.two_b` is already exact (0 false positives from `exact_2b_bits`); pure marks are
            // exactly the lanes in `h.two_b` whose `OFF_NFKD_2B_DECOMP_BITS` bit is 0.
            pure_mark |= h.two_b & !exact_2b_bits(h.two_b, h.v0, h.v1, OFF_NFKD_2B_DECOMP_BITS);
        }
    }

    if real_hit == 0 {
        return (0, 0);
    }
    if pure_mark == 0 {
        return (real_hit, real_hit);
    }

    let mut prev_adj =
        (real_hit << 2) | (real_hit << 3) | (real_hit << 4) | (prev_real >> 62) | (prev_real >> 61) | (prev_real >> 60);
    if let Some(pm1) = load_pm1() {
        // If `bytes[base + i - 1] < 0x80`, the preceding char is 1-byte ASCII (NFD-calm!),
        // so `i` cannot be adjacent to a preceding hit (critical for `a + 030C + i + 0301`).
        let prev_ascii = _mm512_mask_cmplt_epu8_mask(pure_mark, pm1, b(0x80));
        prev_adj &= !prev_ascii;
    }
    let next_adj_3 = (real_hit >> 3) | (next_raw << 61);
    let next_adj_2 = (real_hit >> 2) | (next_raw << 62);
    let next_adj = (next_adj_3 & h.long) | (next_adj_2 & !h.long);
    let start_ok = pure_mark & !prev_adj;
    let mut safe = start_ok & !next_adj;

    // 2-mark Thai clusters `(0E38..0E3A)` at `i` + `(0E48..0E4B)` at `i + 3` + calm at `i + 6`.
    let rem_pure = pure_mark & !safe;
    if rem_pure != 0 && (rem_pure & h.long) != 0 {
        let e0_rem = _mm512_mask_cmpeq_epi8_mask(rem_pure, h.v0, b(0xE0));
        if e0_rem != 0 {
            let th_lo = _mm512_mask_cmple_epu8_mask(
                _mm512_mask_cmpeq_epi8_mask(e0_rem, h.v1, b(0xB8)),
                _mm512_sub_epi8(h.v2, b(0xB8)),
                b(2),
            );
            let th_hi = _mm512_mask_cmple_epu8_mask(
                _mm512_mask_cmpeq_epi8_mask(e0_rem, h.v1, b(0xB9)),
                _mm512_sub_epi8(h.v2, b(0x88)),
                b(3),
            );
            let pair = th_lo & start_ok & (th_hi >> 3) & !(real_hit >> 6) & 0x03FF_FFFF_FFFF_FFFFu64;
            safe |= pair | (pair << 3);
        }
    }

    (real_hit & !safe, real_hit)
}

/// Exact SIMD NFKC hit refiner + safe-`E0` mark filter:
/// 1. Runs `filter_safe_e0_hits` first when `(raw & long) != 0` so `hi`/`ta` clear immediately.
/// 2. Eliminates 100% of interval false positives against `nfkc_hot_bits` / `nfkc_2b_hot_bits`,
///    and re-runs `filter_safe_e0_hits` if an `E0` false positive was removed.
///
/// Returns `(remaining_hit_for_scalar, exact_real_hit_for_prev_real)`.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn filter_safe_nfkc_hits(
    ptr: *const u8,
    base: usize,
    g_vec: __m512i,
    h: &Stage2Hit,
    prev_real: u64,
    next_raw: u64,
) -> (u64, u64) {
    let p = unsafe { ptr.add(base) };
    filter_safe_nfkc_hits_with(p, g_vec, h, prev_real, next_raw, base >= 3, || unsafe {
        (
            _mm512_loadu_si512(p.sub(3).cast()),
            _mm512_loadu_si512(p.sub(2).cast()),
            _mm512_loadu_si512(p.sub(1).cast()),
        )
    })
}

/// [`filter_safe_nfkc_hits`] with the 1..=3-byte lookbehind supplied by `load_prev`, shared by
/// both the 64-byte streaming loop and [`short_is_nfkc`].
///
/// 2-byte leads (`h.two_b`) are already exact from `exact_2b_bits`, so only 3-byte table hits
/// (`rem_t`) ever need refinement (`refine_nfkc_table`).
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn filter_safe_nfkc_hits_with(
    p: *const u8,
    g_vec: __m512i,
    h: &Stage2Hit,
    prev_real: u64,
    next_raw: u64,
    can_filter_e0: bool,
    load_prev: impl Fn() -> (__m512i, __m512i, __m512i),
) -> (u64, u64) {
    let mut rem = if can_filter_e0 && (h.raw & h.long) != 0 {
        let f = filter_safe_e0_hits_with(h, h.raw, prev_real, next_raw, &load_prev);
        if f == 0 {
            return (0, h.raw);
        }
        f
    } else {
        h.raw
    };

    let mut real_hit = h.raw;
    let rem_t = h.table & rem;
    if rem_t != 0 {
        let fp = refine_nfkc_table(p, g_vec, h.v0, h.v1, h.v2, rem_t);
        if fp != 0 {
            real_hit &= !fp;
            rem &= !fp;
            if rem == 0 {
                return (0, real_hit);
            }
            if can_filter_e0 && (fp & h.long) != 0 && (rem & h.long) != 0 {
                rem = filter_safe_e0_hits_with(h, real_hit, prev_real, next_raw, &load_prev);
            }
        }
    }
    (rem, real_hit)
}

#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn stage2_refine<const NFD: bool, const COMPAT: bool>(
    ptr: *const u8,
    base: usize,
    g_vec: __m512i,
    h: &Stage2Hit,
    prev_real: u64,
    next_raw: u64,
) -> (u64, u64) {
    match (NFD, COMPAT) {
        (false, false) => (filter_safe_e0_hits(ptr, base, h, h.raw, prev_real, next_raw), h.raw),
        (true, _) => filter_safe_nfd_like_hits::<COMPAT>(ptr, base, g_vec, h, prev_real, next_raw),
        (false, true) => filter_safe_nfkc_hits(ptr, base, g_vec, h, prev_real, next_raw),
    }
}

/// Scans forward from `*base` through calm 64-byte chunks for NFC/NFD/NFKC/NFKD, keeping all 8
/// table vectors in ZMM registers:
/// - 128 B/iter pure ASCII loop (`ascii`, `en`)
/// - 128 B/iter Stage-1 calm-lead loop (`latin1`, `ru`, `zh`, Hangul `EB..ED`)
/// - 128 B/iter sticky Korean loop (`E1 84..87` Jamo for NFD/NFKD, `EA B0..BF` syllables for NFKC)
/// - 128 B/iter branchless Stage-2 loop with in-place safe-hit filtering.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn find_next_hit<const NFD: bool, const COMPAT: bool>(bytes: &[u8], base: &mut usize, limit: usize) -> u64 {
    let tbl = Stage2Vecs::load::<NFD, COMPAT>();
    let c0 = _mm512_set1_epi8(0xC0u8 as i8);
    let e0 = _mm512_set1_epi8(0xE0u8 as i8);
    let ptr = bytes.as_ptr();
    let mut b = *base;
    let mut prev_real = !0u64;

    while b <= limit {
        if b + 64 <= limit {
            // 1. Sticky 128 B/iter pure ASCII loop.
            let mut v0 = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
            let mut v1 = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
            if _mm512_movepi8_mask(_mm512_or_si512(v0, v1)) == 0 {
                prev_real = 0;
                b += 128;
                while b + 64 <= limit {
                    v0 = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                    v1 = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                    if _mm512_movepi8_mask(_mm512_or_si512(v0, v1)) != 0 {
                        break;
                    }
                    b += 128;
                }
                if b + 64 > limit {
                    continue;
                }
            }

            // 2. Reuse already-loaded `(v0, v1)` for Stage-1 calm-lead loop.
            let l0 = _mm512_cmpge_epu8_mask(v0, c0);
            let l1 = _mm512_cmpge_epu8_mask(v1, c0);
            let m0 = _mm512_mask_bitshuffle_epi64_mask(l0, tbl.hot, v0);
            let m1 = _mm512_mask_bitshuffle_epi64_mask(l1, tbl.hot, v1);
            if (m0 | m1) == 0 {
                prev_real = 0;
                b += 128;
                while b + 64 <= limit {
                    let a = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                    let c = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                    let la = _mm512_cmpge_epu8_mask(a, c0);
                    let lc = _mm512_cmpge_epu8_mask(c, c0);
                    let ha = _mm512_mask_bitshuffle_epi64_mask(la, tbl.hot, a);
                    let hc = _mm512_mask_bitshuffle_epi64_mask(lc, tbl.hot, c);
                    if (ha | hc) != 0 {
                        if ha == 0 {
                            b += 64;
                        }
                        break;
                    }
                    b += 128;
                    if (la | lc) == 0 {
                        break;
                    }
                }
                continue;
            }

            // 2b. Sticky 128 B/iter Korean (`E1 84..87` for NFD/NFKD; `EA B0..BF` for NFKC) and
            //     Japanese (`E3 80..83` + Kanji `E4..E9` + `E3 82 99/9A` for NFD/NFKD) fast loops.
            if NFD {
                let e1 = _mm512_set1_epi8(0xE1u8 as i8);
                if _mm512_mask_cmpneq_epi8_mask(m0, v0, e1) == 0 && _mm512_mask_cmpneq_epi8_mask(m1, v1, e1) == 0 {
                    let fc = _mm512_set1_epi8(0xFCu8 as i8);
                    let b84 = _mm512_set1_epi8(0x84u8 as i8);
                    let v0_1 = unsafe { _mm512_loadu_si512(ptr.add(b + 1).cast()) };
                    let v1_1 = unsafe { _mm512_loadu_si512(ptr.add(b + 65).cast()) };
                    if (_mm512_mask_cmpneq_epi8_mask(m0, _mm512_and_si512(v0_1, fc), b84)
                        | _mm512_mask_cmpneq_epi8_mask(m1, _mm512_and_si512(v1_1, fc), b84))
                        == 0
                    {
                        prev_real = 0;
                        b += 128;
                        while b + 64 <= limit {
                            let a = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                            let c = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                            let la = _mm512_cmpge_epu8_mask(a, c0);
                            let lc = _mm512_cmpge_epu8_mask(c, c0);
                            let ha = _mm512_mask_bitshuffle_epi64_mask(la, tbl.hot, a);
                            let hc = _mm512_mask_bitshuffle_epi64_mask(lc, tbl.hot, c);
                            if (_mm512_mask_cmpneq_epi8_mask(ha, a, e1) | _mm512_mask_cmpneq_epi8_mask(hc, c, e1)) != 0
                            {
                                break;
                            }
                            let a1 = unsafe { _mm512_loadu_si512(ptr.add(b + 1).cast()) };
                            let c1 = unsafe { _mm512_loadu_si512(ptr.add(b + 65).cast()) };
                            if (_mm512_mask_cmpneq_epi8_mask(ha, _mm512_and_si512(a1, fc), b84)
                                | _mm512_mask_cmpneq_epi8_mask(hc, _mm512_and_si512(c1, fc), b84))
                                != 0
                            {
                                break;
                            }
                            b += 128;
                            if (la | lc) == 0 {
                                break;
                            }
                        }
                        continue;
                    }
                }
                let e3 = _mm512_set1_epi8(0xE3u8 as i8);
                let ef = _mm512_set1_epi8(0xEFu8 as i8);
                let only_ja_leads = |v: __m512i, hm: u64| -> (u64, u64, u64) {
                    let me3 = _mm512_mask_cmpeq_epi8_mask(hm, v, e3);
                    let mef = if !COMPAT {
                        _mm512_mask_cmpeq_epi8_mask(hm, v, ef)
                    } else {
                        0
                    };
                    (me3, mef, hm ^ me3 ^ mef)
                };
                let (e3_0, ef_0, oth_0) = only_ja_leads(v0, m0);
                let (e3_1, ef_1, oth_1) = only_ja_leads(v1, m1);
                if (oth_0 | oth_1) == 0 {
                    let e3_tbl = unsafe { _mm512_load_si512(E3_NFD_NONCALM_ZMM.0.as_ptr().cast()) };
                    let x = 0x8040_2010_0804_0201u64 as i64;
                    let bit_lut = _mm512_setr_epi64(x, 0, x, 0, x, 0, x, 0);
                    let bv = |v: u8| _mm512_set1_epi8(v as i8);
                    let b80 = bv(0x80);
                    let b82 = bv(0x82);
                    let b99 = bv(0x99);
                    let bb9 = bv(0xB9);
                    let b03 = bv(3);
                    let b07 = bv(7);
                    let b18 = bv(0x18);
                    let compat_off = bv(if COMPAT { 32 } else { 0 });
                    let check_ja = |me3: u64, mef: u64, p: *const u8| -> Option<u64> {
                        if (me3 | mef) == 0 {
                            return Some(0);
                        }
                        let a1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
                        if !COMPAT && mef != 0 && _mm512_mask_cmplt_epu8_mask(mef, a1, bb9) != 0 {
                            return None;
                        }
                        if me3 == 0 {
                            return Some(0);
                        }
                        let sub = _mm512_sub_epi8(a1, b80);
                        if _mm512_mask_cmpgt_epu8_mask(me3, sub, b03) != 0 {
                            return None;
                        }
                        let a2 = unsafe { _mm512_loadu_si512(p.add(2).cast()) };
                        let hi = _mm512_and_si512(_mm512_slli_epi16(sub, 3), b18);
                        let lo = _mm512_and_si512(_mm512_srli_epi16(a2, 3), b07);
                        let idx = _mm512_or_si512(_mm512_or_si512(hi, lo), compat_off);
                        let bval = _mm512_permutexvar_epi8(idx, e3_tbl);
                        let bmsk = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(a2, b07));
                        if _mm512_mask_test_epi8_mask(me3, bval, bmsk) != 0 {
                            return None;
                        }
                        let m82 = _mm512_mask_cmpeq_epi8_mask(me3, a1, b82);
                        Some(_mm512_mask_cmple_epu8_mask(m82, _mm512_sub_epi8(a2, b99), bv(1)))
                    };
                    if let Some(mk0) = check_ja(e3_0, ef_0, unsafe { ptr.add(b) })
                        && (b == 0 || (mk0 & (prev_real >> 61)) == 0)
                        && let Some(mk1) = check_ja(e3_1, ef_1, unsafe { ptr.add(b + 64) })
                    {
                        prev_real = 0;
                        b += if (mk1 >> 61) == 0 { 128 } else { 64 };
                        while b + 64 <= limit {
                            let p0 = unsafe { ptr.add(b) };
                            let p1 = unsafe { ptr.add(b + 64) };
                            let a = unsafe { _mm512_loadu_si512(p0.cast()) };
                            let c = unsafe { _mm512_loadu_si512(p1.cast()) };
                            let la = _mm512_cmpge_epu8_mask(a, c0);
                            let lc = _mm512_cmpge_epu8_mask(c, c0);
                            let ha = _mm512_mask_bitshuffle_epi64_mask(la, tbl.hot, a);
                            let hc = _mm512_mask_bitshuffle_epi64_mask(lc, tbl.hot, c);
                            let (ea, efa, oa) = only_ja_leads(a, ha);
                            if oa != 0 {
                                break;
                            }
                            let Some(ma) = check_ja(ea, efa, p0) else {
                                break;
                            };
                            let (ec, efc, oc) = only_ja_leads(c, hc);
                            if oc != 0 {
                                if (ma >> 61) == 0 {
                                    b += 64;
                                }
                                break;
                            }
                            let Some(mc) = check_ja(ec, efc, p1) else {
                                if (ma >> 61) == 0 {
                                    b += 64;
                                }
                                break;
                            };
                            b += if (mc >> 61) == 0 { 128 } else { 64 };
                            if (la | lc) == 0 {
                                break;
                            }
                        }
                        continue;
                    }
                }
                // Sticky branchless 128 B/iter Latin (`CC` + calm `C3`) / Cyrillic (`D0`/`D1` + `CC`)
                // NFD/NFKD loop carrying `prev_cc` across boundaries so clean text always steps 128 B/iter.
                let cc = _mm512_set1_epi8(0xCCu8 as i8);
                let c3 = _mm512_set1_epi8(0xC3u8 as i8);
                let d0 = _mm512_set1_epi8(0xD0u8 as i8);
                let d1 = _mm512_set1_epi8(0xD1u8 as i8);
                let c2 = _mm512_set1_epi8(0xC2u8 as i8);
                let split_lat_ru = |v: __m512i, hm: u64| -> (u64, u64, u64, u64, u64, u64) {
                    let mcc = _mm512_mask_cmpeq_epi8_mask(hm, v, cc);
                    let mc3 = _mm512_mask_cmpeq_epi8_mask(hm, v, c3);
                    let md0 = _mm512_mask_cmpeq_epi8_mask(hm, v, d0);
                    let md1 = _mm512_mask_cmpeq_epi8_mask(hm, v, d1);
                    let mc2 = if COMPAT {
                        _mm512_mask_cmpeq_epi8_mask(hm, v, c2)
                    } else {
                        0
                    };
                    (mcc, mc3, md0, md1, mc2, hm ^ mcc ^ mc3 ^ md0 ^ md1 ^ mc2)
                };
                let (cc0, c3_0, d0_0, d1_0, c2_0, oth0) = split_lat_ru(v0, m0);
                let (cc1, c3_1, d0_1, d1_1, c2_1, oth1) = split_lat_ru(v1, m1);
                if (oth0 | oth1 | (cc0 & (cc0 << 2)) | (cc1 & (cc1 << 2)) | ((cc0 >> 62) & cc1)) == 0
                    && (b == 0 || (cc0 & ((prev_real >> 62) | (prev_real >> 61) | (prev_real >> 60))) == 0)
                {
                    let mark_c3 = unsafe { _mm512_load_si512(LATIN_NFD_MARK[0].0.as_ptr().cast()) };
                    let bv = |v: u8| _mm512_set1_epi8(v as i8);
                    let b90 = bv(0x90);
                    let b99 = bv(0x99);
                    let bdf = bv(0xDF);
                    let ba0 = bv(0xA0);
                    let bab = bv(0xAB);
                    let bbb = bv(0xBB);
                    let bff = bv(0xFF);
                    let check_tails = |mc3: u64, md0: u64, md1: u64, mc2: u64, p: *const u8| -> u64 {
                        let a1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
                        let mut bad = _mm512_mask_test_epi8_mask(mc3, _mm512_permutexvar_epi8(a1, mark_c3), bff);
                        bad |= _mm512_mask_cmplt_epu8_mask(md0, a1, b90)
                            | _mm512_mask_cmpeq_epi8_mask(md0, _mm512_and_si512(a1, bdf), b99);
                        bad |= _mm512_mask_cmpge_epu8_mask(md1, a1, b90);
                        if COMPAT {
                            let ge = _mm512_mask_cmpge_epu8_mask(mc2, a1, ba0);
                            bad |= ge
                                & !(_mm512_mask_cmpeq_epi8_mask(ge, a1, bab)
                                    | _mm512_mask_cmpeq_epi8_mask(ge, a1, bbb));
                        }
                        bad
                    };
                    if (check_tails(c3_0, d0_0, d1_0, c2_0, unsafe { ptr.add(b) })
                        | check_tails(c3_1, d0_1, d1_1, c2_1, unsafe { ptr.add(b + 64) }))
                        == 0
                    {
                        prev_real = 0;
                        let mut prev_cc = cc1 >> 62;
                        b += 128;
                        while b + 64 <= limit {
                            let p0 = unsafe { ptr.add(b) };
                            let p1 = unsafe { ptr.add(b + 64) };
                            let a = unsafe { _mm512_loadu_si512(p0.cast()) };
                            let c = unsafe { _mm512_loadu_si512(p1.cast()) };
                            let la = _mm512_cmpge_epu8_mask(a, c0);
                            let lc = _mm512_cmpge_epu8_mask(c, c0);
                            let ha = _mm512_mask_bitshuffle_epi64_mask(la, tbl.hot, a);
                            let hc = _mm512_mask_bitshuffle_epi64_mask(lc, tbl.hot, c);
                            let (cca, c3a, d0a, d1a, c2a, oa) = split_lat_ru(a, ha);
                            let (ccc, c3c, d0c, d1c, c2c, oc) = split_lat_ru(c, hc);
                            let ba = oa | (cca & (cca << 2)) | check_tails(c3a, d0a, d1a, c2a, p0);
                            let bc = oc | (ccc & (ccc << 2)) | check_tails(c3c, d0c, d1c, c2c, p1);
                            if (ba | bc | (prev_cc & cca) | ((cca >> 62) & ccc)) != 0 {
                                if (ba | (prev_cc & cca)) != 0 {
                                    if prev_cc != 0 {
                                        b -= 64;
                                    }
                                } else if (cca >> 62) == 0 {
                                    b += 64;
                                }
                                prev_cc = 0;
                                break;
                            }
                            prev_cc = ccc >> 62;
                            b += 128;
                            if (la | lc) == 0 {
                                break;
                            }
                        }
                        if prev_cc != 0 {
                            b -= 64;
                        }
                        continue;
                    }
                }
            } else if COMPAT {
                // Sticky 128 B/iter universal 2-byte half-plane loop (`C0..CF` = U+0080..03FF or
                // `D0..DF` = U+0400..07FF): hoists one 128B exact `vpermt2b` bit table in 2 ZMMs
                // so Latin/Ext-A, Greek, Cyrillic, Hebrew, Arabic all scan at 128 B/iter with 0 FP!
                let f0 = _mm512_set1_epi8(0xF0u8 as i8);
                let first_lead = if m0 != 0 {
                    unsafe { *ptr.add(b + m0.trailing_zeros() as usize) }
                } else {
                    unsafe { *ptr.add(b + 64 + m1.trailing_zeros() as usize) }
                };
                if first_lead < 0xE0 {
                    let half_hi = _mm512_set1_epi8((first_lead & 0xF0) as i8);
                    if (_mm512_mask_cmpneq_epi8_mask(l0, _mm512_and_si512(v0, f0), half_hi)
                        | _mm512_mask_cmpneq_epi8_mask(l1, _mm512_and_si512(v1, f0), half_hi))
                        == 0
                    {
                        let base_off = OFF_NFKC_2B_HOT_BITS + if (first_lead & 0x10) != 0 { 128 } else { 0 };
                        let tp = unsafe { DATA.0.as_ptr().add(base_off) };
                        let t0 = unsafe { _mm512_load_si512(tp.cast()) };
                        let t1 = unsafe { _mm512_load_si512(tp.add(64).cast()) };
                        let c78 = _mm512_set1_epi8(0x78);
                        let c07 = _mm512_set1_epi8(7);
                        let x = 0x8040_2010_0804_0201u64 as i64;
                        let bit_lut = _mm512_setr_epi64(x, 0, x, 0, x, 0, x, 0);
                        let check_2b = |v: __m512i, v_1: __m512i, leads: u64| -> u64 {
                            let idx = _mm512_ternarylogic_epi32::<0xCA>(
                                c78,
                                _mm512_slli_epi16::<3>(v),
                                _mm512_srli_epi16::<3>(v_1),
                            );
                            let bval = _mm512_permutex2var_epi8(t0, idx, t1);
                            let bmsk = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(v_1, c07));
                            _mm512_mask_test_epi8_mask(leads, bval, bmsk)
                        };
                        let v0_1 = unsafe { _mm512_loadu_si512(ptr.add(b + 1).cast()) };
                        let v1_1 = unsafe { _mm512_loadu_si512(ptr.add(b + 65).cast()) };
                        // Sticky 128 B/iter 2-byte half-plane loop (`C0..CF` or `D0..DF`), bridging
                        // lone calm `E2 80` punctuation without breaking out to the general Stage-2 loop.
                        if (check_2b(v0, v0_1, l0) | check_2b(v1, v1_1, l1)) == 0 {
                            prev_real = 0;
                            b += 128;
                            while b + 64 <= limit {
                                let p0 = unsafe { ptr.add(b) };
                                let p1 = unsafe { ptr.add(b + 64) };
                                let a = unsafe { _mm512_loadu_si512(p0.cast()) };
                                let c = unsafe { _mm512_loadu_si512(p1.cast()) };
                                let la = _mm512_cmpge_epu8_mask(a, c0);
                                let lc = _mm512_cmpge_epu8_mask(c, c0);
                                let ba = _mm512_mask_cmpneq_epi8_mask(la, _mm512_and_si512(a, f0), half_hi);
                                let bc = _mm512_mask_cmpneq_epi8_mask(lc, _mm512_and_si512(c, f0), half_hi);
                                let a1 = unsafe { _mm512_loadu_si512(p0.add(1).cast()) };
                                let c1 = unsafe { _mm512_loadu_si512(p1.add(1).cast()) };
                                if (ba | bc) != 0 {
                                    let e2 = _mm512_set1_epi8(0xE2u8 as i8);
                                    let b80 = _mm512_set1_epi8(0x80u8 as i8);
                                    if (_mm512_mask_cmpneq_epi8_mask(ba, a, e2)
                                        | _mm512_mask_cmpneq_epi8_mask(bc, c, e2)
                                        | _mm512_mask_cmpneq_epi8_mask(ba, a1, b80)
                                        | _mm512_mask_cmpneq_epi8_mask(bc, c1, b80))
                                        != 0
                                    {
                                        break;
                                    }
                                    let a2 = unsafe { _mm512_loadu_si512(p0.add(2).cast()) };
                                    let c2 = unsafe { _mm512_loadu_si512(p1.add(2).cast()) };
                                    if (BitTest512::from_next(a2).test(ba, NFKC_E2_80_BITS)
                                        | BitTest512::from_next(c2).test(bc, NFKC_E2_80_BITS)
                                        | check_2b(a, a1, la ^ ba)
                                        | check_2b(c, c1, lc ^ bc))
                                        != 0
                                    {
                                        break;
                                    }
                                    b += 128;
                                    continue;
                                }
                                if (check_2b(a, a1, la) | check_2b(c, c1, lc)) != 0 {
                                    break;
                                }
                                b += 128;
                                if (la | lc) == 0 {
                                    break;
                                }
                            }
                            continue;
                        }
                    }
                }
                let ea = _mm512_set1_epi8(0xEAu8 as i8);
                if _mm512_mask_cmpneq_epi8_mask(m0, v0, ea) == 0 && _mm512_mask_cmpneq_epi8_mask(m1, v1, ea) == 0 {
                    let bb0 = _mm512_set1_epi8(0xB0u8 as i8);
                    let v0_1 = unsafe { _mm512_loadu_si512(ptr.add(b + 1).cast()) };
                    let v1_1 = unsafe { _mm512_loadu_si512(ptr.add(b + 65).cast()) };
                    if (_mm512_mask_cmplt_epu8_mask(m0, v0_1, bb0) | _mm512_mask_cmplt_epu8_mask(m1, v1_1, bb0)) == 0 {
                        prev_real = 0;
                        b += 128;
                        while b + 64 <= limit {
                            let a = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                            let c = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                            let la = _mm512_cmpge_epu8_mask(a, c0);
                            let lc = _mm512_cmpge_epu8_mask(c, c0);
                            let ha = _mm512_mask_bitshuffle_epi64_mask(la, tbl.hot, a);
                            let hc = _mm512_mask_bitshuffle_epi64_mask(lc, tbl.hot, c);
                            if (_mm512_mask_cmpneq_epi8_mask(ha, a, ea) | _mm512_mask_cmpneq_epi8_mask(hc, c, ea)) != 0
                            {
                                break;
                            }
                            let a1 = unsafe { _mm512_loadu_si512(ptr.add(b + 1).cast()) };
                            let c1 = unsafe { _mm512_loadu_si512(ptr.add(b + 65).cast()) };
                            if (_mm512_mask_cmplt_epu8_mask(ha, a1, bb0) | _mm512_mask_cmplt_epu8_mask(hc, c1, bb0))
                                != 0
                            {
                                break;
                            }
                            b += 128;
                            if (la | lc) == 0 {
                                break;
                            }
                        }
                        continue;
                    }
                }
            }

            // 3. Hot lead present in `(v0, v1)`: run branchless Stage 2 directly on `(v0, v1)`.
            let s0 = if m0 != 0 {
                stage2_eval::<NFD, COMPAT>(v0, unsafe { ptr.add(b) }, c0, e0, &tbl)
            } else {
                Stage2Hit::empty(v0)
            };
            let s1 = if m1 != 0 {
                stage2_eval::<NFD, COMPAT>(v1, unsafe { ptr.add(b + 64) }, c0, e0, &tbl)
            } else {
                Stage2Hit::empty(v1)
            };
            let real0 = if s0.raw != 0 {
                let (f0, r0) = stage2_refine::<NFD, COMPAT>(ptr, b, tbl.g, &s0, prev_real, s1.raw);
                if f0 != 0 {
                    *base = b;
                    return f0;
                }
                r0
            } else {
                0
            };
            if s1.raw != 0 {
                let (f1, r1) = stage2_refine::<NFD, COMPAT>(ptr, b + 64, tbl.g, &s1, real0, !0u64);
                if f1 != 0 {
                    if (f1 & 0x1FFF_FFFF_FFFF_FFFFu64) == 0 && b + 128 <= limit {
                        prev_real = real0;
                        b += 64;
                    } else {
                        *base = b + 64;
                        return f1;
                    }
                } else {
                    prev_real = r1;
                    b += 128;
                }
            } else {
                prev_real = 0;
                b += 128;
            }

            // Stay in the 128 B/iter branchless Stage-2 loop whenever both chunks were hot (or had hits).
            if (m0 != 0 && m1 != 0) || (s0.raw | s1.raw) != 0 {
                while b + 64 <= limit {
                    let p0 = unsafe { ptr.add(b) };
                    let p1 = unsafe { ptr.add(b + 64) };
                    let a = unsafe { _mm512_loadu_si512(p0.cast()) };
                    let c = unsafe { _mm512_loadu_si512(p1.cast()) };
                    let x0 = stage2_eval::<NFD, COMPAT>(a, p0, c0, e0, &tbl);
                    let x1 = stage2_eval::<NFD, COMPAT>(c, p1, c0, e0, &tbl);
                    if (x0.raw | x1.raw) == 0 {
                        prev_real = 0;
                        b += 128;
                        if _mm512_movepi8_mask(_mm512_or_si512(a, c)) == 0
                            || (COMPAT && !NFD && (x0.long | x1.long) == 0)
                        {
                            break;
                        }
                        continue;
                    }
                    let r0 = if x0.raw != 0 {
                        let (f0, r0) = stage2_refine::<NFD, COMPAT>(ptr, b, tbl.g, &x0, prev_real, x1.raw);
                        if f0 != 0 {
                            *base = b;
                            return f0;
                        }
                        r0
                    } else {
                        0
                    };
                    if x1.raw != 0 {
                        let (f1, r1) = stage2_refine::<NFD, COMPAT>(ptr, b + 64, tbl.g, &x1, r0, !0u64);
                        if f1 != 0 {
                            if (f1 & 0x1FFF_FFFF_FFFF_FFFFu64) == 0 && b + 128 <= limit {
                                prev_real = r0;
                                b += 64;
                                continue;
                            }
                            *base = b + 64;
                            return f1;
                        }
                        prev_real = r1;
                    } else {
                        prev_real = 0;
                    }
                    b += 128;
                    // Don't stay trapped in slow Stage-2 `refine_keys` on Japanese, Latin, or
                    // Cyrillic NFD/NFKD after a lone punctuation char: bounce back to the sticky loops!
                    if NFD {
                        let b_e3 = _mm512_set1_epi8(0xE3u8 as i8);
                        let b_cc = _mm512_set1_epi8(0xCCu8 as i8);
                        let b_d0 = _mm512_set1_epi8(0xD0u8 as i8);
                        if (_mm512_cmpeq_epi8_mask(a, b_e3)
                            | _mm512_cmpeq_epi8_mask(c, b_e3)
                            | _mm512_cmpeq_epi8_mask(a, b_cc)
                            | _mm512_cmpeq_epi8_mask(c, b_cc)
                            | _mm512_cmpeq_epi8_mask(a, b_d0)
                            | _mm512_cmpeq_epi8_mask(c, b_d0))
                            != 0
                        {
                            break;
                        }
                    }
                }
            }
            continue;
        }

        // Final single 64-byte chunk (`b <= limit < b + 64`).
        let p = unsafe { ptr.add(b) };
        let v0 = unsafe { _mm512_loadu_si512(p.cast()) };
        let s = stage2_eval::<NFD, COMPAT>(v0, p, c0, e0, &tbl);
        if s.raw != 0 {
            let (f, r) = stage2_refine::<NFD, COMPAT>(ptr, b, tbl.g, &s, prev_real, !0u64);
            if f != 0 {
                *base = b;
                return f;
            }
            prev_real = r;
        } else {
            prev_real = 0;
        }
        b += 64;
    }

    *base = b;
    0
}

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
#[inline(always)]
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
#[inline(always)]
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
#[inline(always)]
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
#[inline(always)]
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
#[inline(always)]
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
                // Zero-rewind isolated homomorphic NFKC emission (`COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC`):
                // emit directly into `out` without rewinding, `SpanBuf`, `compose_pair`, or exiting SIMD!
                if COMPAT
                    && (prop_meta(id).1 & FLAG_COMPAT_DECOMP) != 0
                    && let Some((off, dlen, first, cf)) = compat_table(c)
                    && (cf & (COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC)) == (COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC)
                {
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
                    push_compat_seq_dst(&mut dst, off, dlen, first);
                    written = next_pos;
                    hit &= hit - 1;
                    continue;
                }
                match verify_isolated::<COMPAT>(bytes, pos, c, id) {
                    Ok(()) => {
                        hit &= hit - 1;
                        continue;
                    }
                    Err((span_start, Some(comp)))
                        if out.is_some()
                            && unsafe { *bytes.get_unchecked(span_start) } >= 0x80
                            && comp.wrapping_sub(S_BASE) >= S_COUNT
                            && comp.wrapping_sub(0x3040) >= 0xC0 =>
                    {
                        let v = unsafe { out.as_mut().unwrap().as_mut_vec() };
                        if written < span_start {
                            v.extend_from_slice(&bytes[written..span_start]);
                        }
                        let mut enc = [0u8; 4];
                        v.extend_from_slice(
                            unsafe { char::from_u32_unchecked(comp) }
                                .encode_utf8(&mut enc)
                                .as_bytes(),
                        );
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
                    push_decomp_cp_dst::<COMPAT>(&mut dst, c);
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
