//! Fixed-stride AVX-512 VBMI2 + GFNI Hangul `NFC <-> NFD/NFKD` streaming kernels.

use core::arch::x86_64::*;

use crate::dirty::*;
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
pub(super) static HANGUL_NFD_SH1: [u8; 64] = hangul_nfd_lane_shift(1);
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
