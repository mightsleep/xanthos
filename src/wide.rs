//! AVX-512 / VBMI2 + GFNI backend (64-byte vectors and fixed-stride Hangul kernels).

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
// `L = mulhi(4s, 57066) >> 11`, `V = mulhi(4·rem, 586)`, `4T = 4·rem - 112 V`, packed back in order.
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

/// Non-ASCII byte `b` looked up by `b & 127` (`vpermt2b`): continuation bytes (`80..BF`) and leads
/// whose every code point is calm (`ccc = 0`, no decomposition) are copied through unchanged.
const fn hangul_nfd_copy_class(hot: u64) -> [u8; 128] {
    let mut a = [0u8; 128];
    let mut k = 0usize;
    while k < 128 {
        let copy = if k < 64 { true } else { ((hot >> (k - 64)) & 1) == 0 };
        a[k] = if copy { 0xFF } else { 0 };
        k += 1;
    }
    a
}
static HANGUL_NFD_COPY: [[u8; 128]; 2] = [
    hangul_nfd_copy_class(HOT_BITS_NFD),
    hangul_nfd_copy_class(HOT_BITS_NFKD),
];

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
            let r4 = (s4.wrapping_sub(l * 2352)) & 0xFFFF;
            let v = (r4 * 586) >> 16;
            let t4 = (r4.wrapping_sub(v * 112)) & 0xFFFF;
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,gfni,bmi2,popcnt")]
pub(crate) fn stream_hangul_nfd_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let mut i = *idx;
    if i < 2 {
        return;
    }

    let copy_tbl = &HANGUL_NFD_COPY[COMPAT as usize];
    let copy_lo = unsafe { _mm512_loadu_si512(copy_tbl.as_ptr().cast()) };
    let copy_hi = unsafe { _mm512_loadu_si512(copy_tbl.as_ptr().add(64).cast()) };
    let sh1 = unsafe { _mm512_loadu_si512(HANGUL_NFD_SH1.as_ptr().cast()) };
    let sh2 = unsafe { _mm512_loadu_si512(HANGUL_NFD_SH2.as_ptr().cast()) };
    let c_ea = _mm512_set1_epi8(0xEAu8 as i8);
    let c_4 = _mm512_set1_epi8(4);
    let c_3f = _mm512_set1_epi8(0x3F);
    let c_3000 = _mm512_set1_epi16(0x3000);
    let c_57066 = _mm512_set1_epi16(57_066u16 as i16);
    let c_2352 = _mm512_set1_epi16(2352);
    let c_586 = _mm512_set1_epi16(586);
    let c_112 = _mm512_set1_epi16(112);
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
        let copyable = _mm512_test_epi8_mask(_mm512_permutex2var_epi8(copy_lo, b0, copy_hi), c_80) & !ascii;
        let copy = copyable & !(role1 | role2);

        // `L`, `V`, `4T` for every lane (meaningful on syllable leads).
        let h = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8::<0>(b0, gf_h), b1);
        let x2 = _mm512_and_si512(b2, c_3f);
        let x4 = _mm512_add_epi8(_mm512_add_epi8(x2, x2), _mm512_add_epi8(x2, x2));
        let div = |w: __m512i| {
            let s4 = _mm512_sub_epi16(w, c_3000);
            let l = _mm512_srli_epi16::<11>(_mm512_mulhi_epu16(s4, c_57066));
            let r4 = _mm512_sub_epi16(s4, _mm512_mullo_epi16(l, c_2352));
            let v = _mm512_mulhi_epu16(r4, c_586);
            let t4 = _mm512_sub_epi16(r4, _mm512_mullo_epi16(v, c_112));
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

static HANGUL_NFC_COPY: [[u8; 128]; 2] = [
    hangul_nfd_copy_class(HOT_BITS_NFC),
    hangul_nfd_copy_class(HOT_BITS_NFKC),
];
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,gfni,popcnt")]
pub(crate) fn stream_hangul_nfc_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 8 {
        return;
    }

    let copy_tbl = &HANGUL_NFC_COPY[COMPAT as usize];
    let copy_lo = unsafe { _mm512_loadu_si512(copy_tbl.as_ptr().cast()) };
    let copy_hi = unsafe { _mm512_loadu_si512(copy_tbl.as_ptr().add(64).cast()) };
    let sh1 = unsafe { _mm512_loadu_si512(HANGUL_NFD_SH1.as_ptr().cast()) };
    let sh2 = unsafe { _mm512_loadu_si512(HANGUL_NFD_SH2.as_ptr().cast()) };

    let b512 = |x: u8| _mm512_set1_epi8(x as i8);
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

        let copyable = _mm512_test_epi8_mask(_mm512_permutex2var_epi8(copy_lo, b0, copy_hi), c_80) & !ascii;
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
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn load<const NFD: bool, const COMPAT: bool>() -> Self {
        let (off_hot, off_g, off_v, off_lo, off_len) = match (NFD, COMPAT) {
            (false, false) => (OFF_HOT_LEAD, OFF_G, OFF_V, OFF_LO, OFF_LEN),
            (true, false) => (OFF_NFD_HOT_LEAD, OFF_NFD_G, OFF_NFD_V, OFF_NFD_LO, OFF_NFD_LEN),
            (false, true) => (OFF_NFKC_HOT_LEAD, OFF_NFKC_G, OFF_NFKC_V, OFF_NFKC_LO, OFF_NFKC_LEN),
            (true, true) => (OFF_NFKD_HOT_LEAD, OFF_NFKD_G, OFF_NFKD_V, OFF_NFKD_LO, OFF_NFKD_LEN),
        };
        // SAFETY: `DATA` is 64-byte aligned and offsets are within `BIN_LEN`.
        unsafe {
            let p = DATA.0.as_ptr();
            Self {
                hot: _mm512_load_si512(p.add(off_hot).cast()),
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

#[inline(always)]
#[target_feature(enable = "avx512f")]
fn bit_lut_512() -> __m512i {
    let x = 0x8040_2010_0804_0201u64 as i64;
    _mm512_setr_epi64(x, 0, x, 0, x, 0, x, 0)
}

#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn test_u64_bits(lane_mask: u64, byte_idx: __m512i, bit_mask: __m512i, bits: u64) -> u64 {
    let tbl = _mm512_set1_epi64(bits as i64);
    let byte_val = _mm512_permutexvar_epi8(byte_idx, tbl);
    _mm512_mask_test_epi8_mask(lane_mask, byte_val, bit_mask)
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
    let v2 = unsafe { _mm512_loadu_si512(p.add(2).cast()) };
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

/// Stage-2 NFKC (`NFD = false`) / NFKD (`NFD = true`) check for a single 64-byte chunk:
/// splits 2-byte (`C0..DF`) from 3/4-byte (`E0..F4`) so 2-byte scripts (`ar`, `latin1`, `ru`)
/// skip `v2` and the 128-slot table completely, while `emoji`/`en` skip the 128-slot table.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn stage2_compat_64<const NFD: bool>(
    v0: __m512i,
    p: *const u8,
    c0: __m512i,
    e0: __m512i,
    tbl: &Stage2Vecs,
) -> Stage2Hit {
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let off_e2_lo = if NFD { OFF_NFKD_E2_LO } else { OFF_NFKC_E2_LO };
    let off_e2_len = if NFD { OFF_NFKD_E2_LEN } else { OFF_NFKC_E2_LEN };
    let off_f0_lo = if NFD { OFF_NFKD_F0_LO } else { OFF_NFKC_F0_LO };
    let off_f0_len = if NFD { OFF_NFKD_F0_LEN } else { OFF_NFKC_F0_LEN };
    let off_2b = if NFD { OFF_NFKD_2B } else { OFF_NFKC_2B };

    // SAFETY: caller guarantees `p + 66 <= bytes.as_ptr() + bytes.len()`.
    let v1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
    let long = _mm512_cmpge_epu8_mask(v0, e0);
    let two_b = _mm512_cmpge_epu8_mask(v0, c0) & !long;

    let mut v2 = v0;
    let mut table_hit = 0u64;
    let mut extra = 0u64;

    if long != 0 {
        v2 = unsafe { _mm512_loadu_si512(p.add(2).cast()) };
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
                    let byte_idx = _mm512_and_si512(_mm512_srli_epi16(v2, 3), b(7));
                    let bit_mask = _mm512_shuffle_epi8(bit_lut_512(), _mm512_and_si512(v2, b(7)));
                    extra |= test_u64_bits(e2_80, byte_idx, bit_mask, NFKC_E2_80_BITS);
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

    let mut two_b_hit = if two_b != 0 {
        let t = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(off_2b).cast()) };
        let idx_lo = _mm512_and_si512(v0, b(31));
        let idx_len = _mm512_or_si512(idx_lo, b(32));
        let lo2 = _mm512_permutexvar_epi8(idx_lo, t);
        let len2 = _mm512_permutexvar_epi8(idx_len, t);
        _mm512_mask_cmple_epu8_mask(two_b, _mm512_sub_epi8(v1, lo2), len2)
    } else {
        0
    };
    if !NFD && two_b_hit != 0 {
        // Strip calm `C2 AB/BB` (`«»`, common in `ru`/`fr`) and `D9 A0..AF` (Arabic digits `٠..٩`).
        let m_c2 = _mm512_mask_cmpeq_epi8_mask(two_b_hit, v0, b(0xC2));
        if m_c2 != 0 {
            let guil = _mm512_mask_cmpeq_epi8_mask(m_c2, _mm512_and_si512(v1, b(0xEF)), b(0xAB));
            two_b_hit &= !guil;
        }
        let m_d9 = _mm512_mask_cmpeq_epi8_mask(two_b_hit, v0, b(0xD9));
        if m_d9 != 0 {
            two_b_hit &= !_mm512_mask_cmple_epu8_mask(m_d9, _mm512_sub_epi8(v1, b(0xA0)), b(15));
        }
    }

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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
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
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let e0_hit = _mm512_mask_cmpeq_epi8_mask(hit, h.v0, b(0xE0));
    if e0_hit == 0 {
        return hit;
    }

    // SAFETY: `base >= 3` and `base + 64 <= bytes.len()`.
    let (pm3, pm2, pm1) = unsafe {
        let p = ptr.add(base);
        (
            _mm512_loadu_si512(p.sub(3).cast()),
            _mm512_loadu_si512(p.sub(2).cast()),
            _mm512_loadu_si512(p.sub(1).cast()),
        )
    };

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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn filter_safe_nfd_like_hits<const COMPAT: bool>(
    ptr: *const u8,
    base: usize,
    g_vec: __m512i,
    h: &Stage2Hit,
    prev_real: u64,
    next_raw: u64,
) -> (u64, u64) {
    if (h.table | h.two_b) == 0 {
        return (h.raw, h.raw);
    }
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let bit_lut = bit_lut_512();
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
        let byte_idx = _mm512_and_si512(_mm512_srli_epi16(next, 3), b(7));
        let bit_mask = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(next, b(7)));

        let mut rem_t = h.table;
        for _ in 0..3 {
            let tz = rem_t.trailing_zeros() as usize;
            // SAFETY: `base + tz + 1 < bytes.len()` because `rem_t` only has valid UTF-8 lead bytes.
            let s = unsafe {
                let b0 = *ptr.add(base + tz);
                let g = *DATA.0.get_unchecked(OFF_NFD_G + (b0 & 63) as usize);
                if b0 >= 0xE0 {
                    g.wrapping_add(*ptr.add(base + tz + 1)) & 127
                } else {
                    g & 127
                }
            };
            let ms = _mm512_mask_cmpeq_epi8_mask(rem_t, slot7, b(s));
            let hot_bits = read_u64(OFF_NFD_HOT_BITS + (s as usize) * 8);
            let hot_s = test_u64_bits(ms, byte_idx, bit_mask, hot_bits);
            real_hit &= !(ms & !hot_s);
            if hot_s != 0 {
                let decomp_bits = read_u64(OFF_NFD_DECOMP_BITS + (s as usize) * 8);
                let decomp_s = test_u64_bits(hot_s, byte_idx, bit_mask, decomp_bits);
                pure_mark |= hot_s & !decomp_s;
            }
            rem_t ^= ms;
            if rem_t == 0 {
                break;
            }
        }
    } else {
        let next = if h.table == 0 {
            h.v1
        } else if h.two_b == 0 {
            h.v2
        } else {
            _mm512_mask_mov_epi8(h.v1, h.long, h.v2)
        };
        let byte_idx = _mm512_and_si512(_mm512_srli_epi16(next, 3), b(7));
        let bit_mask = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(next, b(7)));

        if h.table != 0 {
            let slot7 = _mm512_and_si512(_mm512_add_epi8(_mm512_permutexvar_epi8(h.v0, g_vec), h.v1), b(0x7F));
            let mut rem_t = h.table;
            for _ in 0..3 {
                let tz = rem_t.trailing_zeros() as usize;
                let s = unsafe {
                    let b0 = *ptr.add(base + tz);
                    let g = *DATA.0.get_unchecked(OFF_NFKD_G + (b0 & 63) as usize);
                    g.wrapping_add(*ptr.add(base + tz + 1)) & 127
                };
                let ms = _mm512_mask_cmpeq_epi8_mask(rem_t, slot7, b(s));
                let hot_bits = read_u64(OFF_NFKD_HOT_BITS + (s as usize) * 8);
                let hot_s = test_u64_bits(ms, byte_idx, bit_mask, hot_bits);
                real_hit &= !(ms & !hot_s);
                if hot_s != 0 {
                    let decomp_bits = read_u64(OFF_NFKD_DECOMP_BITS + (s as usize) * 8);
                    let decomp_s = test_u64_bits(hot_s, byte_idx, bit_mask, decomp_bits);
                    pure_mark |= hot_s & !decomp_s;
                }
                rem_t ^= ms;
                if rem_t == 0 {
                    break;
                }
            }
        }

        if h.two_b != 0 {
            let mut rem_2 = h.two_b;
            for _ in 0..3 {
                let tz = rem_2.trailing_zeros() as usize;
                let b0 = unsafe { *ptr.add(base + tz) };
                let idx = (b0 & 31) as usize;
                let ms = _mm512_mask_cmpeq_epi8_mask(rem_2, h.v0, b(b0));
                let hot_bits = read_u64(OFF_NFKD_2B_HOT_BITS + idx * 8);
                let hot_s = test_u64_bits(ms, byte_idx, bit_mask, hot_bits);
                real_hit &= !(ms & !hot_s);
                if hot_s != 0 {
                    let decomp_bits = read_u64(OFF_NFKD_2B_DECOMP_BITS + idx * 8);
                    let decomp_s = test_u64_bits(hot_s, byte_idx, bit_mask, decomp_bits);
                    pure_mark |= hot_s & !decomp_s;
                }
                rem_2 ^= ms;
                if rem_2 == 0 {
                    break;
                }
            }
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
    if base >= 1 {
        // If `bytes[base + i - 1] < 0x80`, the preceding char is 1-byte ASCII (NFD-calm!),
        // so `i` cannot be adjacent to a preceding hit (critical for `a + 030C + i + 0301`).
        let pm1 = unsafe { _mm512_loadu_si512(ptr.add(base - 1).cast()) };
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn filter_safe_nfkc_hits(
    ptr: *const u8,
    base: usize,
    g_vec: __m512i,
    h: &Stage2Hit,
    prev_real: u64,
    next_raw: u64,
) -> (u64, u64) {
    let mut rem = if (h.raw & h.long) != 0 {
        let f = filter_safe_e0_hits(ptr, base, h, h.raw, prev_real, next_raw);
        if f == 0 {
            return (0, h.raw);
        }
        f
    } else {
        h.raw
    };

    let mut real_hit = h.raw;
    let mut rem_t = h.table & rem;
    let mut rem_2 = h.two_b & rem;
    if (rem_t | rem_2) != 0 {
        let b = |x: u8| _mm512_set1_epi8(x as i8);
        let next = if rem_t == 0 {
            h.v1
        } else if rem_2 == 0 {
            h.v2
        } else {
            _mm512_mask_mov_epi8(h.v1, h.long, h.v2)
        };
        let byte_idx = _mm512_and_si512(_mm512_srli_epi16(next, 3), b(7));
        let bit_mask = _mm512_shuffle_epi8(bit_lut_512(), _mm512_and_si512(next, b(7)));

        if rem_t != 0 {
            let slot7 = _mm512_and_si512(_mm512_add_epi8(_mm512_permutexvar_epi8(h.v0, g_vec), h.v1), b(0x7F));
            for _ in 0..3 {
                let tz = rem_t.trailing_zeros() as usize;
                let s = unsafe {
                    let b0 = *ptr.add(base + tz);
                    let g = *DATA.0.get_unchecked(OFF_NFKC_G + (b0 & 63) as usize);
                    g.wrapping_add(*ptr.add(base + tz + 1)) & 127
                };
                let ms = _mm512_mask_cmpeq_epi8_mask(rem_t, slot7, b(s));
                let hot_bits = read_u64(OFF_NFKC_HOT_BITS + (s as usize) * 8);
                let hot_s = test_u64_bits(ms, byte_idx, bit_mask, hot_bits);
                let fp = ms & !hot_s;
                real_hit &= !fp;
                rem &= !fp;
                rem_t ^= ms;
                if rem_t == 0 {
                    break;
                }
            }
        }

        if rem_2 != 0 {
            for _ in 0..3 {
                let tz = rem_2.trailing_zeros() as usize;
                let b0 = unsafe { *ptr.add(base + tz) };
                let idx = (b0 & 31) as usize;
                let ms = _mm512_mask_cmpeq_epi8_mask(rem_2, h.v0, b(b0));
                let hot_bits = read_u64(OFF_NFKC_2B_HOT_BITS + idx * 8);
                let hot_s = test_u64_bits(ms, byte_idx, bit_mask, hot_bits);
                let fp = ms & !hot_s;
                real_hit &= !fp;
                rem &= !fp;
                rem_2 ^= ms;
                if rem_2 == 0 {
                    break;
                }
            }
        }
    }

    if rem == 0 {
        return (0, real_hit);
    }
    if ((h.raw ^ real_hit) & h.long) != 0 && (rem & h.long) != 0 {
        rem = filter_safe_e0_hits(ptr, base, h, real_hit, prev_real, next_raw);
    }
    (rem, real_hit)
}

#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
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
            let h0 = _mm512_maskz_permutexvar_epi8(l0, v0, tbl.hot);
            let h1 = _mm512_maskz_permutexvar_epi8(l1, v1, tbl.hot);
            if _mm512_movepi8_mask(_mm512_or_si512(h0, h1)) == 0 {
                prev_real = 0;
                b += 128;
                while b + 64 <= limit {
                    let a = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                    let c = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                    let la = _mm512_cmpge_epu8_mask(a, c0);
                    let lc = _mm512_cmpge_epu8_mask(c, c0);
                    let ha = _mm512_maskz_permutexvar_epi8(la, a, tbl.hot);
                    let hc = _mm512_maskz_permutexvar_epi8(lc, c, tbl.hot);
                    if _mm512_movepi8_mask(_mm512_or_si512(ha, hc)) != 0 {
                        if _mm512_movepi8_mask(ha) == 0 {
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

            let m0 = _mm512_movepi8_mask(h0);
            let m1 = _mm512_movepi8_mask(h1);

            // 2b. Sticky 128 B/iter Korean fast-loop (`E1 84..87` for NFD/NFKD; `EA B0..BF` for NFKC).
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
                            let ha = _mm512_movepi8_mask(_mm512_maskz_permutexvar_epi8(la, a, tbl.hot));
                            let hc = _mm512_movepi8_mask(_mm512_maskz_permutexvar_epi8(lc, c, tbl.hot));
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
            } else if COMPAT {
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
                            let ha = _mm512_movepi8_mask(_mm512_maskz_permutexvar_epi8(la, a, tbl.hot));
                            let hc = _mm512_movepi8_mask(_mm512_maskz_permutexvar_epi8(lc, c, tbl.hot));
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
                        if _mm512_movepi8_mask(_mm512_or_si512(a, c)) == 0 {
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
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
            // Inline algebraic fast path for NFC once output buffer exists: avoid leaving AVX-512
            // for isolated Latin-1 (`ascii + CC xx`), Cyrillic (`и/е + CC 86/88`), and Kana (`E3 + E3 82 99/9A`).
            if !COMPAT && let Some(s) = out.as_mut() {
                let b0 = unsafe { *bytes.get_unchecked(pos) };
                if b0 == 0xCC && pos > written && pos + 2 < len {
                    let next_b = unsafe { *bytes.get_unchecked(pos + 2) };
                    let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
                    let prev_b = unsafe { *bytes.get_unchecked(pos - 1) };
                    if prev_b < 0x80 && next_b < 0x80 {
                        let lat_b1 = compose_latin1_fast(prev_b, b1);
                        if lat_b1 != 0 {
                            let v = unsafe { s.as_mut_vec() };
                            if written < pos - 1 {
                                v.extend_from_slice(&bytes[written..pos - 1]);
                            }
                            v.extend_from_slice(&[0xC3, lat_b1]);
                            written = pos + 2;
                            hit &= hit - 1;
                            continue;
                        }
                    } else if pos >= written + 2
                        && unsafe { *bytes.get_unchecked(pos - 2) } == 0xD0
                        && (next_b < 0x80 || (next_b & 0xFE) == 0xD0)
                    {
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
                } else if b0 == 0xE3
                    && pos >= written + 3
                    && pos + 3 < len
                    && unsafe {
                        *bytes.get_unchecked(pos + 1) == 0x82
                            && (*bytes.get_unchecked(pos + 2) == 0x99 || *bytes.get_unchecked(pos + 2) == 0x9A)
                            && *bytes.get_unchecked(pos - 3) == 0xE3
                    }
                    && ((tz + 3 < 64 && ((hit >> (tz + 3)) & 1) == 0)
                        || unsafe { *bytes.get_unchecked(pos + 3) } < 0x80)
                {
                    let a = 0x3000u32
                        | (((unsafe { *bytes.get_unchecked(pos - 2) } & 0x3F) as u32) << 6)
                        | (unsafe { *bytes.get_unchecked(pos - 1) } & 0x3F) as u32;
                    let h = if a.wrapping_sub(0x3040) < 64 {
                        a - 0x3040
                    } else if a.wrapping_sub(0x30A0) < 64 {
                        a - 0x30A0
                    } else {
                        64
                    };
                    let b2 = unsafe { *bytes.get_unchecked(pos + 2) };
                    let comp = if h < 64 {
                        if b2 == 0x99 && (((KANA_DAKUTEN_64 >> 1) >> h) & 1) != 0 {
                            a + 1
                        } else if b2 == 0x9A && (((KANA_HANDAKUTEN_64 >> 2) >> h) & 1) != 0 {
                            a + 2
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    if comp != 0 {
                        let v = unsafe { s.as_mut_vec() };
                        if written < pos - 3 {
                            v.extend_from_slice(&bytes[written..pos - 3]);
                        }
                        v.extend_from_slice(&[
                            (0xE0 | (comp >> 12)) as u8,
                            (0x80 | ((comp >> 6) & 63)) as u8,
                            (0x80 | (comp & 63)) as u8,
                        ]);
                        written = pos + 3;
                        hit &= hit - 1;
                        continue;
                    }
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
                match verify_isolated::<COMPAT>(bytes, pos, c, id) {
                    Ok(()) => {
                        hit &= hit - 1;
                        continue;
                    }
                    Err((span_start, Some(comp)))
                        if !COMPAT && out.is_some() && comp.wrapping_sub(S_BASE) >= S_COUNT =>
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) fn nfc_compat<const COMPAT: bool>(text: &str) -> Cow<'_, str> {
    let mut out: Option<String> = None;
    nfc_compat_opt::<COMPAT>(text, &mut out);
    match out {
        None => Cow::Borrowed(text),
        Some(s) => Cow::Owned(s),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) fn nfc_compat_into<const COMPAT: bool>(text: &str, dst: &mut String) {
    dst.reserve(text.len());
    let mut out = Some(core::mem::take(dst));
    nfc_compat_opt::<COMPAT>(text, &mut out);
    *dst = out.unwrap();
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) fn is_nfc_compat<const COMPAT: bool>(text: &str) -> bool {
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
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
            // Inline algebraic fast path for NFD once output buffer exists: stay inside AVX-512 for
            // Latin-1 (`C3 80..BF`), Kana (`E3` `±1`/`±2`), and Cyrillic (`й`/`Й`/`ё`/`Ё`).
            if !COMPAT && let Some(s) = out.as_mut() {
                let b0 = unsafe { *bytes.get_unchecked(pos) };
                if b0 == 0xC3 && is_hard_nfd_boundary(bytes, pos + 2) {
                    let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
                    let idx = (b1 & 31) as usize;
                    let mark = LATIN1_MARK[idx];
                    if mark != 0 && b1 != 0x9F {
                        let v = unsafe { s.as_mut_vec() };
                        if written < pos {
                            v.extend_from_slice(&bytes[written..pos]);
                        }
                        v.extend_from_slice(&[LATIN1_BASE[idx] | (b1 & 0x20), 0xCC, mark]);
                        written = pos + 2;
                    }
                    hit &= hit - 1;
                    continue;
                }
                if b0 == 0xE3 && is_hard_nfd_boundary(bytes, pos + 3) {
                    let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
                    let b2 = unsafe { *bytes.get_unchecked(pos + 2) };
                    let cp = 0x3000u32 | (((b1 & 0x3F) as u32) << 6) | (b2 & 0x3F) as u32;
                    let h = if cp.wrapping_sub(0x3040) < 64 {
                        cp - 0x3040
                    } else if cp.wrapping_sub(0x30A0) < 64 {
                        cp - 0x30A0
                    } else {
                        64
                    };
                    if h < 64 {
                        if ((KANA_DAKUTEN_64 >> h) & 1) != 0 {
                            let d = cp - 1;
                            let v = unsafe { s.as_mut_vec() };
                            if written < pos {
                                v.extend_from_slice(&bytes[written..pos]);
                            }
                            v.extend_from_slice(&[
                                (0xE0 | (d >> 12)) as u8,
                                (0x80 | ((d >> 6) & 63)) as u8,
                                (0x80 | (d & 63)) as u8,
                                0xE3,
                                0x82,
                                0x99,
                            ]);
                            written = pos + 3;
                            hit &= hit - 1;
                            continue;
                        }
                        if ((KANA_HANDAKUTEN_64 >> h) & 1) != 0 {
                            let d = cp - 2;
                            let v = unsafe { s.as_mut_vec() };
                            if written < pos {
                                v.extend_from_slice(&bytes[written..pos]);
                            }
                            v.extend_from_slice(&[
                                (0xE0 | (d >> 12)) as u8,
                                (0x80 | ((d >> 6) & 63)) as u8,
                                (0x80 | (d & 63)) as u8,
                                0xE3,
                                0x82,
                                0x9A,
                            ]);
                            written = pos + 3;
                            hit &= hit - 1;
                            continue;
                        }
                    }
                }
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
                if !COMPAT
                    && c.wrapping_sub(S_BASE) >= S_COUNT
                    && let Some(s) = out.as_mut()
                {
                    let v = unsafe { s.as_mut_vec() };
                    let mut dst = DstBuf::new(v);
                    if written < pos {
                        dst.push_slice(&bytes[written..pos]);
                    }
                    push_decomp_cp_dst::<false>(&mut dst, c);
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) fn nfd_compat<const COMPAT: bool>(text: &str) -> Cow<'_, str> {
    let mut out: Option<String> = None;
    nfd_compat_opt::<COMPAT>(text, &mut out);
    match out {
        None => Cow::Borrowed(text),
        Some(s) => Cow::Owned(s),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) fn nfd_compat_into<const COMPAT: bool>(text: &str, dst: &mut String) {
    dst.reserve(text.len());
    let mut out = Some(core::mem::take(dst));
    nfd_compat_opt::<COMPAT>(text, &mut out);
    *dst = out.unwrap();
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) fn is_nfd_compat<const COMPAT: bool>(text: &str) -> bool {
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
