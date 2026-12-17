//! Compress-free AVX2 Hangul `NFC <-> NFD/NFKD` streaming kernels.

use core::arch::x86_64::*;

use crate::dirty::*;
use crate::tables::*;

// Hangul NFC -> NFD/NFKD streaming kernel for AVX2, which has no byte compress.
//
// Every input byte becomes one 32-bit item of 0, 1 or 3 output bytes: ASCII stays itself, a
// syllable's lead byte becomes `E1 84 80+L`, its second byte `E1 85 A1+V` and its third byte
// `E1 86 A7+T` (`E1 87 80+T-25` for T >= 25, nothing for T = 0). A 16 B block is widened to 16-bit
// lanes; the division runs on lead lanes and V/T reach their byte one and two lanes later,
// carried across blocks in registers. Groups of four items are packed by one `pshufb` from a
// 256-row table indexed by the (has output, has 3 bytes) nibbles of the group.

const HANGUL_NFD_BLOCK: usize = 16;

#[repr(align(16))]
struct HangulNfdPack([[u8; 16]; 256]);
static HANGUL_NFD_PACK: HangulNfdPack = HangulNfdPack(hangul_nfd_pack());
static HANGUL_NFD_PACK_LEN: [u8; 256] = hangul_nfd_pack_len();

/// Row `has | is3 << 4`: the bytes of items `k` with `has` bit `k`, 3 of them if `is3` bit `k`.
const fn hangul_nfd_pack() -> [[u8; 16]; 256] {
    let mut t = [[0x80u8; 16]; 256];
    let mut idx = 0usize;
    while idx < 256 {
        let mut o = 0usize;
        let mut k = 0usize;
        while k < 4 {
            if (idx >> k) & 1 != 0 {
                let n = if (idx >> (4 + k)) & 1 != 0 { 3 } else { 1 };
                let mut b = 0;
                while b < n {
                    t[idx][o] = (4 * k + b) as u8;
                    o += 1;
                    b += 1;
                }
            }
            k += 1;
        }
        idx += 1;
    }
    t
}

const fn hangul_nfd_pack_len() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut idx = 0usize;
    while idx < 256 {
        let has = (idx & 15) as u32;
        let is3 = (idx >> 4) as u32 & has;
        t[idx] = (has.count_ones() + 2 * is3.count_ones()) as u8;
        idx += 1;
    }
    t
}

// Proof over every syllable index: the flat division (`L`, `q = s / 28`, `T = s - 28q`,
// `V = q - 21L`) is exact, and the item words built from it are the jamo's UTF-8 bytes.
const _: () = {
    let mut s = 0u32;
    while s < S_COUNT {
        let l = ((s * 57_066) >> 16) >> 9;
        let q = ((s * 37_450) >> 16) >> 4;
        let t = s - 28 * q;
        let v = q - 21 * l;
        assert!(l == s / 588 && t == s % 28 && v == (s % 588) / 28);
        let jl = 0x1100 + l;
        let jv = 0x1161 + v;
        assert!(0x80 + l == (0x80 | (jl & 0x3F)) && 0x84 == (0x80 | ((jl >> 6) & 0x3F)));
        assert!(0xA1 + v == (0x80 | (jv & 0x3F)) && 0x85 == (0x80 | ((jv >> 6) & 0x3F)));
        // `ct`: low byte = last byte of the T jamo, high byte = its middle byte - 0x84
        let ct = t + 0x02A7 + if t > 24 { 0xC0 } else { 0 };
        if t == 0 {
            assert!(ct == 0x02A7);
        } else {
            let jt = 0x11A7 + t;
            assert!(ct != 0x02A7);
            assert!((ct & 0xFF) == (0x80 | (jt & 0x3F)) && (ct >> 8) + 0x84 == (0x80 | ((jt >> 6) & 0x3F)));
        }
        s += 1;
    }
};

/// Word lanes of `cur` moved up by 1 (`K = 14`) or 2 (`K = 12`) lanes, the bottom from `prev`.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn hangul_up<const K: i32>(cur: __m256i, prev: __m256i) -> __m256i {
    _mm256_alignr_epi8::<K>(cur, _mm256_permute2x128_si256::<0x21>(prev, cur))
}

/// One 16 B block at `i`. Returns the bytes consumed (16, or the first byte it cannot do) and the
/// new output pointer.
///
/// # Safety
/// `i + 18 <= bytes.len()` and at least 64 writable bytes at `d`.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn hangul_nfd_block(
    bytes: &[u8],
    i: usize,
    mut d: *mut u8,
    carry: &mut (__m256i, __m256i, __m256i),
) -> (usize, *mut u8) {
    // SAFETY: the caller guarantees `i + 18 <= len`, so the loads at `i`, `i + 1`, `i + 2` are in bounds.
    let (w0, w1, w2) = unsafe {
        let p = bytes.as_ptr().add(i);
        (
            _mm256_cvtepu8_epi16(_mm_loadu_si128(p.cast())),
            _mm256_cvtepu8_epi16(_mm_loadu_si128(p.add(1).cast())),
            _mm256_cvtepu8_epi16(_mm_loadu_si128(p.add(2).cast())),
        )
    };
    let ascii = _mm256_cmpgt_epi16(_mm256_set1_epi16(0x80), w0);
    // EA..ED + 0x7F16 = 0x8000..0x8003, the four smallest i16 values
    let lead = _mm256_cmpgt_epi16(
        _mm256_set1_epi16(0x8004u16 as i16),
        _mm256_add_epi16(w0, _mm256_set1_epi16(0x7F16)),
    );

    let c3f = _mm256_set1_epi16(0x3F);
    let cp = _mm256_or_si256(
        _mm256_or_si256(
            _mm256_slli_epi16::<12>(w0),
            _mm256_slli_epi16::<6>(_mm256_and_si256(w1, c3f)),
        ),
        _mm256_and_si256(w2, c3f),
    );
    let s = _mm256_sub_epi16(cp, _mm256_set1_epi16(S_BASE as u16 as i16));
    let valid = _mm256_cmpeq_epi16(_mm256_min_epu16(s, _mm256_set1_epi16(S_COUNT as i16 - 1)), s);
    // flat division, no serial chain (proof above)
    let l = _mm256_srli_epi16::<9>(_mm256_mulhi_epu16(s, _mm256_set1_epi16(57_066u16 as i16)));
    let q = _mm256_srli_epi16::<4>(_mm256_mulhi_epu16(s, _mm256_set1_epi16(37_450u16 as i16)));
    let t = _mm256_sub_epi16(s, _mm256_mullo_epi16(q, _mm256_set1_epi16(28)));
    let v = _mm256_sub_epi16(q, _mm256_mullo_epi16(l, _mm256_set1_epi16(21)));
    let hv_lead = _mm256_add_epi16(v, _mm256_set1_epi16(0xA1));
    let ct_lead = _mm256_add_epi16(
        _mm256_add_epi16(t, _mm256_set1_epi16(0x02A7)),
        _mm256_and_si256(_mm256_cmpgt_epi16(t, _mm256_set1_epi16(24)), _mm256_set1_epi16(0xC0)),
    );

    let (p_lead, p_hv, p_ct) = *carry;
    let r1 = hangul_up::<14>(lead, p_lead);
    let r2 = hangul_up::<12>(lead, p_lead);
    let hv = hangul_up::<14>(hv_lead, p_hv);
    let ct = hangul_up::<12>(ct_lead, p_ct);
    *carry = (lead, hv_lead, ct_lead);

    // item = lo | hi << 16 with lo = E1 | middle byte << 8 (or the ASCII byte), hi = last byte
    let x = _mm256_and_si256(r2, ct);
    let hi = _mm256_or_si256(
        _mm256_or_si256(
            _mm256_and_si256(lead, _mm256_add_epi16(l, _mm256_set1_epi16(0x80))),
            _mm256_and_si256(r1, hv),
        ),
        _mm256_and_si256(x, _mm256_set1_epi16(0xFF)),
    );
    let lo_j = _mm256_add_epi16(
        _mm256_set1_epi16(0x84E1u16 as i16),
        _mm256_or_si256(
            _mm256_and_si256(r1, _mm256_set1_epi16(0x100)),
            _mm256_and_si256(x, _mm256_set1_epi16(0xFF00u16 as i16)),
        ),
    );
    let lo = _mm256_blendv_epi8(lo_j, w0, ascii);

    let roles = _mm256_or_si256(_mm256_or_si256(lead, r1), r2);
    let t_zero = _mm256_cmpeq_epi16(ct, _mm256_set1_epi16(0x02A7));
    let j3 = _mm256_andnot_si256(_mm256_and_si256(r2, t_zero), roles);
    let has = _mm256_or_si256(ascii, j3);
    // neither ASCII nor a syllable byte, or a lead whose syllable is out of range (U+D7A4..)
    let bad = _mm256_or_si256(
        _mm256_cmpeq_epi16(_mm256_or_si256(ascii, roles), _mm256_setzero_si256()),
        _mm256_andnot_si256(valid, lead),
    );
    let (has, j3, adv) = if _mm256_testz_si256(bad, bad) == 0 {
        let bm = _mm256_movemask_epi8(_mm256_packs_epi16(bad, bad)) as u32; // lanes 0..8 -> bits 0..8, 8..16 -> 16..24
        let f = ((bm & 0xFF) | ((bm >> 8) & 0xFF00)).trailing_zeros();
        let iota = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let own = _mm256_cmpgt_epi16(_mm256_set1_epi16(f as i16), iota);
        (_mm256_and_si256(has, own), _mm256_and_si256(j3, own), f as usize)
    } else {
        (has, j3, HANGUL_NFD_BLOCK)
    };
    // byte g of `z` is the pack row of group g: [has 0-3, j3 0-3, has 4-7, j3 4-7] per 128-bit lane
    let reorder = _mm256_setr_epi8(
        0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15, 0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15,
    );
    let z = _mm256_movemask_epi8(_mm256_shuffle_epi8(_mm256_packs_epi16(has, j3), reorder)) as u32;

    let items_lo = _mm256_unpacklo_epi16(lo, hi); // groups 0 | 2
    let items_hi = _mm256_unpackhi_epi16(lo, hi); // groups 1 | 3
    let mut emit = |x: __m128i, g: u32| {
        let row = ((z >> (8 * g)) & 0xFF) as usize;
        // SAFETY: `row < 256`; the caller guarantees 64 writable bytes at the block's `d`, and four
        // groups advance `d` by at most 36 before the last 16 B store.
        unsafe {
            let sh = _mm_load_si128(HANGUL_NFD_PACK.0.as_ptr().add(row).cast());
            _mm_storeu_si128(d.cast(), _mm_shuffle_epi8(x, sh));
            d = d.add(*HANGUL_NFD_PACK_LEN.get_unchecked(row) as usize);
        }
    };
    emit(_mm256_castsi256_si128(items_lo), 0);
    emit(_mm256_castsi256_si128(items_hi), 1);
    emit(_mm256_extracti128_si256::<1>(items_lo), 2);
    emit(_mm256_extracti128_si256::<1>(items_hi), 3);
    (adv, d)
}

/// AVX2 Hangul `NFC -> NFD/NFKD` streaming kernel (see above).
///
/// Entry: `*idx` is a character boundary. Emits the normalization of `bytes[*idx..new]` into `dst`
/// and leaves `*idx = new` on a character boundary; stops at the first character that is neither
/// ASCII nor a Hangul syllable, or when fewer than 18 bytes remain at a block start.
#[target_feature(enable = "avx2")]
pub(crate) fn stream_hangul_nfd_avx2(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const B: usize = HANGUL_NFD_BLOCK;
    let len = bytes.len();
    let mut i = *idx;
    let mut d = dst.dst;
    // Entry on a character boundary: no syllable reaches into lanes 0 and 1, the carry is empty.
    let zero = _mm256_setzero_si256();
    let mut carry = (zero, zero, zero);
    'run: {
        // Two blocks per iteration: 128 B of room covers both (at most 48 B each, plus 16 B overhang).
        while i + 2 * B + 2 <= len {
            if (dst.end as usize - d as usize) < 128 {
                dst.dst = d;
                dst.grow(128);
                d = dst.dst;
            }
            // SAFETY: `i + 2 * B + 2 <= len` covers both blocks' loads; room checked above.
            let (adv, nd) = unsafe { hangul_nfd_block(bytes, i, d, &mut carry) };
            d = nd;
            if adv != B {
                i += adv;
                break 'run;
            }
            let (adv, nd) = unsafe { hangul_nfd_block(bytes, i + B, d, &mut carry) };
            d = nd;
            i += B + adv;
            if adv != B {
                break 'run;
            }
        }
        if i + B + 2 <= len {
            if (dst.end as usize - d as usize) < 64 {
                dst.dst = d;
                dst.grow(64);
                d = dst.dst;
            }
            // SAFETY: `i + B + 2 <= len`; room checked above.
            let (adv, nd) = unsafe { hangul_nfd_block(bytes, i, d, &mut carry) };
            d = nd;
            i += adv;
        }
    }
    // A clean block may end inside a syllable (its tail bytes belong to the next block, which did
    // not run): retract the 3 B emitted per byte already taken and stop at the syllable's start.
    if i < len {
        let mut j = i;
        while (unsafe { *bytes.get_unchecked(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        d = unsafe { d.sub(3 * (i - j)) };
        i = j;
    }
    dst.dst = d;
    *idx = i;
}

// Hangul `NFD -> NFC/NFKC` for AVX2: fixed 56 B stride, every input byte owns at most 1 output
// byte, as in the AVX-512 kernel (`L` bytes -> `[e0, e1, e2]`, `V`/`T` dropped, ASCII and calm
// characters copied).
//
// Block `i` reads a 64 B window at `i - 8` as two ymm halves and owns lanes `8..64`. Each lane
// tests its `V` and `T` through its own loads at `+3` and `+6` instead of shifted masks, so no
// lookahead lanes are needed; an `L` in lanes `0..8` still drops its `V`/`T` tail and finishes its
// `e1`/`e2` in lanes `8..10`. `low = ((b1 & 3) << 6) | (b2 & 0x3F)` is the low byte of a
// `U+1100..11FF` jamo (proof B of the AVX-512 kernel, without GFNI), so `L`, `V - 0x61` and
// `T - 0xA7` are its indices. The output is packed 8 lanes at a time by `pshufb` from a 256-row table.

const NFC_STRIDE: usize = 56;
const NFC_OWN: u64 = !0xFF;

/// Row `m`: the lanes `j` with bit `j` of `m`, in order (`0x80` pads), for a group in the low
/// (`[0]`) or high (`[1]`) half of a 128-bit lane.
pub(super) static HANGUL_NFC_PACK8: [[[u8; 8]; 256]; 2] = hangul_nfc_pack8();
pub(super) static HANGUL_NFC_PACK8_LEN: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut m = 0usize;
    while m < 256 {
        t[m] = (m as u8).count_ones() as u8;
        m += 1;
    }
    t
};

const fn hangul_nfc_pack8() -> [[[u8; 8]; 256]; 2] {
    let mut t = [[[0x80u8; 8]; 256]; 2];
    let mut m = 0usize;
    while m < 256 {
        let mut o = 0usize;
        let mut j = 0usize;
        while j < 8 {
            if (m >> j) & 1 != 0 {
                t[0][m][o] = j as u8;
                t[1][m][o] = 8 + j as u8;
                o += 1;
            }
            j += 1;
        }
        m += 1;
    }
    t
}

/// `pshufb` nibble tables of a hot-lead bitmap (bit `b - 0xC0` of `hot`): byte `b` is copyable
/// (ASCII, continuation, or calm lead) iff `col[b & 15] & row[b >> 4] == 0`.
const fn hangul_nfc_hot_nibbles(hot: u64) -> [[u8; 16]; 2] {
    let mut col = [0u8; 16];
    let mut row = [0u8; 16];
    let mut r = 0usize;
    while r < 4 {
        row[12 + r] = 1 << r;
        let mut c = 0usize;
        while c < 16 {
            if (hot >> (16 * r + c)) & 1 != 0 {
                col[c] |= 1 << r;
            }
            c += 1;
        }
        r += 1;
    }
    [col, row]
}
pub(super) static HANGUL_NFC_HOT: [[[u8; 16]; 2]; 2] = [
    hangul_nfc_hot_nibbles(HOT_BITS_NFC),
    hangul_nfc_hot_nibbles(HOT_BITS_NFKC),
];
pub(super) static LATIN_NFD_HOT: [[[u8; 16]; 2]; 2] = [
    hangul_nfc_hot_nibbles(HOT_BITS_NFD),
    hangul_nfc_hot_nibbles(HOT_BITS_NFKD),
];

// Compile-time proofs for the AVX2 Hangul NFC kernel.
const _: () = {
    // A. The nibble test matches the hot bitmap for every byte, and `E1` (every jamo lead) is hot.
    let mut k = 0usize;
    while k < 2 {
        let hot = if k == 0 { HOT_BITS_NFC } else { HOT_BITS_NFKC };
        let [col, row] = hangul_nfc_hot_nibbles(hot);
        let mut b = 0usize;
        while b < 256 {
            let copyable = (col[b & 15] & row[b >> 4]) == 0;
            assert!(copyable == (b < 0xC0 || ((hot >> (b - 0xC0)) & 1) == 0));
            b += 1;
        }
        assert!(((hot >> (0xE1 - 0xC0)) & 1) != 0);
        k += 1;
    }
    // B. `low` without GFNI is the jamo's low byte for every `b1 in 84..=87`, `b2 in 80..=BF`.
    let mut b1 = 0x84u32;
    while b1 <= 0x87 {
        let mut b2 = 0x80u32;
        while b2 <= 0xBF {
            let low = ((b1 & 3) << 6) | (b2 & 0x3F);
            assert!(0x1000 | ((b1 & 0x3F) << 6) | (b2 & 0x3F) == 0x1100 + low);
            b2 += 1;
        }
        b1 += 1;
    }
};

/// Lanes of the 64 B window `(a, b)` moved up by `16 - K` lanes (`K = 15`: 1, `K = 14`: 2), zeros in.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn hangul_nfc_up<const K: i32>(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_alignr_epi8::<K>(a, _mm256_permute2x128_si256::<0x08>(a, a)),
        _mm256_alignr_epi8::<K>(b, _mm256_permute2x128_si256::<0x21>(a, b)),
    )
}

/// One 32-lane half of a window: (copyable incl. ASCII, valid `L`, `L` with `T`) masks and the
/// vectors (`b0` with `e0` on valid `L` lanes, `e1` and `e2` on valid `L` lanes, zero elsewhere).
///
/// # Safety
/// `q..q + 40` is readable.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn hangul_nfc_half(q: *const u8, hot: &[[u8; 16]; 2]) -> (u32, u32, u32, __m256i, __m256i, __m256i) {
    // SAFETY: the caller guarantees `q..q + 40`; the loads read `q + o .. q + o + 32` for `o <= 8`.
    let ld = |o: usize| unsafe { _mm256_loadu_si256(q.add(o).cast()) };
    let (b0, b1, b2, b3, b4, b5, b6, b7, b8) = (ld(0), ld(1), ld(2), ld(3), ld(4), ld(5), ld(6), ld(7), ld(8));
    let c3f = _mm256_set1_epi8(0x3F);
    let low = |x1: __m256i, x2: __m256i| {
        _mm256_or_si256(
            _mm256_slli_epi16::<6>(_mm256_and_si256(x1, _mm256_set1_epi8(3))),
            _mm256_and_si256(x2, c3f),
        )
    };
    // `x0 == E1 && x1 in 84..=87`
    let jamo = |x0: __m256i, x1: __m256i| {
        _mm256_and_si256(
            _mm256_cmpeq_epi8(x0, _mm256_set1_epi8(0xE1u8 as i8)),
            _mm256_cmpeq_epi8(
                _mm256_and_si256(x1, _mm256_set1_epi8(0xFCu8 as i8)),
                _mm256_set1_epi8(0x84u8 as i8),
            ),
        )
    };
    let le = |x: __m256i, n: i8| _mm256_cmpeq_epi8(_mm256_min_epu8(x, _mm256_set1_epi8(n)), x);
    let l = low(b1, b2);
    let v = _mm256_sub_epi8(low(b4, b5), _mm256_set1_epi8(0x61));
    let t = _mm256_sub_epi8(low(b7, b8), _mm256_set1_epi8(0xA7u8 as i8));
    let is_l = _mm256_and_si256(jamo(b0, b1), le(l, 0x12));
    let valid_l = _mm256_and_si256(is_l, _mm256_and_si256(jamo(b3, b4), le(v, 20)));
    let has_t = _mm256_and_si256(
        valid_l,
        _mm256_and_si256(jamo(b6, b7), le(_mm256_sub_epi8(t, _mm256_set1_epi8(1)), 26)),
    );
    let t = _mm256_and_si256(t, has_t);

    // compose `L + V (+ T)` per lane in 16 bits; non-`L` lanes compute garbage that is masked away
    let zero = _mm256_setzero_si256();
    let compose = |l: __m256i, v: __m256i, t: __m256i| {
        let lv = _mm256_add_epi16(
            _mm256_mullo_epi16(l, _mm256_set1_epi16(N_COUNT as i16)),
            _mm256_mullo_epi16(v, _mm256_set1_epi16(T_COUNT as i16)),
        );
        let cp = _mm256_add_epi16(_mm256_set1_epi16(S_BASE as u16 as i16), _mm256_add_epi16(lv, t));
        let c3f_16 = _mm256_set1_epi16(0x3F);
        (
            _mm256_srli_epi16::<12>(cp),
            _mm256_and_si256(_mm256_srli_epi16::<6>(cp), c3f_16),
            _mm256_and_si256(cp, c3f_16),
        )
    };
    let (e0l, e1l, e2l) = compose(
        _mm256_unpacklo_epi8(l, zero),
        _mm256_unpacklo_epi8(v, zero),
        _mm256_unpacklo_epi8(t, zero),
    );
    let (e0h, e1h, e2h) = compose(
        _mm256_unpackhi_epi8(l, zero),
        _mm256_unpackhi_epi8(v, zero),
        _mm256_unpackhi_epi8(t, zero),
    );
    let e0 = _mm256_or_si256(_mm256_packus_epi16(e0l, e0h), _mm256_set1_epi8(0xE0u8 as i8));
    let c80 = _mm256_set1_epi8(0x80u8 as i8);
    let e1 = _mm256_and_si256(_mm256_or_si256(_mm256_packus_epi16(e1l, e1h), c80), valid_l);
    let e2 = _mm256_and_si256(_mm256_or_si256(_mm256_packus_epi16(e2l, e2h), c80), valid_l);
    let out = _mm256_blendv_epi8(b0, e0, valid_l);

    // SAFETY: the tables are 16 B each.
    let (col, row) = unsafe {
        (
            _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())),
            _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())),
        )
    };
    let nib = _mm256_set1_epi8(0x0F);
    let hot_bits = _mm256_and_si256(
        _mm256_shuffle_epi8(col, _mm256_and_si256(b0, nib)),
        _mm256_shuffle_epi8(row, _mm256_and_si256(_mm256_srli_epi16::<4>(b0), nib)),
    );
    let copyable = _mm256_cmpeq_epi8(hot_bits, zero);
    (
        _mm256_movemask_epi8(copyable) as u32,
        _mm256_movemask_epi8(valid_l) as u32,
        _mm256_movemask_epi8(has_t) as u32,
        out,
        e1,
        e2,
    )
}

/// AVX2 Hangul `NFD -> NFC/NFKC` streaming kernel (see above), same contract as the AVX-512 one.
///
/// Entry: `*idx >= 8` is a character boundary at a Hangul `L` jamo. Emits the normalization of
/// `bytes[*idx..new]` into `dst` and leaves `*idx = new` on a safe NFC/NFKC boundary (EOF,
/// ASCII, `L`, or a retracted calm starter so no subsequent `verify_span` can rewind past `new`).
#[target_feature(enable = "avx2")]
pub(crate) fn stream_hangul_nfc_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 8 {
        return;
    }
    let hot = &HANGUL_NFC_HOT[COMPAT as usize];

    let mut d = dst.dst;
    while i + 64 <= len {
        if (dst.end as usize - d as usize) < 64 {
            dst.dst = d;
            dst.grow(64);
            d = dst.dst;
        }
        // SAFETY: `8 <= i` and `i + 64 <= len`, so both halves read `i - 8 .. i + 64` in bounds.
        let (ca, la, ta, oa, e1a, e2a) = unsafe { hangul_nfc_half(ptr.add(i - 8), hot) };
        let (cb, lb, tb, ob, e1b, e2b) = unsafe { hangul_nfc_half(ptr.add(i + 24), hot) };
        let copyable = ca as u64 | (cb as u64) << 32;
        let valid_l = la as u64 | (lb as u64) << 32;
        let has_t = ta as u64 | (tb as u64) << 32;

        // `e1`/`e2` of an `L` at lane `k` go to lanes `k + 1`/`k + 2`; their high bit is the blend mask.
        let (e1a, e1b) = hangul_nfc_up::<15>(e1a, e1b);
        let (e2a, e2b) = hangul_nfc_up::<14>(e2a, e2b);
        let oa = _mm256_blendv_epi8(_mm256_blendv_epi8(oa, e1a, e1a), e2a, e2a);
        let ob = _mm256_blendv_epi8(_mm256_blendv_epi8(ob, e1b, e1b), e2b, e2b);

        // `valid_l` bits are >= 6 apart and `has_t` bits >= 9: the multiplies never carry.
        let l_bytes = valid_l.wrapping_mul(7);
        let syl_bytes = valid_l.wrapping_mul(0x3F) | has_t.wrapping_mul(0x1C0);
        let bad = !(copyable | syl_bytes) & NFC_OWN;
        let own = if bad == 0 {
            NFC_OWN
        } else {
            NFC_OWN & ((1u64 << bad.trailing_zeros()) - 1)
        };
        let keep = ((copyable & !syl_bytes) | l_bytes) & own;

        let mut emit = |x: __m128i, half: usize, g: u32| {
            let m = ((keep >> (8 * g)) & 0xFF) as usize;
            // SAFETY: `m < 256`; 64 B of room cover 7 groups of at most 8 B plus one 8 B store.
            unsafe {
                let sh = _mm_loadl_epi64(HANGUL_NFC_PACK8[half][m].as_ptr().cast());
                _mm_storel_epi64(d.cast(), _mm_shuffle_epi8(x, sh));
                d = d.add(*HANGUL_NFC_PACK8_LEN.get_unchecked(m) as usize);
            }
        };
        let (a_lo, a_hi) = (_mm256_castsi256_si128(oa), _mm256_extracti128_si256::<1>(oa));
        let (b_lo, b_hi) = (_mm256_castsi256_si128(ob), _mm256_extracti128_si256::<1>(ob));
        emit(a_lo, 1, 1);
        emit(a_hi, 0, 2);
        emit(a_hi, 1, 3);
        emit(b_lo, 0, 4);
        emit(b_lo, 1, 5);
        emit(b_hi, 0, 6);
        emit(b_hi, 1, 7);

        // Control, not data: the clean path steps by a constant and never waits for `bad`.
        if bad != 0 {
            i += bad.trailing_zeros() as usize - 8;
            break;
        }
        i += NFC_STRIDE;
    }

    // SAFETY: `bytes[start_i..i]` was streamed into the output ending at `d` (copied and `L` bytes
    // 1:1, `V`/`T` dropped), `start_i` is an `L` character boundary and `i <= len`.
    (i, d) = unsafe { hangul_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}
