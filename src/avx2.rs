//! AVX2 backend (32-byte vectors and compress-free Hangul `NFC <-> NFD` kernels).

use alloc::borrow::Cow;
use alloc::string::String;
use core::arch::x86_64::*;

use crate::dirty::*;
use crate::portable;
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
static HANGUL_NFC_PACK8: [[[u8; 8]; 256]; 2] = hangul_nfc_pack8();
static HANGUL_NFC_PACK8_LEN: [u8; 256] = {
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
static HANGUL_NFC_HOT: [[[u8; 16]; 2]; 2] = [
    hangul_nfc_hot_nibbles(HOT_BITS_NFC),
    hangul_nfc_hot_nibbles(HOT_BITS_NFKC),
];
static LATIN_NFD_HOT: [[[u8; 16]; 2]; 2] = [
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

/// Japanese Kana `NFD -> NFC/NFKC` streaming kernel (AVX2):
/// scans 28 B blocks of ASCII, Kanji (`E4..E9`), calm `E3` (+ `EF >= B9` for NFC), and algebraic
/// `Kana + E3 82 99/9A` pairs, copying clean blocks 28 B at a time and composing dakuten/handakuten
/// in place without leaving AVX2.
///
/// # Safety
/// Caller must guarantee `AVX2`, `*idx >= 3`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_kana_nfc_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const LANES_28: u32 = (1u32 << 28) - 1;
    const LANES_29: u32 = (1u32 << 29) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    let mut d = dst.dst;
    let mut end = dst.end;

    'blocks: while i + 44 <= len {
        if (end as usize - d as usize) < 48 {
            dst.dst = d;
            dst.grow(48);
            d = dst.dst;
            end = dst.end;
        }
        let p = unsafe { ptr.add(i) };
        let v0 = unsafe { _mm256_loadu_si256(p.cast()) };
        let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
        let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };

        let e3_lead = _mm256_cmpeq_epi8(v0, b(0xE3));
        let mark_vec = _mm256_and_si256(
            e3_lead,
            _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x82)), in_range_u8(v2, 0x99, 1)),
        );
        let m_mark_all = (_mm256_movemask_epi8(mark_vec) as u32) & LANES_29;

        let mut ok = _mm256_or_si256(
            in_range_u8(v0, 0xE4, 5),
            _mm256_or_si256(calm_e3_nfc::<COMPAT>(e3_lead, v1, v2), mark_vec),
        );
        if !COMPAT {
            let ef_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), ge_u8(v1, b(0xB9)));
            ok = _mm256_or_si256(ok, ef_ok);
        }
        let bad = (_mm256_movemask_epi8(_mm256_andnot_si256(ok, ge_u8(v0, b(0xC0)))) as u32) & LANES_28;
        if bad != 0 {
            break;
        }

        if m_mark_all == 0 {
            unsafe { _mm256_storeu_si256(d.cast(), v0) };
            d = unsafe { d.add(28) };
            i += 28;
            continue;
        }

        if (m_mark_all & 7) != 0 || (m_mark_all & (m_mark_all << 3)) != 0 {
            break;
        }
        let stride = if (m_mark_all & (7u32 << 26)) != 0 {
            23 + (m_mark_all >> 26).trailing_zeros() as usize
        } else {
            28
        };
        if (m_mark_all & (3u32 << (stride - 2))) != 0 {
            break;
        }
        let mut m_mark = m_mark_all & ((1u32 << stride) - 1);
        if m_mark == 0 {
            unsafe { _mm256_storeu_si256(d.cast(), v0) };
            d = unsafe { d.add(stride) };
            i += stride;
            continue;
        }

        let mut prev = 0usize;
        while m_mark != 0 {
            let tz = m_mark.trailing_zeros() as usize;
            m_mark &= m_mark - 1;
            let base_off = tz - 3;
            if unsafe { *p.add(base_off) } != 0xE3 {
                i += prev;
                break 'blocks;
            }
            let b1 = unsafe { *p.add(base_off + 1) };
            let b2 = unsafe { *p.add(base_off + 2) };
            let a = 0x3000u32 | (((b1 & 0x3F) as u32) << 6) | (b2 & 0x3F) as u32;
            let comp = compose_kana_fast(a, unsafe { *p.add(tz + 2) });
            if comp == 0 {
                i += prev;
                break 'blocks;
            }
            let run = base_off - prev;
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
            let word = (0xE0 | (comp >> 12)) | ((0x80 | ((comp >> 6) & 63)) << 8) | ((0x80 | (comp & 63)) << 16);
            unsafe {
                (d as *mut u32).write_unaligned(word.to_le());
                d = d.add(3);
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

    (i, d) = unsafe { kana_nfc_exit_retract::<false>(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// Japanese Kana `NFC -> NFD/NFKD` streaming kernel (AVX2):
/// scans 30 B blocks of ASCII, Kanji (`E4..E9`), calm `E3` (+ `EF >= B9` for NFD), and algebraic
/// voiced Kana via 2× `vpshufb`, copying clean blocks 30 B at a time and emitting voiced Kana with
/// a single 8 B unaligned store.
///
/// # Safety
/// Caller must guarantee `AVX2` and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_kana_nfd_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const LANES_30: u32 = (1u32 << 30) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    let voiced_8b = hot_table_8b(KANA_VOICED_64);
    let han_8b = hot_table_8b(KANA_HANDAKUTEN_64);
    let blut = bit_lut();
    let mut d = dst.dst;
    let mut end = dst.end;

    while i + 46 <= len {
        if (end as usize - d as usize) < 80 {
            dst.dst = d;
            dst.grow(80);
            d = dst.dst;
            end = dst.end;
        }
        let p = unsafe { ptr.add(i) };
        let v0 = unsafe { _mm256_loadu_si256(p.cast()) };
        let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
        let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };

        let e3_lead = _mm256_cmpeq_epi8(v0, b(0xE3));
        let is_81 = _mm256_cmpeq_epi8(v1, b(0x81));
        let is_82 = _mm256_cmpeq_epi8(v1, b(0x82));
        let is_83 = _mm256_cmpeq_epi8(v1, b(0x83));
        let ge_a0 = ge_u8(v2, b(0xA0));
        let is_kana_64 = _mm256_and_si256(
            e3_lead,
            _mm256_or_si256(
                is_81,
                _mm256_or_si256(_mm256_and_si256(is_82, ge_a0), _mm256_andnot_si256(ge_a0, is_83)),
            ),
        );
        let flip = _mm256_slli_epi16(_mm256_and_si256(v1, b(2)), 4);
        let h = _mm256_and_si256(_mm256_xor_si256(v2, flip), b(0x3F));
        let bidx = _mm256_and_si256(_mm256_srli_epi16(h, 3), b(7));
        let bmsk = _mm256_shuffle_epi8(blut, _mm256_and_si256(h, b(7)));
        let voiced_nz = _mm256_and_si256(_mm256_shuffle_epi8(voiced_8b, bidx), bmsk);
        let voiced_vec = _mm256_andnot_si256(_mm256_cmpeq_epi8(voiced_nz, _mm256_setzero_si256()), is_kana_64);

        let mut ok = _mm256_or_si256(
            in_range_u8(v0, 0xE4, 5),
            _mm256_or_si256(calm_e3_nfd::<COMPAT>(e3_lead, v1, v2), voiced_vec),
        );
        if !COMPAT {
            let ef_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), ge_u8(v1, b(0xB9)));
            ok = _mm256_or_si256(ok, ef_ok);
        }
        let bad = (_mm256_movemask_epi8(_mm256_andnot_si256(ok, ge_u8(v0, b(0xC0)))) as u32) & LANES_30;
        if bad != 0 {
            break;
        }

        let mut voiced = (_mm256_movemask_epi8(voiced_vec) as u32) & LANES_30;
        let stride = if (voiced & (3u32 << 28)) != 0 {
            28 + (voiced >> 28).trailing_zeros() as usize
        } else {
            30
        };
        voiced &= (1u32 << stride) - 1;

        if voiced == 0 {
            unsafe { _mm256_storeu_si256(d.cast(), v0) };
            d = unsafe { d.add(stride) };
            i += stride;
            continue;
        }

        let han_nz = _mm256_and_si256(_mm256_shuffle_epi8(han_8b, bidx), bmsk);
        let han = _mm256_movemask_epi8(_mm256_andnot_si256(
            _mm256_cmpeq_epi8(han_nz, _mm256_setzero_si256()),
            is_kana_64,
        )) as u32;

        let mut prev = 0usize;
        let mut vm = voiced;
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

    (i, d) = unsafe { kana_nfd_exit_retract::<false>(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// Latin (`C3..C5` = `U+00C0..=U+017F`) `NFC -> NFD/NFKD` streaming kernel (AVX2):
/// validates 30 B blocks of ASCII, calm chars, and `C3..C5` via nibble LUT, then drains
/// decomposable `C3..C5` leads with 1× `LATIN_NFD_UTF8` load + 16 B unaligned copy + 1× `u32` store.
///
/// # Safety
/// Caller must guarantee `AVX2` and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_latin_nfd_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const OWN_30: u32 = (1u32 << 30) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    let hot = &LATIN_NFD_HOT[COMPAT as usize];
    let col = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())) };
    let row = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())) };
    let c0f = b(0x0F);
    let c_c3 = b(0xC3);
    let c_c4 = b(0xC4);
    let c_fe = b(0xFE);
    let zero = _mm256_setzero_si256();
    let mut d = dst.dst;
    let mut end = dst.end;

    'blocks: while i + 46 <= len {
        if (end as usize - d as usize) < 96 {
            dst.dst = d;
            dst.grow(96);
            d = dst.dst;
            end = dst.end;
        }
        let p = unsafe { ptr.add(i) };
        let v0 = unsafe { _mm256_loadu_si256(p.cast()) };
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v0), c0f);
        let copy_vec = _mm256_cmpeq_epi8(
            _mm256_and_si256(
                _mm256_shuffle_epi8(col, _mm256_and_si256(v0, c0f)),
                _mm256_shuffle_epi8(row, hi),
            ),
            zero,
        );
        let lat_vec = _mm256_or_si256(
            _mm256_cmpeq_epi8(v0, c_c3),
            _mm256_cmpeq_epi8(_mm256_and_si256(v0, c_fe), c_c4),
        );
        let copyable = _mm256_movemask_epi8(copy_vec) as u32;
        let lat_mask = _mm256_movemask_epi8(lat_vec) as u32;
        let bad = !(copyable | lat_mask) & OWN_30;
        let mut stride = if bad == 0 { 30 } else { bad.trailing_zeros() as usize };
        if stride > 0 && ((lat_mask >> (stride - 1)) & 1) != 0 {
            stride -= 1;
        }
        if stride == 0 {
            break;
        }
        let mut m = lat_mask & ((1u32 << stride) - 1);
        if m == 0 {
            unsafe { _mm256_storeu_si256(d.cast(), v0) };
            d = unsafe { d.add(stride) };
            i += stride;
            if bad != 0 {
                break;
            }
            continue;
        }

        let mut prev = 0usize;
        while m != 0 {
            let off = m.trailing_zeros() as usize;
            m &= m - 1;
            let b0 = unsafe { *p.add(off) };
            let b1 = unsafe { *p.add(off + 1) };
            let word = LATIN_NFD_UTF8[(((b0 - 0xC3) as usize) << 6) | (b1 & 63) as usize];
            if word == 0 || (!COMPAT && word == 1) {
                continue;
            }
            let run = off - prev;
            if run != 0 {
                unsafe {
                    (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                    if run > 16 {
                        (d.add(16) as *mut [u8; 16])
                            .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                    }
                    d = d.add(run);
                }
            }
            if COMPAT && word == 1 {
                i += off;
                break 'blocks;
            }
            unsafe {
                (d as *mut u32).write_unaligned(word.to_le());
                d = d.add(3);
            }
            prev = off + 2;
        }
        let rem = stride - prev;
        if rem != 0 {
            unsafe {
                (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                if rem > 16 {
                    (d.add(16) as *mut [u8; 16])
                        .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                }
                d = d.add(rem);
            }
        }
        i += stride;
        if bad != 0 {
            break;
        }
    }

    (i, d) = unsafe { latin_nfd_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// Latin (`ASCII 40..7F + CC 80..BF -> 2B UTF-8`) `NFD -> NFC/NFKC` streaming kernel (AVX2):
/// validates 28 B blocks of ASCII, calm chars, and isolated `CC` marks via nibble LUT, then drains
/// `CC` hits with 1× `ASCII_MARK_UTF8` load + 16 B unaligned copy + 1× `u16` store.
///
/// # Safety
/// Caller must guarantee `AVX2`, `*idx >= 1`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_latin_nfc_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const OWN_28: u32 = (1u32 << 28) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 1 || i >= len || unsafe { *ptr.add(i) } == 0xCC {
        return;
    }

    let hot = &HANGUL_NFC_HOT[COMPAT as usize];
    let col = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())) };
    let row = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())) };
    let c0f = b(0x0F);
    let c_cc = b(0xCC);
    let c_c0 = b(0xC0);
    let c_40 = b(0x40);
    let zero = _mm256_setzero_si256();
    let mut d = dst.dst;
    let mut end = dst.end;

    'blocks: while i + 44 <= len {
        if (end as usize - d as usize) < 64 {
            dst.dst = d;
            dst.grow(64);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `1 <= i` and `i + 44 <= len`, so `i-1..i+44` are all in bounds.
        let p = unsafe { ptr.add(i) };
        let pm1 = unsafe { _mm256_loadu_si256(p.sub(1).cast()) };
        let v = unsafe { _mm256_loadu_si256(p.cast()) };
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), c0f);
        let copy_vec = _mm256_cmpeq_epi8(
            _mm256_and_si256(
                _mm256_shuffle_epi8(col, _mm256_and_si256(v, c0f)),
                _mm256_shuffle_epi8(row, hi),
            ),
            zero,
        );
        let copyable = _mm256_movemask_epi8(copy_vec) as u32;
        let is_cc = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, c_cc)) as u32;
        let prev_40_7f = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(pm1, c_c0), c_40)) as u32;
        let bad_all = !(copyable | is_cc);
        let bad_cc = is_cc & (!prev_40_7f | (is_cc << 2) | (is_cc >> 2) | (bad_all >> 2));
        let bad = (bad_all | bad_cc | (bad_cc >> 1)) & OWN_28;
        let mut stride = if bad == 0 {
            if ((is_cc >> 28) & 1) != 0 {
                27
            } else if ((is_cc >> 27) & 1) != 0 {
                26
            } else {
                28
            }
        } else {
            bad.trailing_zeros() as usize
        };
        // Never allow lane 0 to be `CC` (its base was before this block) or cut an `a + CC + b2` triple.
        if (is_cc & 1) != 0 {
            break;
        }
        if stride > 0 && ((is_cc >> stride) & 1) != 0 {
            stride -= 1;
        }
        if stride >= 2 && ((is_cc >> (stride - 1)) & 1) != 0 {
            stride -= 2;
        }
        if stride == 0 {
            break;
        }

        let mut m = (is_cc & !bad_cc) & ((1u32 << stride) - 1);
        if m == 0 {
            unsafe { _mm256_storeu_si256(d.cast(), v) };
            d = unsafe { d.add(stride) };
            i += stride;
            if bad != 0 {
                break;
            }
            continue;
        }

        let mut prev = 0usize;
        while m != 0 {
            let off = m.trailing_zeros() as usize;
            m &= m - 1;
            let a = unsafe { *p.add(off - 1) };
            let b2 = unsafe { *p.add(off + 1) };
            let u = ASCII_MARK_UTF8[(((b2 & 63) as usize) << 6) | (a & 63) as usize];
            if u == 0 {
                continue;
            }
            let base_off = off - 1;
            let run = base_off - prev;
            if run != 0 {
                unsafe {
                    (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                    if run > 16 {
                        (d.add(16) as *mut [u8; 16])
                            .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                    }
                    d = d.add(run);
                }
            }
            if u == 0xFFFF {
                i += base_off;
                break 'blocks;
            }
            unsafe {
                (d as *mut u16).write_unaligned(u.to_le());
                d = d.add(2);
            }
            prev = off + 2;
        }
        let rem = stride - prev;
        if rem != 0 {
            unsafe {
                (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                if rem > 16 {
                    (d.add(16) as *mut [u8; 16])
                        .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                }
                d = d.add(rem);
            }
        }
        i += stride;
        if bad != 0 {
            break;
        }
    }

    (i, d) = unsafe { latin_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn b(x: u8) -> __m256i {
    _mm256_set1_epi8(x as i8)
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn ge_u8(a: __m256i, x: __m256i) -> __m256i {
    _mm256_cmpeq_epi8(_mm256_max_epu8(a, x), a)
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn le_u8(a: __m256i, x: __m256i) -> __m256i {
    _mm256_cmpeq_epi8(_mm256_min_epu8(a, x), a)
}

// Compile-time proof that signed bias-shift range tests (`in_range_u8`, `out_range_u8`) match
// unsigned `(a - lo) <= len` and `(a - lo) > len` for every `d = a.wrapping_sub(lo)` in `0..=255`
// and every `len <= 127` (2 instructions: `vpaddb + vpcmpgtb` instead of 3–4).
const _: () = {
    let mut len = 0u8;
    while len <= 127 {
        let in_bound = 0x81u8.wrapping_add(len) as i8;
        let out_bound = 0x80u8.wrapping_add(len) as i8;
        let mut d = 0u32;
        while d < 256 {
            let y = (d as u8).wrapping_add(0x80) as i8;
            assert!((in_bound > y) == (d <= len as u32));
            assert!((y > out_bound) == (d > len as u32));
            d += 1;
        }
        len += 1;
    }
    // Proof that for UTF-8 lead bytes `b in 0xC0..=0xFF`, bit 7 of `b << 2` is 1 iff `b >= 0xE0`.
    let mut lead = 0xC0u32;
    while lead <= 0xFF {
        assert!((((lead as u8).wrapping_shl(2) & 0x80) != 0) == (lead >= 0xE0));
        lead += 1;
    }
};

/// True (`0xFF` lane) iff `a.wrapping_sub(lo) <= len`. Uses 2 instructions (`vpaddb + vpcmpgtb`)
/// for `len <= 127` (all callers in this module).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn in_range_u8(a: __m256i, lo: u8, len: u8) -> __m256i {
    if len <= 127 {
        let y = _mm256_add_epi8(a, b(0x80u8.wrapping_sub(lo)));
        _mm256_cmpgt_epi8(b(0x81u8.wrapping_add(len)), y)
    } else {
        le_u8(_mm256_sub_epi8(a, b(lo)), b(len))
    }
}

/// True (`0xFF` lane) iff `a.wrapping_sub(lo) > len`. Uses 2 instructions (`vpaddb + vpcmpgtb`)
/// for `len <= 127` (instead of 4 instructions via `in_range_u8` + `andnot`).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn out_range_u8(a: __m256i, lo: u8, len: u8) -> __m256i {
    if len <= 127 {
        let y = _mm256_add_epi8(a, b(0x80u8.wrapping_sub(lo)));
        _mm256_cmpgt_epi8(y, b(0x80u8.wrapping_add(len)))
    } else {
        _mm256_andnot_si256(in_range_u8(a, lo, len), b(0xFF))
    }
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn hot_table_8b(bits: u64) -> __m256i {
    _mm256_setr_epi64x(bits as i64, 0, bits as i64, 0)
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn bit_lut() -> __m256i {
    _mm256_setr_epi64x(0x8040_2010_0804_0201u64 as i64, 0, 0x8040_2010_0804_0201u64 as i64, 0)
}

/// Stage-1 64-bit `hot_lead` lookup via 2× `vpshufb` (nonzero only in hot UTF-8 lead lanes).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn hot_lead_vec(v0: __m256i, c0: __m256i, hot_8b: __m256i, blut: __m256i) -> __m256i {
    let is_lead = ge_u8(v0, c0);
    let bidx = _mm256_and_si256(_mm256_srli_epi16(v0, 3), b(7));
    let bval = _mm256_shuffle_epi8(hot_8b, bidx);
    let bmsk = _mm256_shuffle_epi8(blut, _mm256_and_si256(v0, b(7)));
    _mm256_and_si256(_mm256_and_si256(bval, bmsk), is_lead)
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn nonzero_mask(v: __m256i) -> u32 {
    (!_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256()))) as u32
}

#[derive(Copy, Clone)]
struct Stage2Hit32 {
    raw: u32,
    long: u32,
    v0: __m256i,
    v1: __m256i,
    v2: __m256i,
}

impl Stage2Hit32 {
    #[inline(always)]
    fn empty(v0: __m256i) -> Self {
        Self {
            raw: 0,
            long: 0,
            v0,
            v1: v0,
            v2: v0,
        }
    }
}

/// Shared Emoji (`F0 9F`, `EF B8`) & English (`E2 80`) calm-lane mask for both NFC/NFKC and NFD/NFKD.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn calm_emoji_e2_ef_f0<const COMPAT: bool>(v0: __m256i, v1: __m256i, v2: __m256i) -> __m256i {
    let f0_ok = if COMPAT {
        let f0_9f = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xF0)), _mm256_cmpeq_epi8(v1, b(0x9F)));
        let bad = _mm256_or_si256(in_range_u8(v2, 0x84, 5), _mm256_cmpeq_epi8(v2, b(0xAF)));
        _mm256_andnot_si256(bad, f0_9f)
    } else {
        _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xF0)), _mm256_cmpeq_epi8(v1, b(0x9F)))
    };
    let ef_ok = if COMPAT {
        let lt_a4 = _mm256_andnot_si256(ge_u8(v1, b(0xA4)), b(0xFF));
        let vs = _mm256_and_si256(
            _mm256_cmpeq_epi8(v1, b(0xB8)),
            _mm256_andnot_si256(ge_u8(v2, b(0x90)), b(0xFF)),
        );
        _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), _mm256_or_si256(lt_a4, vs))
    } else {
        let ge_b9 = ge_u8(v1, b(0xB9));
        let vs = _mm256_and_si256(
            _mm256_cmpeq_epi8(v1, b(0xB8)),
            _mm256_andnot_si256(ge_u8(v2, b(0xA0)), b(0xFF)),
        );
        _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), _mm256_or_si256(ge_b9, vs))
    };
    let e2_80 = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xE2)), _mm256_cmpeq_epi8(v1, b(0x80)));
    let e2_ok = if COMPAT {
        let ok = _mm256_or_si256(
            in_range_u8(v2, 0x8B, 5),
            _mm256_or_si256(in_range_u8(v2, 0x92, 4), in_range_u8(v2, 0x98, 11)),
        );
        _mm256_and_si256(e2_80, ok)
    } else {
        _mm256_and_si256(e2_80, out_range_u8(v2, 0x80, 1))
    };
    _mm256_or_si256(f0_ok, _mm256_or_si256(ef_ok, e2_ok))
}

/// Shared Arabic (`D8/D9`) NFC/NFKC calm-lane mask.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn calm_ar_nfc<const COMPAT: bool>(v0: __m256i, v1: __m256i) -> __m256i {
    let d8_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xD8)), out_range_u8(v1, 0x90, 10));
    let d9_calm = if COMPAT {
        _mm256_or_si256(
            _mm256_andnot_si256(ge_u8(v1, b(0x8B)), b(0xFF)),
            in_range_u8(v1, 0xA0, 15),
        )
    } else {
        _mm256_or_si256(out_range_u8(v1, 0x8B, 37), in_range_u8(v1, 0xA0, 15))
    };
    _mm256_or_si256(d8_ok, _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xD9)), d9_calm))
}

/// Shared Japanese (`E3`) NFC/NFKC calm-lane mask (given `e3_lead = cmpeq(v0, 0xE3)`).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn calm_e3_nfc<const COMPAT: bool>(e3_lead: __m256i, v1: __m256i, v2: __m256i) -> __m256i {
    if COMPAT {
        let p80 = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x80)), in_range_u8(v2, 0x81, 0x28));
        let p81 = _mm256_cmpeq_epi8(v1, b(0x81));
        let p82 = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x82)), out_range_u8(v2, 0x99, 6));
        let p83 = _mm256_andnot_si256(_mm256_cmpeq_epi8(v2, b(0xBF)), _mm256_cmpeq_epi8(v1, b(0x83)));
        let p90 = ge_u8(v1, b(0x90));
        _mm256_and_si256(
            e3_lead,
            _mm256_or_si256(
                p80,
                _mm256_or_si256(p81, _mm256_or_si256(p82, _mm256_or_si256(p83, p90))),
            ),
        )
    } else {
        let bad80 = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x80)), in_range_u8(v2, 0xAA, 5));
        let bad82 = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x82)), in_range_u8(v2, 0x99, 1));
        _mm256_andnot_si256(_mm256_or_si256(bad80, bad82), e3_lead)
    }
}

/// Shared Latin NFKC (`C4`/`C5`) calm-lane mask.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn calm_c4_c5_nfkc(v0: __m256i, v1: __m256i) -> __m256i {
    let c4_ok = _mm256_and_si256(
        _mm256_cmpeq_epi8(v0, b(0xC4)),
        _mm256_andnot_si256(ge_u8(v1, b(0xB2)), b(0xFF)),
    );
    let c5_bad = _mm256_or_si256(
        _mm256_cmpeq_epi8(v1, b(0x80)),
        _mm256_or_si256(_mm256_cmpeq_epi8(v1, b(0x89)), _mm256_cmpeq_epi8(v1, b(0xBF))),
    );
    let c5_ok = _mm256_andnot_si256(c5_bad, _mm256_cmpeq_epi8(v0, b(0xC5)));
    _mm256_or_si256(c4_ok, c5_ok)
}

/// Stage-2 AVX2 calm filter for NFC (`COMPAT == false`) and NFKC (`COMPAT == true`).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn stage2_nfc_32<const COMPAT: bool>(v0: __m256i, p: *const u8, hot_mask: u32) -> Stage2Hit32 {
    // SAFETY: caller guarantees `p + 34 <= bytes.as_ptr() + bytes.len()`.
    let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
    // For lead bytes `0xC0..=0xFF` selected by `hot_mask`, bit 5 distinguishes `>= 0xE0`.
    let long = (_mm256_movemask_epi8(_mm256_slli_epi16::<2>(v0)) as u32) & hot_mask;
    let mut calm_mask = 0u32;

    if (hot_mask & !long) != 0 {
        let mut c2 = calm_ar_nfc::<COMPAT>(v0, v1);
        if COMPAT {
            let c2_lead = _mm256_cmpeq_epi8(v0, b(0xC2));
            let c2_ok = _mm256_or_si256(
                _mm256_andnot_si256(ge_u8(v1, b(0xA0)), b(0xFF)),
                _mm256_or_si256(_mm256_cmpeq_epi8(v1, b(0xAB)), _mm256_cmpeq_epi8(v1, b(0xBB))),
            );
            c2 = _mm256_or_si256(
                c2,
                _mm256_or_si256(_mm256_and_si256(c2_lead, c2_ok), calm_c4_c5_nfkc(v0, v1)),
            );
        }
        calm_mask |= _mm256_movemask_epi8(c2) as u32;
        if long == 0 {
            return Stage2Hit32 {
                raw: hot_mask & !calm_mask,
                long: 0,
                v0,
                v1,
                v2: v0,
            };
        }
    }

    let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };

    // Fast Indic / Thai (`E0`) branch: if all 3/4-byte hot leads are `E0`, skip `EA/F0/EF/E2/E3`.
    let e0_lead = _mm256_cmpeq_epi8(v0, b(0xE0));
    let e0_mask = (_mm256_movemask_epi8(e0_lead) as u32) & long;
    let mut c3 = _mm256_setzero_si256();
    if e0_mask != 0 {
        let hi_a4 = _mm256_andnot_si256(_mm256_cmpeq_epi8(v2, b(0xBC)), _mm256_cmpeq_epi8(v1, b(0xA4)));
        let hi_a5 = _mm256_andnot_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0x8D)), in_range_u8(v2, 0x91, 14)),
            _mm256_cmpeq_epi8(v1, b(0xA5)),
        );
        let ta_ae = _mm256_andnot_si256(_mm256_cmpeq_epi8(v2, b(0xBE)), _mm256_cmpeq_epi8(v1, b(0xAE)));
        let ta_af = _mm256_andnot_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0x8D)), _mm256_cmpeq_epi8(v2, b(0x97))),
            _mm256_cmpeq_epi8(v1, b(0xAF)),
        );
        let th_b8_bad = if COMPAT {
            _mm256_or_si256(in_range_u8(v2, 0xB8, 2), _mm256_cmpeq_epi8(v2, b(0xB3)))
        } else {
            in_range_u8(v2, 0xB8, 2)
        };
        let th_b8 = _mm256_andnot_si256(th_b8_bad, _mm256_cmpeq_epi8(v1, b(0xB8)));
        let th_b9 = _mm256_andnot_si256(in_range_u8(v2, 0x88, 3), _mm256_cmpeq_epi8(v1, b(0xB9)));
        c3 = _mm256_and_si256(
            e0_lead,
            _mm256_or_si256(
                _mm256_or_si256(hi_a4, hi_a5),
                _mm256_or_si256(_mm256_or_si256(ta_ae, ta_af), _mm256_or_si256(th_b8, th_b9)),
            ),
        );
        if e0_mask == long {
            calm_mask |= _mm256_movemask_epi8(c3) as u32;
            return Stage2Hit32 {
                raw: hot_mask & !calm_mask,
                long,
                v0,
                v1,
                v2,
            };
        }
    }

    c3 = _mm256_or_si256(c3, _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEA)), ge_u8(v1, b(0xB0))));
    c3 = _mm256_or_si256(c3, calm_emoji_e2_ef_f0::<COMPAT>(v0, v1, v2));

    let e3_lead = _mm256_cmpeq_epi8(v0, b(0xE3));
    if (_mm256_movemask_epi8(e3_lead) as u32 & long) != 0 {
        c3 = _mm256_or_si256(c3, calm_e3_nfc::<COMPAT>(e3_lead, v1, v2));
    }

    calm_mask |= _mm256_movemask_epi8(c3) as u32;
    Stage2Hit32 {
        raw: hot_mask & !calm_mask,
        long,
        v0,
        v1,
        v2,
    }
}

/// Shared Japanese (`E3`) NFD/NFKD calm-lane mask (given `e3_lead = cmpeq(v0, 0xE3)`):
/// clears `E3 80 80/81..A9`, `E3 >= 90`, all unvoiced Hiragana & Katakana via 2× `vpshufb` on
/// `KANA_VOICED_64`, and the calm tails `E3 82 80..98 != 94` and `E3 83 A0..BD != {B4, B7..BA}`.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn calm_e3_nfd<const COMPAT: bool>(e3_lead: __m256i, v1: __m256i, v2: __m256i) -> __m256i {
    let p80 = _mm256_and_si256(
        _mm256_cmpeq_epi8(v1, b(0x80)),
        if COMPAT {
            in_range_u8(v2, 0x81, 0x28)
        } else {
            in_range_u8(v2, 0x80, 0x29)
        },
    );
    let p90 = ge_u8(v1, b(0x90));
    let is_81 = _mm256_cmpeq_epi8(v1, b(0x81));
    let is_82 = _mm256_cmpeq_epi8(v1, b(0x82));
    let is_83 = _mm256_cmpeq_epi8(v1, b(0x83));
    let ge_a0 = ge_u8(v2, b(0xA0));
    let is_kana_64 = _mm256_or_si256(
        is_81,
        _mm256_or_si256(_mm256_and_si256(is_82, ge_a0), _mm256_andnot_si256(ge_a0, is_83)),
    );
    let flip = _mm256_slli_epi16(_mm256_and_si256(v1, b(2)), 4);
    let h = _mm256_and_si256(_mm256_xor_si256(v2, flip), b(0x3F));
    let bval = _mm256_shuffle_epi8(
        hot_table_8b(KANA_VOICED_64),
        _mm256_and_si256(_mm256_srli_epi16(h, 3), b(7)),
    );
    let bmsk = _mm256_shuffle_epi8(bit_lut(), _mm256_and_si256(h, b(7)));
    let unvoiced = _mm256_cmpeq_epi8(_mm256_and_si256(bval, bmsk), _mm256_setzero_si256());
    let kana_64_ok = _mm256_and_si256(is_kana_64, unvoiced);
    let p82_tail = _mm256_and_si256(
        is_82,
        _mm256_andnot_si256(_mm256_cmpeq_epi8(v2, b(0x94)), in_range_u8(v2, 0x80, 0x18)),
    );
    let p83_bad = _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0xB4)), in_range_u8(v2, 0xB7, 3));
    let p83_tail = _mm256_and_si256(is_83, _mm256_andnot_si256(p83_bad, in_range_u8(v2, 0xA0, 0x1D)));
    _mm256_and_si256(
        e3_lead,
        _mm256_or_si256(
            _mm256_or_si256(p80, p90),
            _mm256_or_si256(kana_64_ok, _mm256_or_si256(p82_tail, p83_tail)),
        ),
    )
}

/// Stage-2 AVX2 calm filter for NFD (`COMPAT == false`) and NFKD (`COMPAT == true`).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn stage2_nfd_32<const COMPAT: bool>(v0: __m256i, p: *const u8, hot_mask: u32) -> Stage2Hit32 {
    // SAFETY: caller guarantees `p + 34 <= bytes.as_ptr() + bytes.len()`.
    let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
    // For lead bytes `0xC0..=0xFF` selected by `hot_mask`, bit 5 distinguishes `>= 0xE0`.
    let long = (_mm256_movemask_epi8(_mm256_slli_epi16::<2>(v0)) as u32) & hot_mask;
    let mut calm_mask = 0u32;

    if (hot_mask & !long) != 0 {
        let d0_ok = _mm256_and_si256(
            _mm256_cmpeq_epi8(v0, b(0xD0)),
            _mm256_andnot_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(v1, b(0xDF)), b(0x99)),
                ge_u8(v1, b(0x90)),
            ),
        );
        let d1_ok = _mm256_and_si256(
            _mm256_cmpeq_epi8(v0, b(0xD1)),
            _mm256_andnot_si256(ge_u8(v1, b(0x90)), b(0xFF)),
        );
        let d8_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xD8)), ge_u8(v1, b(0xA7)));
        let d9_ok = _mm256_and_si256(
            _mm256_cmpeq_epi8(v0, b(0xD9)),
            _mm256_andnot_si256(ge_u8(v1, b(0x8B)), b(0xFF)),
        );
        let mut c2 = _mm256_or_si256(_mm256_or_si256(d0_ok, d1_ok), _mm256_or_si256(d8_ok, d9_ok));
        if COMPAT {
            let c2_ok = _mm256_and_si256(
                _mm256_cmpeq_epi8(v0, b(0xC2)),
                _mm256_or_si256(
                    _mm256_andnot_si256(ge_u8(v1, b(0xA0)), b(0xFF)),
                    _mm256_or_si256(_mm256_cmpeq_epi8(v1, b(0xAB)), _mm256_cmpeq_epi8(v1, b(0xBB))),
                ),
            );
            c2 = _mm256_or_si256(c2, c2_ok);
        }
        calm_mask |= _mm256_movemask_epi8(c2) as u32;
        if long == 0 {
            return Stage2Hit32 {
                raw: hot_mask & !calm_mask,
                long: 0,
                v0,
                v1,
                v2: v0,
            };
        }
    }

    let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };

    // Fast Indic / Thai (`E0`) branch: if all 3/4-byte hot leads are `E0`, skip `E1/F0/EF/E2/E3`.
    let e0_lead = _mm256_cmpeq_epi8(v0, b(0xE0));
    let e0_mask = (_mm256_movemask_epi8(e0_lead) as u32) & long;
    let mut c3 = _mm256_setzero_si256();
    if e0_mask != 0 {
        let hi_a4_bad = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0xA9)), _mm256_cmpeq_epi8(v2, b(0xB1))),
            _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0xB4)), _mm256_cmpeq_epi8(v2, b(0xBC))),
        );
        let hi_a4 = _mm256_andnot_si256(hi_a4_bad, _mm256_cmpeq_epi8(v1, b(0xA4)));
        let hi_a5 = _mm256_andnot_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0x8D)), in_range_u8(v2, 0x91, 14)),
            _mm256_cmpeq_epi8(v1, b(0xA5)),
        );
        let ta_ae = _mm256_andnot_si256(_mm256_cmpeq_epi8(v2, b(0x94)), _mm256_cmpeq_epi8(v1, b(0xAE)));
        let ta_af = _mm256_andnot_si256(in_range_u8(v2, 0x8A, 3), _mm256_cmpeq_epi8(v1, b(0xAF)));
        let th_b8_bad = if COMPAT {
            _mm256_or_si256(in_range_u8(v2, 0xB8, 2), _mm256_cmpeq_epi8(v2, b(0xB3)))
        } else {
            in_range_u8(v2, 0xB8, 2)
        };
        let th_b8 = _mm256_andnot_si256(th_b8_bad, _mm256_cmpeq_epi8(v1, b(0xB8)));
        let th_b9 = _mm256_andnot_si256(in_range_u8(v2, 0x88, 3), _mm256_cmpeq_epi8(v1, b(0xB9)));
        c3 = _mm256_and_si256(
            e0_lead,
            _mm256_or_si256(
                _mm256_or_si256(hi_a4, hi_a5),
                _mm256_or_si256(_mm256_or_si256(ta_ae, ta_af), _mm256_or_si256(th_b8, th_b9)),
            ),
        );
        if e0_mask == long {
            calm_mask |= _mm256_movemask_epi8(c3) as u32;
            return Stage2Hit32 {
                raw: hot_mask & !calm_mask,
                long,
                v0,
                v1,
                v2,
            };
        }
    }

    // Hangul Jamo `E1 84..87` (`U+1100..11FF`) are 100% NFD-calm & NFKD-calm!
    c3 = _mm256_or_si256(
        c3,
        _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xE1)), in_range_u8(v1, 0x84, 3)),
    );
    let e3_lead = _mm256_cmpeq_epi8(v0, b(0xE3));
    let e3_ok = if (_mm256_movemask_epi8(e3_lead) as u32 & long) != 0 {
        calm_e3_nfd::<COMPAT>(e3_lead, v1, v2)
    } else {
        _mm256_setzero_si256()
    };
    c3 = _mm256_or_si256(c3, _mm256_or_si256(calm_emoji_e2_ef_f0::<COMPAT>(v0, v1, v2), e3_ok));

    calm_mask |= _mm256_movemask_epi8(c3) as u32;
    Stage2Hit32 {
        raw: hot_mask & !calm_mask,
        long,
        v0,
        v1,
        v2,
    }
}

/// 32-byte AVX2 port of `filter_safe_e0_hits` (Tamil `0BCD`/`0BBE`, Devanagari `094D`/`093C`,
/// Thai isolated & 2-mark clusters `0E38..0E3A` + `0E48..0E4B`).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn filter_safe_e0_hits_avx2(ptr: *const u8, base: usize, h: &Stage2Hit32, prev_raw: u32, next_raw: u32) -> u32 {
    let hit = h.raw;
    if base < 3 {
        return hit;
    }
    let e0_hit = hit & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(h.v0, b(0xE0))) as u32);
    if e0_hit == 0 {
        return hit;
    }

    // SAFETY: `base >= 3` and `base + 32 <= bytes.len()`.
    let (pm3, pm2, pm1) = unsafe {
        let p = ptr.add(base);
        (
            _mm256_loadu_si256(p.sub(3).cast()),
            _mm256_loadu_si256(p.sub(2).cast()),
            _mm256_loadu_si256(p.sub(1).cast()),
        )
    };

    let prev_adj = (hit << 2) | (hit << 3) | (hit << 4) | (prev_raw >> 30) | (prev_raw >> 29) | (prev_raw >> 28);
    let next_adj = (hit >> 3) | (next_raw << 29);
    let start_ok = e0_hit & !prev_adj;
    let iso = start_ok & !next_adj;

    let prev_ascii = start_ok & (!(_mm256_movemask_epi8(pm1) as u32));
    let prev_e0 = start_ok & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(pm3, b(0xE0))) as u32);
    let mut rem_e0 = e0_hit;

    // 1. Tamil `0BCD` (`E0 AF 8D`) & `0BBE` (`E0 AE BE`) after inert `E0 AE 95..=BD` or ASCII.
    let ta_mark = iso
        & (_mm256_movemask_epi8(_mm256_or_si256(
            _mm256_and_si256(_mm256_cmpeq_epi8(h.v1, b(0xAF)), _mm256_cmpeq_epi8(h.v2, b(0x8D))),
            _mm256_and_si256(_mm256_cmpeq_epi8(h.v1, b(0xAE)), _mm256_cmpeq_epi8(h.v2, b(0xBE))),
        )) as u32);
    if ta_mark != 0 {
        let prev_ta = prev_e0
            & ta_mark
            & (_mm256_movemask_epi8(_mm256_and_si256(
                _mm256_cmpeq_epi8(pm2, b(0xAE)),
                in_range_u8(pm1, 0x95, 0xBD - 0x95),
            )) as u32);
        rem_e0 &= !(ta_mark & (prev_ascii | prev_ta));
        if rem_e0 == 0 {
            return hit & !e0_hit;
        }
    }

    // 2. Devanagari virama `094D` (`E0 A5 8D`) & nukta `093C` (`E0 A4 BC`).
    let hi_v = iso
        & rem_e0
        & (_mm256_movemask_epi8(_mm256_and_si256(
            _mm256_cmpeq_epi8(h.v1, b(0xA5)),
            _mm256_cmpeq_epi8(h.v2, b(0x8D)),
        )) as u32);
    let hi_n = iso
        & rem_e0
        & (_mm256_movemask_epi8(_mm256_and_si256(
            _mm256_cmpeq_epi8(h.v1, b(0xA4)),
            _mm256_cmpeq_epi8(h.v2, b(0xBC)),
        )) as u32);
    let hi_any = hi_v | hi_n;
    if hi_any != 0 {
        let pa4 = prev_e0 & hi_any & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(pm2, b(0xA4))) as u32);
        let bad_d = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(pm1, b(0xA9)), _mm256_cmpeq_epi8(pm1, b(0xB1))),
            _mm256_or_si256(_mm256_cmpeq_epi8(pm1, b(0xB4)), _mm256_cmpeq_epi8(pm1, b(0xBC))),
        );
        let bad_d_m = pa4 & (_mm256_movemask_epi8(bad_d) as u32);
        let ok_v = hi_v & (prev_ascii | (pa4 & !bad_d_m));
        let ok_n = if hi_n != 0 {
            let bad_c = _mm256_or_si256(
                _mm256_cmpeq_epi8(pm1, b(0xA8)),
                _mm256_or_si256(_mm256_cmpeq_epi8(pm1, b(0xB0)), _mm256_cmpeq_epi8(pm1, b(0xB3))),
            );
            let bad_c_m = bad_d_m | (pa4 & (_mm256_movemask_epi8(bad_c) as u32));
            hi_n & (prev_ascii | (pa4 & !bad_c_m))
        } else {
            0
        };
        rem_e0 &= !(ok_v | ok_n);
        if rem_e0 == 0 {
            return hit & !e0_hit;
        }
    }

    // 3. Thai marks `0E38..0E3A` (`E0 B8 B8..BA`) and `0E48..0E4B` (`E0 B9 88..8B`).
    let th_lo = rem_e0
        & (_mm256_movemask_epi8(_mm256_and_si256(
            _mm256_cmpeq_epi8(h.v1, b(0xB8)),
            in_range_u8(h.v2, 0xB8, 2),
        )) as u32);
    let th_hi = rem_e0
        & (_mm256_movemask_epi8(_mm256_and_si256(
            _mm256_cmpeq_epi8(h.v1, b(0xB9)),
            in_range_u8(h.v2, 0x88, 3),
        )) as u32);
    if (th_lo | th_hi) != 0 {
        let prev_th = prev_ascii
            | (prev_e0 & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(pm2, b(0xFE)), b(0xB8))) as u32));
        let mut ok_th = (th_lo | th_hi) & iso & prev_th;
        let pair = th_lo & start_ok & prev_th & (th_hi >> 3) & !(hit >> 6) & 0x03FF_FFFFu32;
        ok_th |= pair | (pair << 3);
        rem_e0 &= !ok_th;
    }

    (hit & !e0_hit) | rem_e0
}

/// Clears isolated pure `!has_decomp` NFD/NFKD marks (`CC 80..BF`, `E3 82 99..9A`, Devanagari
/// `094D`/`093C`, Tamil `0BCD`, Thai `0E38..0E3A` & `0E48..0E4B` + 2-mark Thai clusters).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn filter_safe_nfd_marks_avx2(ptr: *const u8, base: usize, h: &Stage2Hit32, prev_raw: u32, next_raw: u32) -> u32 {
    let hit = h.raw;
    let cc_mark = hit & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(h.v0, b(0xCC))) as u32);
    let mut pure_mark = cc_mark;
    let mut th_lo = 0u32;
    let mut th_hi = 0u32;

    if (hit & h.long) != 0 {
        let e3_m = hit
            & (_mm256_movemask_epi8(_mm256_and_si256(
                _mm256_and_si256(_mm256_cmpeq_epi8(h.v0, b(0xE3)), _mm256_cmpeq_epi8(h.v1, b(0x82))),
                in_range_u8(h.v2, 0x99, 1),
            )) as u32);
        pure_mark |= e3_m;

        let e0_hit = hit & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(h.v0, b(0xE0))) as u32);
        if e0_hit != 0 {
            let ind = _mm256_or_si256(
                _mm256_and_si256(
                    _mm256_or_si256(_mm256_cmpeq_epi8(h.v1, b(0xA5)), _mm256_cmpeq_epi8(h.v1, b(0xAF))),
                    _mm256_cmpeq_epi8(h.v2, b(0x8D)),
                ),
                _mm256_and_si256(_mm256_cmpeq_epi8(h.v1, b(0xA4)), _mm256_cmpeq_epi8(h.v2, b(0xBC))),
            );
            th_lo = e0_hit
                & (_mm256_movemask_epi8(_mm256_and_si256(
                    _mm256_cmpeq_epi8(h.v1, b(0xB8)),
                    in_range_u8(h.v2, 0xB8, 2),
                )) as u32);
            th_hi = e0_hit
                & (_mm256_movemask_epi8(_mm256_and_si256(
                    _mm256_cmpeq_epi8(h.v1, b(0xB9)),
                    in_range_u8(h.v2, 0x88, 3),
                )) as u32);
            pure_mark |= (e0_hit & (_mm256_movemask_epi8(ind) as u32)) | th_lo | th_hi;
        }
    }

    if pure_mark == 0 {
        return hit;
    }

    let mut prev_adj = (hit << 2) | (hit << 3) | (hit << 4) | (prev_raw >> 30) | (prev_raw >> 29) | (prev_raw >> 28);
    if base >= 1 {
        let pm1 = unsafe { _mm256_loadu_si256(ptr.add(base - 1).cast()) };
        let prev_ascii = pure_mark & (!(_mm256_movemask_epi8(pm1) as u32));
        prev_adj &= !prev_ascii;
    }
    let next_adj_3 = (hit >> 3) | (next_raw << 29);
    let next_adj_2 = (hit >> 2) | (next_raw << 30);
    let next_adj = (next_adj_3 & h.long) | (next_adj_2 & !h.long);
    let start_ok = pure_mark & !prev_adj;
    let mut safe = start_ok & !next_adj;

    if (th_lo & th_hi.wrapping_shr(3)) != 0 {
        let pair = th_lo & start_ok & (th_hi >> 3) & !(hit >> 6) & 0x03FF_FFFFu32;
        safe |= pair | (pair << 3);
    }

    hit & !safe
}

/// Sticky 64 B/iter loop evaluating both 32 B chunks in parallel (`ko` NFC & `ko` NFD).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn scan_sticky_pair_par(
    ptr: *const u8,
    b_pos: &mut usize,
    limit: usize,
    prev_raw: &mut u32,
    mut bad_chunk: impl FnMut(__m256i, __m256i) -> __m256i,
) {
    while *b_pos + 32 <= limit {
        let p0 = unsafe { ptr.add(*b_pos) };
        let p1 = unsafe { ptr.add(*b_pos + 32) };
        let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
        let a1 = unsafe { _mm256_loadu_si256(p0.add(1).cast()) };
        let c0v = unsafe { _mm256_loadu_si256(p1.cast()) };
        let c1v = unsafe { _mm256_loadu_si256(p1.add(1).cast()) };
        let bad0 = bad_chunk(a0, a1);
        let bad1 = bad_chunk(c0v, c1v);
        let both = _mm256_or_si256(bad0, bad1);
        if _mm256_testz_si256(both, both) == 0 {
            if _mm256_testz_si256(bad0, bad0) != 0 {
                *prev_raw = 0;
                *b_pos += 32;
            }
            break;
        }
        *prev_raw = 0;
        *b_pos += 64;
        if _mm256_movemask_epi8(_mm256_or_si256(a0, c0v)) == 0 {
            break;
        }
    }
}

/// Sticky 64 B/iter loop evaluating two 32 B chunks sequentially (`ar`, `e3`, `latin` NFKC).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn scan_sticky_pair_seq(
    ptr: *const u8,
    b_pos: &mut usize,
    limit: usize,
    prev_raw: &mut u32,
    mut bad_chunk: impl FnMut(*const u8, __m256i) -> __m256i,
) {
    while *b_pos + 32 <= limit {
        let p0 = unsafe { ptr.add(*b_pos) };
        let p1 = unsafe { ptr.add(*b_pos + 32) };
        let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
        let c0v = unsafe { _mm256_loadu_si256(p1.cast()) };
        let mut ok_pair = true;
        for (idx, p, v0) in [(0usize, p0, a0), (32usize, p1, c0v)] {
            let bad = bad_chunk(p, v0);
            if _mm256_testz_si256(bad, bad) == 0 {
                if idx == 32 {
                    *prev_raw = 0;
                    *b_pos += 32;
                }
                ok_pair = false;
                break;
            }
        }
        if !ok_pair {
            break;
        }
        *prev_raw = 0;
        *b_pos += 64;
        if _mm256_movemask_epi8(_mm256_or_si256(a0, c0v)) == 0 {
            break;
        }
    }
}

/// Sticky 64 B/iter single-script AVX2 loops for NFC/NFKC (`ko`, `ar`, `ja`/`zh`, `latin1` NFKC)
/// and NFD/NFKD (`ko` Hangul Jamo `E1 84..87`).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn scan_sticky_64<const NFD: bool, const COMPAT: bool>(
    ptr: *const u8,
    b_pos: &mut usize,
    limit: usize,
    prev_raw: &mut u32,
    lead: u8,
) -> bool {
    let start = *b_pos;
    let c0 = b(0xC0);
    if NFD {
        if lead == 0xE1 {
            scan_sticky_pair_par(ptr, b_pos, limit, prev_raw, |v0, v1| {
                let ok = _mm256_or_si256(
                    _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xE1)), in_range_u8(v1, 0x84, 3)),
                    in_range_u8(v0, 0xE4, 5),
                );
                _mm256_andnot_si256(ok, ge_u8(v0, c0))
            });
        } else if lead == 0xE3 || (!COMPAT && lead == 0xEF) {
            // Distinguish Chinese (`E3 80` / `EF >= B9` + `E4..E9`) from Japanese Kana (`E3 81..83`).
            let is_ja = {
                let p0 = unsafe { ptr.add(*b_pos) };
                let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
                let a1 = unsafe { _mm256_loadu_si256(p0.add(1).cast()) };
                let kana = _mm256_and_si256(_mm256_cmpeq_epi8(a0, b(0xE3)), in_range_u8(a1, 0x81, 2));
                _mm256_testz_si256(kana, kana) == 0
            };
            if !is_ja {
                scan_sticky_pair_seq(ptr, b_pos, limit, prev_raw, |p, v0| {
                    let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
                    let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };
                    let e3_80 = _mm256_and_si256(
                        _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xE3)), _mm256_cmpeq_epi8(v1, b(0x80))),
                        if COMPAT {
                            in_range_u8(v2, 0x81, 0x28)
                        } else {
                            in_range_u8(v2, 0x80, 0x29)
                        },
                    );
                    let mut ok = _mm256_or_si256(in_range_u8(v0, 0xE4, 5), e3_80);
                    if !COMPAT {
                        ok = _mm256_or_si256(ok, _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), ge_u8(v1, b(0xB9))));
                    }
                    _mm256_andnot_si256(ok, ge_u8(v0, c0))
                });
            } else {
                // Sticky 64 B/iter Japanese Already-NFD/NFKD loop (`E3 80..83` + `E4..E9` + `EF >= B9` + `E3 82 99/9A`).
                let check_ja = |p: *const u8, v0: __m256i| -> Option<u32> {
                    let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
                    let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };
                    let e3_lead = _mm256_cmpeq_epi8(v0, b(0xE3));
                    let mark = _mm256_and_si256(
                        e3_lead,
                        _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x82)), in_range_u8(v2, 0x99, 1)),
                    );
                    let mut ok = _mm256_or_si256(
                        in_range_u8(v0, 0xE4, 5),
                        _mm256_or_si256(calm_e3_nfd::<COMPAT>(e3_lead, v1, v2), mark),
                    );
                    if !COMPAT {
                        ok = _mm256_or_si256(ok, _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), ge_u8(v1, b(0xB9))));
                    }
                    let bad = _mm256_andnot_si256(ok, ge_u8(v0, c0));
                    if _mm256_testz_si256(bad, bad) == 0 {
                        return None;
                    }
                    Some(_mm256_movemask_epi8(mark) as u32)
                };
                while *b_pos + 32 <= limit {
                    let p0 = unsafe { ptr.add(*b_pos) };
                    let p1 = unsafe { ptr.add(*b_pos + 32) };
                    let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
                    let c0v = unsafe { _mm256_loadu_si256(p1.cast()) };
                    let Some(mk0) = check_ja(p0, a0) else {
                        break;
                    };
                    if *b_pos != 0 && (mk0 & (*prev_raw >> 29)) != 0 {
                        break;
                    }
                    let Some(mk1) = check_ja(p1, c0v) else {
                        if (mk0 >> 29) == 0 {
                            *prev_raw = 0;
                            *b_pos += 32;
                        }
                        break;
                    };
                    *prev_raw = 0;
                    *b_pos += if (mk1 >> 29) == 0 { 64 } else { 32 };
                    if _mm256_movemask_epi8(_mm256_or_si256(a0, c0v)) == 0 {
                        break;
                    }
                }
            }
        } else if lead == 0xCC || lead == 0xC3 || lead == 0xD0 || lead == 0xD1 {
            // Sticky 64 B/iter Latin (`CC` + calm `C3`) / Cyrillic (`D0`/`D1` + `CC`) NFD/NFKD loop
            // (zero `v2` load!).
            let check_lat_ru = |p: *const u8, v0: __m256i| -> Option<u32> {
                let is_cc = _mm256_cmpeq_epi8(v0, b(0xCC));
                let cc_mask = _mm256_movemask_epi8(is_cc) as u32;
                if (cc_mask & (cc_mask << 2)) != 0 {
                    return None;
                }
                let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
                let ok_c3 = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xC3)), _mm256_cmpeq_epi8(v1, b(0x9F)));
                let ok_d0 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(v0, b(0xD0)),
                    _mm256_andnot_si256(
                        _mm256_cmpeq_epi8(_mm256_and_si256(v1, b(0xDF)), b(0x99)),
                        ge_u8(v1, b(0x90)),
                    ),
                );
                let ok_d1 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(v0, b(0xD1)),
                    _mm256_andnot_si256(ge_u8(v1, b(0x90)), b(0xFF)),
                );
                let ok_c2 = if COMPAT {
                    _mm256_and_si256(
                        _mm256_cmpeq_epi8(v0, b(0xC2)),
                        _mm256_or_si256(
                            _mm256_andnot_si256(ge_u8(v1, b(0xA0)), b(0xFF)),
                            _mm256_or_si256(_mm256_cmpeq_epi8(v1, b(0xAB)), _mm256_cmpeq_epi8(v1, b(0xBB))),
                        ),
                    )
                } else {
                    _mm256_cmpeq_epi8(v0, b(0xC2))
                };
                let ok = _mm256_or_si256(
                    _mm256_or_si256(is_cc, ok_c3),
                    _mm256_or_si256(_mm256_or_si256(ok_d0, ok_d1), ok_c2),
                );
                let bad = _mm256_andnot_si256(ok, ge_u8(v0, c0));
                if _mm256_testz_si256(bad, bad) == 0 {
                    return None;
                }
                Some(cc_mask)
            };
            let mut prev_cc = 0u32;
            while *b_pos + 32 <= limit {
                let p0 = unsafe { ptr.add(*b_pos) };
                let p1 = unsafe { ptr.add(*b_pos + 32) };
                let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
                let c0v = unsafe { _mm256_loadu_si256(p1.cast()) };
                let Some(mk0) = check_lat_ru(p0, a0) else {
                    if prev_cc != 0 {
                        *b_pos -= 32;
                    }
                    prev_cc = 0;
                    break;
                };
                let entry_clash = if prev_cc != 0 {
                    (prev_cc & mk0) != 0
                } else {
                    *b_pos != 0 && (mk0 & ((*prev_raw >> 30) | (*prev_raw >> 29) | (*prev_raw >> 28))) != 0
                };
                if entry_clash {
                    if prev_cc != 0 {
                        *b_pos -= 32;
                    }
                    prev_cc = 0;
                    break;
                }
                let Some(mk1) = check_lat_ru(p1, c0v) else {
                    if (mk0 >> 30) == 0 {
                        *prev_raw = 0;
                        *b_pos += 32;
                    }
                    prev_cc = 0;
                    break;
                };
                if ((mk0 >> 30) & mk1) != 0 {
                    prev_cc = 0;
                    break;
                }
                *prev_raw = 0;
                prev_cc = mk1 >> 30;
                *b_pos += 64;
                if _mm256_movemask_epi8(_mm256_or_si256(a0, c0v)) == 0 {
                    break;
                }
            }
            if prev_cc != 0 {
                *b_pos -= 32;
            }
        }
        return *b_pos > start;
    }
    match lead {
        // Korean Hangul + Hanja (`E4..=ED` excluding `EA < B0`, zero `v2` load!).
        0xEA => scan_sticky_pair_par(ptr, b_pos, limit, prev_raw, |v0, v1| {
            _mm256_or_si256(
                _mm256_andnot_si256(in_range_u8(v0, 0xE4, 9), ge_u8(v0, c0)),
                _mm256_andnot_si256(ge_u8(v1, b(0xB0)), _mm256_cmpeq_epi8(v0, b(0xEA))),
            )
        }),
        // Arabic (`D8/D9`, zero `v2` load!).
        0xD8 | 0xD9 => scan_sticky_pair_seq(ptr, b_pos, limit, prev_raw, |p, v0| {
            let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
            _mm256_andnot_si256(calm_ar_nfc::<COMPAT>(v0, v1), ge_u8(v0, c0))
        }),
        // Japanese / Chinese (`E3` + `E4..=E9` + `EF >= B9` for NFC).
        0xE3 => scan_sticky_pair_seq(ptr, b_pos, limit, prev_raw, |p, v0| {
            let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
            let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };
            let ok = if COMPAT {
                _mm256_or_si256(
                    in_range_u8(v0, 0xE4, 5),
                    calm_e3_nfc::<true>(_mm256_cmpeq_epi8(v0, b(0xE3)), v1, v2),
                )
            } else {
                let e3_bad = _mm256_and_si256(
                    _mm256_cmpeq_epi8(v0, b(0xE3)),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x80)), in_range_u8(v2, 0xAA, 5)),
                        _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x82)), in_range_u8(v2, 0x99, 1)),
                    ),
                );
                let ef_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), ge_u8(v1, b(0xB9)));
                _mm256_andnot_si256(e3_bad, _mm256_or_si256(in_range_u8(v0, 0xE3, 6), ef_ok))
            };
            _mm256_andnot_si256(ok, ge_u8(v0, c0))
        }),
        // Latin NFKC (`C3` + `C4 < B2` + `C5 != {80, 89, BF}`, zero `v2` load!).
        0xC4 | 0xC5 if COMPAT => scan_sticky_pair_seq(ptr, b_pos, limit, prev_raw, |p, v0| {
            let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
            let ok = _mm256_or_si256(_mm256_cmpeq_epi8(v0, b(0xC3)), calm_c4_c5_nfkc(v0, v1));
            _mm256_andnot_si256(ok, ge_u8(v0, c0))
        }),
        _ => {}
    }
    *b_pos > start
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn stage2_eval_32<const NFD: bool, const COMPAT: bool>(v0: __m256i, p: *const u8, hot_mask: u32) -> Stage2Hit32 {
    if NFD {
        stage2_nfd_32::<COMPAT>(v0, p, hot_mask)
    } else {
        stage2_nfc_32::<COMPAT>(v0, p, hot_mask)
    }
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn stage2_filter_32<const NFD: bool>(
    ptr: *const u8,
    base: usize,
    h: &Stage2Hit32,
    prev_raw: u32,
    next_raw: u32,
) -> u32 {
    if NFD {
        filter_safe_nfd_marks_avx2(ptr, base, h, prev_raw, next_raw)
    } else {
        filter_safe_e0_hits_avx2(ptr, base, h, prev_raw, next_raw)
    }
}

#[inline(always)]
const fn hot_bits_for<const NFD: bool, const COMPAT: bool>() -> u64 {
    match (NFD, COMPAT) {
        (false, false) => HOT_BITS_NFC,
        (true, false) => HOT_BITS_NFD,
        (false, true) => HOT_BITS_NFKC,
        (true, true) => HOT_BITS_NFKD,
    }
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn find_next_hit<const NFD: bool, const COMPAT: bool>(bytes: &[u8], base: &mut usize, limit: usize) -> u32 {
    let hot_bits = hot_bits_for::<NFD, COMPAT>();
    let hot_8b = hot_table_8b(hot_bits);
    let blut = bit_lut();
    let c0 = b(0xC0);
    let ptr = bytes.as_ptr();
    let mut b_pos = *base;
    let mut prev_raw = !0u32;

    while b_pos <= limit {
        if b_pos + 32 <= limit {
            // 1. Sticky 64 B/iter pure ASCII loop.
            let mut v0 = unsafe { _mm256_loadu_si256(ptr.add(b_pos).cast()) };
            let mut v1 = unsafe { _mm256_loadu_si256(ptr.add(b_pos + 32).cast()) };
            if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) == 0 {
                prev_raw = 0;
                b_pos += 64;
                while b_pos + 32 <= limit {
                    v0 = unsafe { _mm256_loadu_si256(ptr.add(b_pos).cast()) };
                    v1 = unsafe { _mm256_loadu_si256(ptr.add(b_pos + 32).cast()) };
                    if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) != 0 {
                        break;
                    }
                    b_pos += 64;
                }
                if b_pos + 32 > limit {
                    continue;
                }
            }

            // 2. Sticky 64 B/iter Stage-1 calm-lead bitmap.
            let h0 = hot_lead_vec(v0, c0, hot_8b, blut);
            let h1 = hot_lead_vec(v1, c0, hot_8b, blut);
            let h01 = _mm256_or_si256(h0, h1);
            if _mm256_testz_si256(h01, h01) != 0 {
                prev_raw = 0;
                b_pos += 64;
                while b_pos + 32 <= limit {
                    let a = unsafe { _mm256_loadu_si256(ptr.add(b_pos).cast()) };
                    let c = unsafe { _mm256_loadu_si256(ptr.add(b_pos + 32).cast()) };
                    let ha = hot_lead_vec(a, c0, hot_8b, blut);
                    let hc = hot_lead_vec(c, c0, hot_8b, blut);
                    let hac = _mm256_or_si256(ha, hc);
                    if _mm256_testz_si256(hac, hac) == 0 {
                        if _mm256_testz_si256(ha, ha) != 0 {
                            b_pos += 32;
                        }
                        break;
                    }
                    b_pos += 64;
                    if _mm256_movemask_epi8(_mm256_or_si256(a, c)) == 0 {
                        break;
                    }
                }
                continue;
            }

            // 3. Sticky 64 B/iter single-script Stage-2 loop.
            let m0 = nonzero_mask(h0);
            let m1 = nonzero_mask(h1);
            let first_lead = if m0 != 0 {
                unsafe { *ptr.add(b_pos + m0.trailing_zeros() as usize) }
            } else {
                unsafe { *ptr.add(b_pos + 32 + m1.trailing_zeros() as usize) }
            };
            if scan_sticky_64::<NFD, COMPAT>(ptr, &mut b_pos, limit, &mut prev_raw, first_lead) {
                continue;
            }

            // 4. General Stage 2 on `(v0, v1)`.
            let s0 = if m0 != 0 {
                stage2_eval_32::<NFD, COMPAT>(v0, unsafe { ptr.add(b_pos) }, m0)
            } else {
                Stage2Hit32::empty(v0)
            };
            let s1 = if m1 != 0 {
                stage2_eval_32::<NFD, COMPAT>(v1, unsafe { ptr.add(b_pos + 32) }, m1)
            } else {
                Stage2Hit32::empty(v1)
            };
            if s0.raw != 0 {
                let f0 = stage2_filter_32::<NFD>(ptr, b_pos, &s0, prev_raw, s1.raw);
                if f0 != 0 {
                    *base = b_pos;
                    return f0;
                }
            }
            if s1.raw != 0 {
                let f1 = stage2_filter_32::<NFD>(ptr, b_pos + 32, &s1, s0.raw, !0u32);
                if f1 != 0 {
                    if (f1 & 0x1FFF_FFFFu32) == 0 && b_pos + 64 <= limit {
                        prev_raw = s0.raw;
                        b_pos += 32;
                    } else {
                        *base = b_pos + 32;
                        return f1;
                    }
                } else {
                    prev_raw = s1.raw;
                    b_pos += 64;
                }
            } else {
                prev_raw = 0;
                b_pos += 64;
            }
            continue;
        }

        let p = unsafe { ptr.add(b_pos) };
        let v0 = unsafe { _mm256_loadu_si256(p.cast()) };
        let m = nonzero_mask(hot_lead_vec(v0, c0, hot_8b, blut));
        let hit = if m != 0 {
            let s = stage2_eval_32::<NFD, COMPAT>(v0, p, m);
            if s.raw != 0 {
                let f = stage2_filter_32::<NFD>(ptr, b_pos, &s, prev_raw, !0u32);
                if f != 0 {
                    *base = b_pos;
                    return f;
                }
            }
            s.raw
        } else {
            0
        };
        prev_raw = hit;
        b_pos += 32;
    }

    *base = b_pos;
    0
}

const SHORT_MAX: usize = 64;

#[repr(align(32))]
struct ShortBuf([u8; 96]);

#[inline(always)]
#[target_feature(enable = "avx2")]
fn short_stage2_64<const NFD: bool, const COMPAT: bool>(tmp: &ShortBuf, len: usize) -> usize {
    let hot_bits = hot_bits_for::<NFD, COMPAT>();
    let c0 = b(0xC0);
    let hot_8b = hot_table_8b(hot_bits);
    let blut = bit_lut();

    let tp = tmp.0.as_ptr();
    let p0 = unsafe { tp.add(4) };
    let c0v = unsafe { _mm256_loadu_si256(p0.cast()) };
    let m0 = nonzero_mask(hot_lead_vec(c0v, c0, hot_8b, blut));

    if len <= 32 {
        if m0 == 0 {
            return len;
        }
        let s0 = stage2_eval_32::<NFD, COMPAT>(c0v, p0, m0);
        if s0.raw == 0 {
            return len;
        }
        let f0 = stage2_filter_32::<NFD>(tp, 4, &s0, 0, 0);
        if f0 == 0 {
            return len;
        }
        return f0.trailing_zeros() as usize;
    }

    let p1 = unsafe { tp.add(36) };
    let c1v = unsafe { _mm256_loadu_si256(p1.cast()) };
    let m1 = nonzero_mask(hot_lead_vec(c1v, c0, hot_8b, blut));
    let s0 = if m0 != 0 {
        stage2_eval_32::<NFD, COMPAT>(c0v, p0, m0)
    } else {
        Stage2Hit32::empty(c0v)
    };
    let s1 = if m1 != 0 {
        stage2_eval_32::<NFD, COMPAT>(c1v, p1, m1)
    } else {
        Stage2Hit32::empty(c1v)
    };
    if s0.raw != 0 {
        let f0 = stage2_filter_32::<NFD>(tp, 4, &s0, 0, s1.raw);
        if f0 != 0 {
            return f0.trailing_zeros() as usize;
        }
    }
    if s1.raw != 0 {
        let f1 = stage2_filter_32::<NFD>(tp, 36, &s1, s0.raw, 0);
        if f1 != 0 {
            return 32 + f1.trailing_zeros() as usize;
        }
    }
    len
}

/// Branchless-leaning AVX2 + 64-bit SWAR scanner for short strings (`0..=64 B`).
///
/// Returns `bytes.len()` when the entire string is proven already normalized, or the byte offset
/// (`< bytes.len()`) of the first unfiltered Stage-2 hit (always a UTF-8 lead byte).
///
/// - Stage 0 (ASCII) and Stage 1 (`hot_lead`) run zero-copy via overlapped loads: two 32 B AVX2
///   loads for `32..=64 B`, two 16 B SSE2 loads packed into one `__m256i` for `16..=31 B`, and
///   1–2 64-bit SWAR loads (`load_partial_u64` / overlapped `u64`) for `1..=15 B`.
/// - Stage 2 (Arabic, Kana, Hangul `EA`, Emoji, Indic/Thai safe marks) writes the already-loaded
///   registers into a zero-padded 96 B stack buffer (no `memcpy`) and reuses `stage2_eval_32` +
///   `stage2_filter_32` with 4 zero lookbehind bytes and trailing zeros.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn short_scan_64<const NFD: bool, const COMPAT: bool>(bytes: &[u8]) -> usize {
    let len = bytes.len();
    debug_assert!(len <= SHORT_MAX);
    if len == 0 {
        return 0;
    }
    let p = bytes.as_ptr();

    if len >= 32 {
        // SAFETY: `32 <= len <= 64`, so both `[0..32)` and `[len - 32..len)` are in bounds.
        let v0 = unsafe { _mm256_loadu_si256(p.cast()) };
        let v1 = unsafe { _mm256_loadu_si256(p.add(len - 32).cast()) };
        if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) == 0 {
            return len;
        }
        let hot_bits = hot_bits_for::<NFD, COMPAT>();
        let c0 = b(0xC0);
        let hot_8b = hot_table_8b(hot_bits);
        let blut = bit_lut();
        let h01 = _mm256_or_si256(hot_lead_vec(v0, c0, hot_8b, blut), hot_lead_vec(v1, c0, hot_8b, blut));
        if _mm256_testz_si256(h01, h01) != 0 {
            return len;
        }
        let mut tmp = ShortBuf([0u8; 96]);
        // SAFETY: `4 + len <= 68 <= 96`, preserving 4 leading zero bytes and >= 28 trailing zeros.
        unsafe {
            let dp = tmp.0.as_mut_ptr();
            _mm256_storeu_si256(dp.add(4).cast(), v0);
            _mm256_storeu_si256(dp.add(4 + len - 32).cast(), v1);
        }
        short_stage2_64::<NFD, COMPAT>(&tmp, len)
    } else if len >= 16 {
        // SAFETY: `16 <= len <= 31`, so both `[0..16)` and `[len - 16..len)` are in bounds.
        let lo = unsafe { _mm_loadu_si128(p.cast()) };
        let hi = unsafe { _mm_loadu_si128(p.add(len - 16).cast()) };
        let v = _mm256_set_m128i(hi, lo);
        if _mm256_movemask_epi8(v) == 0 {
            return len;
        }
        let hot_bits = hot_bits_for::<NFD, COMPAT>();
        let h = hot_lead_vec(v, b(0xC0), hot_table_8b(hot_bits), bit_lut());
        if _mm256_testz_si256(h, h) != 0 {
            return len;
        }
        let mut tmp = ShortBuf([0u8; 96]);
        // SAFETY: `4 + len <= 35 <= 96`.
        unsafe {
            let dp = tmp.0.as_mut_ptr();
            _mm_storeu_si128(dp.add(4).cast(), lo);
            _mm_storeu_si128(dp.add(4 + len - 16).cast(), hi);
        }
        short_stage2_64::<NFD, COMPAT>(&tmp, len)
    } else {
        // `1..=15 B`: 64-bit SWAR fast path (zero stack writes, zero byte loops).
        let (w0, w1) = if len >= 8 {
            // SAFETY: `8 <= len <= 15`.
            unsafe { (portable::read_u64_le(bytes, 0), portable::read_u64_le(bytes, len - 8)) }
        } else {
            // SAFETY: `1 <= len <= 7`; upper `8 - len` bytes are zero-padded.
            (unsafe { portable::load_partial_u64(p, len) }, 0u64)
        };
        if ((w0 | w1) & 0x8080_8080_8080_8080) == 0 {
            return len;
        }
        let h = if NFD {
            portable::hot_stage1_nfd::<COMPAT>(w0) | portable::hot_stage1_nfd::<COMPAT>(w1)
        } else {
            portable::hot_stage1_nfc::<COMPAT>(w0) | portable::hot_stage1_nfc::<COMPAT>(w1)
        };
        if h == 0 {
            return len;
        }
        let mut tmp = ShortBuf([0u8; 96]);
        // SAFETY: `4 + 15 = 19 <= 96`; for `len < 8`, `w0` already has zero upper bytes (`4 + 8 = 12 <= 96`).
        unsafe {
            let dp = tmp.0.as_mut_ptr();
            (dp.add(4) as *mut u64).write_unaligned(w0.to_le());
            if len >= 8 {
                (dp.add(4 + len - 8) as *mut u64).write_unaligned(w1.to_le());
            }
        }
        short_stage2_64::<NFD, COMPAT>(&tmp, len)
    }
}

/// Fast overlapped AVX2 Stage-0/1 check for the `1..=33 B` tail remaining after the main 32 B loop.
/// Caller guarantees `bytes.len() >= 34` and `base < bytes.len()`.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn tail_is_stage1_calm<const NFD: bool, const COMPAT: bool>(bytes: &[u8], base: usize) -> bool {
    let len = bytes.len();
    let rem = len - base;
    if rem > 33 {
        return false;
    }
    let p = bytes.as_ptr();
    let hot_bits = hot_bits_for::<NFD, COMPAT>();
    let c0 = b(0xC0);
    let hot_8b = hot_table_8b(hot_bits);
    let blut = bit_lut();

    if rem <= 32 {
        // SAFETY: `len >= 34 >= 32`. Shift away lanes `< base` (already verified by the main loop).
        let shift = base - (len - 32);
        let v = unsafe { _mm256_loadu_si256(p.add(len - 32).cast()) };
        if ((_mm256_movemask_epi8(v) as u32) >> shift) == 0 {
            return true;
        }
        let m = nonzero_mask(hot_lead_vec(v, c0, hot_8b, blut));
        return (m >> shift) == 0;
    }

    // `rem == 33` (`base == len - 33`): two overlapped 32 B loads cover `[base..len)`.
    // SAFETY: `base + 32 < len` and `len >= 34`.
    let v0 = unsafe { _mm256_loadu_si256(p.add(base).cast()) };
    let v1 = unsafe { _mm256_loadu_si256(p.add(len - 32).cast()) };
    if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) == 0 {
        return true;
    }
    let h = _mm256_or_si256(hot_lead_vec(v0, c0, hot_8b, blut), hot_lead_vec(v1, c0, hot_8b, blut));
    _mm256_testz_si256(h, h) != 0
}

#[target_feature(enable = "avx2")]
pub(crate) fn nfc_compat_opt<const COMPAT: bool>(text: &str, out: &mut Option<String>) {
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut written = 0usize;

    if len < 34 {
        portable::nfc_from::<COMPAT>(text, 0, out, &mut written);
        if let Some(s) = out.as_mut() {
            s.push_str(&text[written..]);
        }
        return;
    }

    let limit = len - 34;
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
            if id <= max_calm {
                hit &= hit - 1;
                continue;
            }
            let next_rel = next_pos - base;
            if next_rel < 32 && ((hit >> next_rel) & 1) == 0 {
                // Zero-rewind isolated homomorphic NFKC emission (`COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC`).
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
                    Err((span_start, known_comp)) => {
                        let new_pos = normalize_dirty_run::<COMPAT, TIER_AVX2>(
                            text,
                            span_start,
                            next_pos,
                            known_comp,
                            out,
                            &mut written,
                        );
                        if new_pos >= base + 32 {
                            base = new_pos;
                            continue 'chunks;
                        }
                        hit &= !0u32 << (new_pos - base);
                        continue;
                    }
                }
            }
            let (span_start, span_end, already_norm) = verify_span::<COMPAT>(bytes, pos, c, id, next_pos);
            let new_pos = if !already_norm {
                normalize_dirty_run::<COMPAT, TIER_AVX2>(text, span_start, span_end, None, out, &mut written)
            } else {
                span_end
            };
            if new_pos >= base + 32 {
                base = new_pos;
                continue 'chunks;
            }
            hit &= !0u32 << (new_pos - base);
        }
        base += 32;
    }

    if base < len && !tail_is_stage1_calm::<false, COMPAT>(bytes, base) {
        portable::nfc_from::<COMPAT>(text, base, out, &mut written);
    }

    if let Some(s) = out.as_mut() {
        s.push_str(&text[written..]);
    }
}

#[target_feature(enable = "avx2")]
pub(crate) fn nfc_compat<const COMPAT: bool>(text: &str) -> Cow<'_, str> {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<false, COMPAT>(text.as_bytes());
        if hit == text.len() {
            return Cow::Borrowed(text);
        }
        let mut out: Option<String> = None;
        let mut written = 0usize;
        portable::nfc_from::<COMPAT>(text, hit, &mut out, &mut written);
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

#[target_feature(enable = "avx2")]
pub(crate) fn nfc_compat_into<const COMPAT: bool>(text: &str, dst: &mut String) {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<false, COMPAT>(text.as_bytes());
        if hit == text.len() {
            dst.push_str(text);
            return;
        }
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        let mut written = 0usize;
        portable::nfc_from::<COMPAT>(text, hit, &mut out, &mut written);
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

#[target_feature(enable = "avx2")]
pub(crate) fn is_nfc_compat<const COMPAT: bool>(text: &str) -> bool {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<false, COMPAT>(text.as_bytes());
        return hit == text.len() || portable::is_nfc_from::<COMPAT>(text, hit);
    }
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let bytes = text.as_bytes();
    let len = bytes.len();

    let limit = len - 34;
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
            if id <= max_calm {
                hit &= hit - 1;
                continue;
            }
            let (_, flags) = prop_meta(id);
            if (flags & 3) == QC_NO || (COMPAT && (flags & FLAG_COMPAT_DECOMP) != 0) {
                return false;
            }
            let next_rel = next_pos - base;
            if next_rel < 32 && ((hit >> next_rel) & 1) == 0 {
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
            let (span_start, span_end, already_norm) = verify_span::<COMPAT>(bytes, pos, c, id, next_pos);
            if !already_norm && !span_is_nfc_exact::<COMPAT>(bytes, span_start, span_end) {
                return false;
            }
            if span_end >= base + 32 {
                base = span_end;
                continue 'chunks;
            }
            hit &= !0u32 << (span_end - base);
        }
        base += 32;
    }

    if base < len && !tail_is_stage1_calm::<false, COMPAT>(bytes, base) {
        return portable::is_nfc_from::<COMPAT>(text, base);
    }
    true
}

#[target_feature(enable = "avx2")]
pub(crate) fn nfd_compat_opt<const COMPAT: bool>(text: &str, out: &mut Option<String>) {
    let decomp_mask = if COMPAT {
        FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        FLAG_DECOMP
    };
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut written = 0usize;

    if len < 34 {
        portable::nfd_from::<COMPAT>(text, 0, out, &mut written);
        if let Some(s) = out.as_mut() {
            s.push_str(&text[written..]);
        }
        return;
    }

    let limit = len - 34;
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
            if next_rel < 32 && ((hit >> next_rel) & 1) == 0 {
                let (_, flags) = prop_meta(id);
                if (flags & decomp_mask) == 0 {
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
                let new_pos = normalize_nfd_dirty_run::<COMPAT, TIER_AVX2>(text, pos, next_pos, out, &mut written);
                if new_pos >= base + 32 {
                    base = new_pos;
                    continue 'chunks;
                }
                hit &= !0u32 << (new_pos - base);
                continue;
            }
            let (span_end, already_norm) = verify_nfd_span::<COMPAT>(bytes, id, next_pos);
            let new_pos = if !already_norm {
                normalize_nfd_dirty_run::<COMPAT, TIER_AVX2>(text, pos, span_end, out, &mut written)
            } else {
                span_end
            };
            if new_pos >= base + 32 {
                base = new_pos;
                continue 'chunks;
            }
            hit &= !0u32 << (new_pos - base);
        }
        base += 32;
    }

    if base < len && !tail_is_stage1_calm::<true, COMPAT>(bytes, base) {
        portable::nfd_from::<COMPAT>(text, base, out, &mut written);
    }

    if let Some(s) = out.as_mut() {
        s.push_str(&text[written..]);
    }
}

#[target_feature(enable = "avx2")]
pub(crate) fn nfd_compat<const COMPAT: bool>(text: &str) -> Cow<'_, str> {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<true, COMPAT>(text.as_bytes());
        if hit == text.len() {
            return Cow::Borrowed(text);
        }
        let mut out: Option<String> = None;
        let mut written = 0usize;
        portable::nfd_from::<COMPAT>(text, hit, &mut out, &mut written);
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

#[target_feature(enable = "avx2")]
pub(crate) fn nfd_compat_into<const COMPAT: bool>(text: &str, dst: &mut String) {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<true, COMPAT>(text.as_bytes());
        if hit == text.len() {
            dst.push_str(text);
            return;
        }
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        let mut written = 0usize;
        portable::nfd_from::<COMPAT>(text, hit, &mut out, &mut written);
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

#[target_feature(enable = "avx2")]
pub(crate) fn is_nfd_compat<const COMPAT: bool>(text: &str) -> bool {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<true, COMPAT>(text.as_bytes());
        return hit == text.len() || portable::is_nfd_from::<COMPAT>(text, hit);
    }
    let decomp_mask = if COMPAT {
        FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        FLAG_DECOMP
    };
    let bytes = text.as_bytes();
    let len = bytes.len();

    let limit = len - 34;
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
            if next_rel < 32 && ((hit >> next_rel) & 1) == 0 {
                let (_, flags) = prop_meta(id);
                if (flags & decomp_mask) != 0 {
                    return false;
                }
                hit &= hit - 1;
                continue;
            }
            let (span_end, already_norm) = verify_nfd_span::<COMPAT>(bytes, id, next_pos);
            if !already_norm {
                return false;
            }
            if span_end >= base + 32 {
                base = span_end;
                continue 'chunks;
            }
            hit &= !0u32 << (span_end - base);
        }
        base += 32;
    }

    if base < len && !tail_is_stage1_calm::<true, COMPAT>(bytes, base) {
        return portable::is_nfd_from::<COMPAT>(text, base);
    }
    true
}
