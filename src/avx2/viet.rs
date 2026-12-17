//! Full-vector AVX2 Vietnamese + Latin-1 `NFC <-> NFD/NFKD` streaming kernels.
//!
//! Kept out-of-line from the European `C3..C5` loops in `stream.rs` so European Latin keeps its
//! tight register allocation while Vietnamese runs full-vector 27-32 B/iter without a scalar drain.

use core::arch::x86_64::*;

use super::hangul::{HANGUL_NFC_HOT, LATIN_NFD_HOT};
use super::stream::{emit_exp2_32, emit_keep_32, shift_up1, shift_up2};
use super::{b, ge_u8, in_range_u8};
use crate::dirty::*;
use crate::tables::*;

#[repr(align(16))]
struct Align16([u8; 16]);

#[repr(align(16))]
struct Align32([u8; 32]);

#[repr(align(16))]
struct Align48([u8; 48]);

/// Case-symmetric 32-entry Latin-1 (`C3 80..BF`) NFD tables indexed by `b1 & 31`:
/// `C3_NFD_BASE` holds uppercase ASCII base (`A..Z`, or `0` if calm); `C3_NFD_MARK` holds the
/// combining mark byte `0x80..=0xBF` (or `0` if calm). Slot 31 holds `Y + 0x88` for `ÿ` (`C3 BF`);
/// the kernel masks out `ß` (`C3 9F`) as the lone case-asymmetry.
const fn build_c3_nfd() -> (Align32, Align32) {
    let mut base = [0u8; 32];
    let mut mark = [0u8; 32];
    let mut k = 0usize;
    while k < 32 {
        // Use lowercase `C3 A0..BF` (`LATIN_NFD_UTF8[32 + k]`) so slot 31 gets `ÿ` (`y + CC 88`).
        let w = LATIN_NFD_UTF8[32 + k];
        if w > 1 {
            let bytes = w.to_le_bytes();
            assert!(bytes[1] == 0xCC);
            base[k] = bytes[0] & !0x20;
            mark[k] = bytes[2];
        }
        k += 1;
    }
    (Align32(base), Align32(mark))
}

const C3_NFD_BUILT: (Align32, Align32) = build_c3_nfd();
static C3_NFD_BASE: Align32 = C3_NFD_BUILT.0;
static C3_NFD_MARK: Align32 = C3_NFD_BUILT.1;

/// 6 Vietnamese vowels (`A=0, E=1, O=2, U=3, I=4, Y=5`) for `upper & 0xF0 == 0x40` / `0x50`.
/// Ordering `A, E, O, U` as `0..4` lets 2-mark Vietnamese index `VIET_2M_BASE_U` directly.
static VIET_VOWEL_HI4: Align16 = {
    let mut t = [0x80u8; 16];
    t[(b'A' & 15) as usize] = 0;
    t[(b'E' & 15) as usize] = 1;
    t[(b'I' & 15) as usize] = 4;
    t[(b'O' & 15) as usize] = 2;
    Align16(t)
};

static VIET_VOWEL_HI5: Align16 = {
    let mut t = [0x80u8; 16];
    t[(b'U' & 15) as usize] = 3;
    t[(b'Y' & 15) as usize] = 5;
    Align16(t)
};

/// Low-nibble LUT for the 6 Vietnamese `0x80..=0x8F` marks -> `mid in 0..6` (else `0x80`).
/// `0x9B` (horn) maps to `6`, `0xA3` (dot below) maps to `7`.
static VIET_MARK_HI8: Align16 = {
    let mut t = [0x80u8; 16];
    t[0x0] = 0; // 0x80 grave
    t[0x1] = 1; // 0x81 acute
    t[0x2] = 2; // 0x82 circumflex
    t[0x3] = 3; // 0x83 tilde
    t[0x6] = 4; // 0x86 breve
    t[0x9] = 5; // 0x89 hook above
    Align16(t)
};

/// Low-nibble LUT for the 4 Vietnamese `0x80..=0x8F` tone marks -> `toff` (`0, 2, 4, 6`, else `0x80`).
/// `0xA3` (dot below) maps to `8`.
static VIET_TONE_HI8: Align16 = {
    let mut t = [0x80u8; 16];
    t[0x1] = 0; // 0x81 acute
    t[0x0] = 2; // 0x80 grave
    t[0x9] = 4; // 0x89 hook above
    t[0x3] = 6; // 0x83 tilde
    Align16(t)
};

/// 48-entry `(vid << 3) | mid` tables for all 1-mark Vietnamese composites (`6 vowels x 8 marks`):
/// - `VIET_1M_B0`: `0` (no composite), `C3..C6` (2 B output `[B0, B1 + delta]`), or `BA/BB` (3 B output `[E1, B0, B1 + is_lower]`).
/// - `VIET_1M_B1`: uppercase last UTF-8 byte (`0x80..=0xBF`).
const fn build_viet_1m_tables() -> (Align48, Align48) {
    const VOWELS: [u8; 6] = *b"AEOUIY";
    const MARKS: [u8; 8] = [0x80, 0x81, 0x82, 0x83, 0x86, 0x89, 0x9B, 0xA3];
    let mut b0 = [0u8; 48];
    let mut b1 = [0u8; 48];
    let mut v = 0usize;
    while v < 6 {
        let mut m = 0usize;
        while m < 8 {
            let cp = compose_const(VOWELS[v] as u32, 0x0300 | (MARKS[m] & 63) as u32);
            let idx = (v << 3) | m;
            if cp != 0 {
                if cp < 0x800 {
                    b0[idx] = (0xC0 | (cp >> 6)) as u8;
                    b1[idx] = (0x80 | (cp & 63)) as u8;
                } else {
                    assert!(cp >= 0x1EA0 && cp <= 0x1EF9);
                    b0[idx] = (0x80 | ((cp >> 6) & 63)) as u8;
                    b1[idx] = (0x80 | (cp & 63)) as u8;
                }
            }
            m += 1;
        }
        v += 1;
    }
    (Align48(b0), Align48(b1))
}

const VIET_1M_BUILT: (Align48, Align48) = build_viet_1m_tables();
static VIET_1M_B0: Align48 = VIET_1M_BUILT.0;
static VIET_1M_B1: Align48 = VIET_1M_BUILT.1;

// Exhaustive compile-time proofs for every table in this module.
const _: () = {
    // 1. All 64 Latin-1 `C3 80..BF` entries match `LATIN_NFD_UTF8` (with `C3 9F` calm).
    let mut b1 = 0x80u8;
    while b1 < 0xC0 {
        let k = (b1 & 31) as usize;
        let w = LATIN_NFD_UTF8[(b1 & 63) as usize];
        assert!(w != 1); // No `C3` char has an NFKD-only compat decomposition.
        if b1 == 0x9F {
            assert!(w == 0);
        } else {
            let mk = C3_NFD_MARK.0[k];
            if mk == 0 {
                assert!(w == 0);
            } else {
                let base = C3_NFD_BASE.0[k] | (b1 & 0x20);
                let expected = (base as u32) | (0xCC << 8) | ((mk as u32) << 16);
                assert!(w == expected);
            }
        }
        b1 += 1;
    }

    // 2. Vietnamese `C4/C5` fast-path letters (`Ă/ă`, `Đ/đ`, `Ĩ/ĩ`, `Ũ/ũ`) match `LATIN_NFD_UTF8`.
    assert!(LATIN_NFD_UTF8[64 + (0x82 & 63)] == (b'A' as u32) | (0xCC << 8) | (0x86 << 16));
    assert!(LATIN_NFD_UTF8[64 + (0x83 & 63)] == (b'a' as u32) | (0xCC << 8) | (0x86 << 16));
    assert!(LATIN_NFD_UTF8[64 + (0x90 & 63)] == 0);
    assert!(LATIN_NFD_UTF8[64 + (0x91 & 63)] == 0);
    assert!(LATIN_NFD_UTF8[64 + (0xA8 & 63)] == (b'I' as u32) | (0xCC << 8) | (0x83 << 16));
    assert!(LATIN_NFD_UTF8[64 + (0xA9 & 63)] == (b'i' as u32) | (0xCC << 8) | (0x83 << 16));
    assert!(LATIN_NFD_UTF8[128 + (0xA8 & 63)] == (b'U' as u32) | (0xCC << 8) | (0x83 << 16));
    assert!(LATIN_NFD_UTF8[128 + (0xA9 & 63)] == (b'u' as u32) | (0xCC << 8) | (0x83 << 16));

    // 3. All 96 uppercase + lowercase 1-mark Vietnamese pairs match `compose_const` bit-for-bit.
    const VOWELS: [u8; 6] = *b"AEOUIY";
    const MARKS: [u8; 8] = [0x80, 0x81, 0x82, 0x83, 0x86, 0x89, 0x9B, 0xA3];
    let mut v = 0usize;
    while v < 6 {
        let mut m = 0usize;
        while m < 8 {
            let idx = (v << 3) | m;
            let o0 = VIET_1M_B0.0[idx];
            let o1_u = VIET_1M_B1.0[idx];
            let mut lower = 0u8;
            while lower < 2 {
                let a = VOWELS[v] | (lower << 5);
                let cp = compose_const(a as u32, 0x0300 | (MARKS[m] & 63) as u32);
                if o0 == 0 {
                    assert!(cp == 0);
                } else if (o0 & 0x40) != 0 {
                    // 2 B `C3..C6`
                    assert!(cp >= 0xC0 && cp < 0x800);
                    let delta = if o0 == 0xC3 { lower << 5 } else { lower };
                    assert!(o0 == (0xC0 | (cp >> 6)) as u8);
                    assert!(o1_u + delta == (0x80 | (cp & 63)) as u8);
                } else {
                    // 3 B `E1 BA/BB`
                    assert!(cp >= 0x1EA0 && cp <= 0x1EF9);
                    assert!(o0 == (0x80 | ((cp >> 6) & 63)) as u8);
                    assert!(o1_u + lower == (0x80 | (cp & 63)) as u8);
                }
                lower += 1;
            }
            m += 1;
        }
        v += 1;
    }

    // 4. `VIET_VOWEL_HI4/5`, `VIET_MARK_HI8`, `VIET_TONE_HI8` agree with `VIET_VOWEL_ID`/`VIET_TONE_OFF`.
    let mut ch = 0x40u8;
    while ch < 0x80 {
        let up = ch & !0x20;
        let vid = if (up & 0xF0) == 0x40 {
            VIET_VOWEL_HI4.0[(up & 15) as usize]
        } else if (up & 0xF0) == 0x50 {
            VIET_VOWEL_HI5.0[(up & 15) as usize]
        } else {
            0x80
        };
        let vid2 = if vid < 4 { vid } else { 0x80 };
        assert!(vid2 == VIET_VOWEL_ID.0[(ch & 31) as usize]);
        ch += 1;
    }
    let mut mk = 0x80u8;
    while mk < 0xC0 {
        let toff = if (mk & 0xF0) == 0x80 {
            VIET_TONE_HI8.0[(mk & 15) as usize]
        } else if mk == 0xA3 {
            8
        } else {
            0x80
        };
        assert!(toff == VIET_TONE_OFF.0[(mk & 63) as usize]);
        mk += 1;
    }
};

/// 48-entry vector lookup via 3x 16-byte `vpshufb`, given precomputed masked index vectors `(i0, i1, i2)`.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn lookup48(t0: __m256i, t1: __m256i, t2: __m256i, i0: __m256i, i1: __m256i, i2: __m256i) -> __m256i {
    _mm256_or_si256(
        _mm256_or_si256(_mm256_shuffle_epi8(t0, i0), _mm256_shuffle_epi8(t1, i1)),
        _mm256_shuffle_epi8(t2, i2),
    )
}

/// Core loop of the full-vector AVX2 Vietnamese + Latin-1 `NFC -> NFD/NFKD` streaming kernel
/// (32 B/iter via `EXP2_PACK`). Does not run `latin_nfd_exit_retract`; callers run it once on exit.
///
/// # Safety
/// Caller must guarantee `AVX2` and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
#[inline(never)]
pub(super) unsafe fn stream_viet_nfd_loop<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let mut i = *idx;

    let hot = &LATIN_NFD_HOT[COMPAT as usize];
    let col = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())) };
    let row = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())) };
    let zero = _mm256_setzero_si256();

    // Cross-block carries for chars straddling the 32 B boundary:
    // - `prev_b1_lo`: `lo` byte for lane `k+1` (bit 7 = 1 iff lane `k` was a rewritten 2 B or 3 B lead)
    // - `prev_vi2m`: `0xFF` iff lane `k` was a 2-mark Vietnamese `E1` lead (`3 B -> 5 B`)
    // - `prev_vi_m2`: `lo` byte for lane `k+2` (bit 7 = 1 iff lane `k` was any `E1 BA/BB` lead)
    let mut prev_b1_lo = zero;
    let mut prev_vi2m = zero;
    let mut prev_vi_m2 = zero;

    let mut d = dst.dst;
    let mut end = dst.end;

    while i + 34 <= len {
        if (end as usize - d as usize) < 80 {
            dst.dst = d;
            dst.grow(80);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `i + 34 <= len`, so `i..i+34` are all in bounds.
        let p = unsafe { ptr.add(i) };
        let v0 = unsafe { _mm256_loadu_si256(p.cast()) };
        let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
        let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };

        let copy_vec = _mm256_cmpeq_epi8(
            _mm256_and_si256(
                _mm256_shuffle_epi8(col, _mm256_and_si256(v0, b(0x0F))),
                _mm256_shuffle_epi8(row, _mm256_and_si256(_mm256_srli_epi16::<4>(v0), b(0x0F))),
            ),
            zero,
        );

        // 1. Vietnamese `E1 BA A0..E1 BB B9` (all 90 chars).
        let vi_lead = _mm256_and_si256(
            _mm256_cmpeq_epi8(v0, b(0xE1)),
            _mm256_or_si256(
                _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xBA)), ge_u8(v2, b(0xA0))),
                _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xBB)), _mm256_cmpgt_epi8(b(0xBA), v2)),
            ),
        );

        // 2. `C3` Latin-1 (all 64), `C6` horn (`Ơ/ơ/Ư/ư`), and Vietnamese `C4/C5` (`Ă/ă`, `Đ/đ`, `Ĩ/ĩ`, `Ũ/ũ`).
        let is_c3 = _mm256_cmpeq_epi8(v0, b(0xC3));
        let is_c6 = _mm256_cmpeq_epi8(v0, b(0xC6));
        let v1_even = _mm256_and_si256(v1, b(0xFE));
        let is_c6_o = _mm256_and_si256(is_c6, _mm256_cmpeq_epi8(v1_even, b(0xA0)));
        let is_c6_u = _mm256_and_si256(is_c6, in_range_u8(v1, 0xAF, 1));
        let is_c4 = _mm256_cmpeq_epi8(v0, b(0xC4));
        let is_c4_a = _mm256_and_si256(is_c4, _mm256_cmpeq_epi8(v1_even, b(0x82)));
        let is_c4_d = _mm256_and_si256(is_c4, _mm256_cmpeq_epi8(v1_even, b(0x90)));
        let is_c4_i = _mm256_and_si256(is_c4, _mm256_cmpeq_epi8(v1_even, b(0xA8)));
        let is_c5_u = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xC5)), _mm256_cmpeq_epi8(v1_even, b(0xA8)));

        let is_2b_spec = _mm256_or_si256(
            _mm256_or_si256(is_c6_o, is_c6_u),
            _mm256_or_si256(_mm256_or_si256(is_c4_a, is_c4_i), is_c5_u),
        );
        let ok_vec = _mm256_or_si256(
            _mm256_or_si256(copy_vec, vi_lead),
            _mm256_or_si256(_mm256_or_si256(is_c3, is_c4_d), is_2b_spec),
        );
        if _mm256_movemask_epi8(ok_vec) != -1i32 {
            break;
        }

        // Compute `E1 BA/BB` NFD via 3x `vpshufb` (loaded on demand so they never spill YMM registers).
        let vidx = _mm256_sub_epi8(
            _mm256_or_si256(
                _mm256_and_si256(_mm256_slli_epi16::<5>(v1), b(0x20)),
                _mm256_and_si256(_mm256_srli_epi16::<1>(v2), b(0x1F)),
            ),
            b(16),
        );
        let vnib = _mm256_and_si256(vidx, b(0x0F));
        let ge16 = _mm256_cmpgt_epi8(vidx, b(15));
        let ge32 = _mm256_cmpgt_epi8(vidx, b(31));
        let i0 = _mm256_or_si256(vnib, ge16);
        let i1 = _mm256_or_si256(vnib, _mm256_or_si256(_mm256_andnot_si256(ge16, b(0xFF)), ge32));
        let i2 = _mm256_or_si256(vnib, _mm256_andnot_si256(ge32, b(0xFF)));

        let vb0 = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(VIET_NFD_BASE.0.as_ptr().cast())) };
        let vb1 = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(VIET_NFD_BASE.0.as_ptr().add(16).cast())) };
        let vb2 = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(VIET_NFD_BASE.0.as_ptr().add(32).cast())) };
        let vi_lower = _mm256_and_si256(_mm256_slli_epi16::<5>(v2), b(0x20));
        let vi_base = _mm256_or_si256(lookup48(vb0, vb1, vb2, i0, i1, i2), vi_lower);

        let vm1_0 = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(VIET_NFD_M1.0.as_ptr().cast())) };
        let vm1_1 = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(VIET_NFD_M1.0.as_ptr().add(16).cast())) };
        let vm1_2 = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(VIET_NFD_M1.0.as_ptr().add(32).cast())) };
        let vi_m1 = lookup48(vm1_0, vm1_1, vm1_2, i0, i1, i2);

        let vm2_0 = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(VIET_NFD_M2.0.as_ptr().cast())) };
        let vm2_1 = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(VIET_NFD_M2.0.as_ptr().add(16).cast())) };
        let vm2_2 = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(VIET_NFD_M2.0.as_ptr().add(32).cast())) };
        let vi_m2 = _mm256_and_si256(vi_lead, lookup48(vm2_0, vm2_1, vm2_2, i0, i1, i2));
        let vi_2m = _mm256_andnot_si256(_mm256_cmpeq_epi8(vi_m1, b(0xCC)), vi_lead);

        // Compute `C3` NFD via 2x `vpshufb` (`b1 & 31`, masking out `ß = C3 9F`).
        let c3b0 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(C3_NFD_BASE.0.as_ptr().cast())) };
        let c3b1 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(C3_NFD_BASE.0.as_ptr().add(16).cast())) };
        let c3m0 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(C3_NFD_MARK.0.as_ptr().cast())) };
        let c3m1 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(C3_NFD_MARK.0.as_ptr().add(16).cast())) };
        let c3_hi = _mm256_cmpeq_epi8(_mm256_and_si256(v1, b(0x10)), b(0x10));
        let c3_nib = _mm256_and_si256(v1, b(0x0F));
        let c3_i0 = _mm256_or_si256(c3_nib, c3_hi);
        let c3_i1 = _mm256_or_si256(c3_nib, _mm256_andnot_si256(c3_hi, b(0xFF)));
        let not_ss = _mm256_andnot_si256(_mm256_cmpeq_epi8(v1, b(0x9F)), is_c3);
        let c3_mark = _mm256_and_si256(
            not_ss,
            _mm256_or_si256(_mm256_shuffle_epi8(c3m0, c3_i0), _mm256_shuffle_epi8(c3m1, c3_i1)),
        );
        let is_c3_dec = _mm256_cmpgt_epi8(zero, c3_mark);
        let c3_base = _mm256_or_si256(
            _mm256_or_si256(_mm256_shuffle_epi8(c3b0, c3_i0), _mm256_shuffle_epi8(c3b1, c3_i1)),
            _mm256_and_si256(v1, b(0x20)),
        );

        // Compute `C6` horn + `C4/C5` (`Ă/ă`, `Ĩ/ĩ`, `Ũ/ũ`) base and mark.
        let v1_bit0_l = _mm256_and_si256(_mm256_slli_epi16::<5>(v1), b(0x20));
        let u_horn_l = _mm256_xor_si256(v1_bit0_l, b(0x20)); // `AF` -> `U`, `B0` -> `u`
        let spec_base = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_and_si256(is_c6_o, _mm256_or_si256(b(b'O'), v1_bit0_l)),
                _mm256_and_si256(is_c6_u, _mm256_or_si256(b(b'U'), u_horn_l)),
            ),
            _mm256_or_si256(
                _mm256_and_si256(is_c4_a, _mm256_or_si256(b(b'A'), v1_bit0_l)),
                _mm256_or_si256(
                    _mm256_and_si256(is_c4_i, _mm256_or_si256(b(b'I'), v1_bit0_l)),
                    _mm256_and_si256(is_c5_u, _mm256_or_si256(b(b'U'), v1_bit0_l)),
                ),
            ),
        );
        let spec_mark = _mm256_or_si256(
            _mm256_and_si256(_mm256_or_si256(is_c6_o, is_c6_u), b(0x9B)),
            _mm256_or_si256(
                _mm256_and_si256(is_c4_a, b(0x86)),
                _mm256_and_si256(_mm256_or_si256(is_c4_i, is_c5_u), b(0x83)),
            ),
        );

        // Merge all 2 B and 3 B rewrites into unified per-lane `(lead_base, b1_lo, vi_m2, is2)`.
        let is_2b_dec = _mm256_or_si256(is_c3_dec, is_2b_spec);
        let lat_base = _mm256_blendv_epi8(c3_base, spec_base, is_2b_spec);
        let lat_mark = _mm256_or_si256(c3_mark, spec_mark);

        let is_lead = _mm256_or_si256(is_2b_dec, vi_lead);
        let lead_base = _mm256_blendv_epi8(lat_base, vi_base, vi_lead);
        let b1_lo = _mm256_blendv_epi8(lat_mark, vi_m1, vi_lead);

        let b1_sh1 = shift_up1(b1_lo, prev_b1_lo);
        let vi2m_sh1 = shift_up1(vi_2m, prev_vi2m);
        let m2_sh2 = shift_up2(vi_m2, prev_vi_m2);
        prev_b1_lo = b1_lo;
        prev_vi2m = vi_2m;
        prev_vi_m2 = vi_m2;

        // Every rewritten `lo` byte at `k+1` (`b1_sh1`) and `k+2` (`m2_sh2`) has bit 7 = 1 (`0x80..0xCC`),
        // so it doubles directly as the `blendv` mask!
        let lo = _mm256_blendv_epi8(
            _mm256_blendv_epi8(_mm256_blendv_epi8(v0, lead_base, is_lead), b1_sh1, b1_sh1),
            m2_sh2,
            m2_sh2,
        );
        // Every 2-byte lane emits `[lo, 0xCC]`, so `hi` is the constant `0xCC` across the entire block!
        let is2_mask = _mm256_movemask_epi8(_mm256_or_si256(is_2b_dec, _mm256_or_si256(vi_2m, vi2m_sh1))) as u32;
        // SAFETY: at least 80 B are reserved at `d`.
        d = unsafe { emit_exp2_32(lo, b(0xCC), is2_mask, d) };
        i += 32;
    }

    dst.dst = d;
    *idx = i;
}

/// Full-vector AVX2 Vietnamese + Latin-1 `NFC -> NFD/NFKD` streaming kernel entry point.
///
/// # Safety
/// Caller must guarantee `AVX2` and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_viet_nfd_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let start_i = *idx;
    unsafe { stream_viet_nfd_loop::<COMPAT>(bytes, idx, dst) };
    let (i, d) = unsafe { latin_nfd_exit_retract(bytes, start_i, *idx, dst.dst) };
    dst.dst = d;
    *idx = i;
}

/// Core loop of the full-vector AVX2 Vietnamese `NFD -> NFC/NFKC` streaming kernel:
/// fixed 28 B/iter stride (`q = i - 4`, owning lanes `4..32`), composing all 60 two-mark Vietnamese
/// clusters (`5 B -> 3 B`) and all 72 one-mark Vietnamese composites (`3 B -> 2/3 B`) with zero
/// scalar drain loop via `HANGUL_NFC_PACK8`. Constant `i += 28` eliminates loop-carried latency on `i`.
/// Does not run `latin_nfc_exit_retract`; the caller (`stream_latin_nfc_avx2`) runs it once on exit.
///
/// # Safety
/// Caller must guarantee `AVX2`, `*idx >= 4` on a UTF-8 boundary, and `bytes[*idx] != 0xCC`.
#[target_feature(enable = "avx2")]
#[inline(never)]
pub(super) unsafe fn stream_viet_nfc_loop<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const OWN_28: u32 = !0xFu32;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let mut i = *idx;

    let hot = &HANGUL_NFC_HOT[COMPAT as usize];
    let col = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())) };
    let row = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())) };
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
        // SAFETY: `4 <= i` and `i + 32 <= len`, so `i-4..i+32` are all in bounds.
        let q = unsafe { ptr.add(i - 4) };
        let v = unsafe { _mm256_loadu_si256(q.cast()) };
        let p1 = unsafe { _mm256_loadu_si256(q.add(1).cast()) };
        let p2 = unsafe { _mm256_loadu_si256(q.add(2).cast()) };
        let p3 = unsafe { _mm256_loadu_si256(q.add(3).cast()) };
        let p4 = unsafe { _mm256_loadu_si256(q.add(4).cast()) };

        let copy_vec = _mm256_cmpeq_epi8(
            _mm256_and_si256(
                _mm256_shuffle_epi8(col, _mm256_and_si256(v, b(0x0F))),
                _mm256_shuffle_epi8(row, _mm256_and_si256(_mm256_srli_epi16::<4>(v), b(0x0F))),
            ),
            zero,
        );
        let cc_vec = _mm256_cmpeq_epi8(v, b(0xCC));
        let p1_cc = _mm256_cmpeq_epi8(p1, b(0xCC));
        let p3_cc = _mm256_cmpeq_epi8(p3, b(0xCC));
        let is_ascii = _mm256_cmpgt_epi8(v, b(-1i8 as u8));
        // Classify bases directly from `p1_cc` (`q+1`) and `p3_cc` (`q+3`) so lanes `29..32` see
        // their full 5-byte lookahead and vector blends match scalar masks bit-for-bit.
        let base2_v = _mm256_and_si256(_mm256_and_si256(p1_cc, p3_cc), is_ascii);
        let base1_v = _mm256_and_si256(_mm256_andnot_si256(p3_cc, p1_cc), is_ascii);
        let b1_base = _mm256_movemask_epi8(base1_v) as u32;
        let b2_base = _mm256_movemask_epi8(base2_v) as u32;
        let is_cc = _mm256_movemask_epi8(cc_vec) as u32;
        let copyable = _mm256_movemask_epi8(copy_vec) as u32;
        let bad_all = !(copyable | is_cc);

        // Classify ASCII vowel `v` -> `vid in 0..6` (`A=0, E=1, O=2, U=3, I=4, Y=5`), else `0x80`.
        let vh4 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(VIET_VOWEL_HI4.0.as_ptr().cast())) };
        let vh5 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(VIET_VOWEL_HI5.0.as_ptr().cast())) };
        let up = _mm256_and_si256(v, b(!0x20u8));
        let up_hi = _mm256_and_si256(up, b(0xF0));
        let up_lo = _mm256_and_si256(up, b(0x0F));
        let is_hi4 = _mm256_cmpeq_epi8(up_hi, b(0x40));
        let is_hi5 = _mm256_cmpeq_epi8(up_hi, b(0x50));
        let vid = _mm256_blendv_epi8(
            _mm256_blendv_epi8(b(0x80), _mm256_shuffle_epi8(vh5, up_lo), is_hi5),
            _mm256_shuffle_epi8(vh4, up_lo),
            is_hi4,
        );
        let is_lower_bit = _mm256_and_si256(_mm256_srli_epi16::<5>(v), b(1));

        // --- 1-mark Vietnamese (`[a, CC, p2]` -> 2 B `C3..C6` or 3 B `E1 BA/BB`) ---
        let mh8 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(VIET_MARK_HI8.0.as_ptr().cast())) };
        let p2_hi8 = _mm256_cmpeq_epi8(_mm256_and_si256(p2, b(0xF0)), b(0x80));
        let mid = _mm256_blendv_epi8(
            _mm256_blendv_epi8(
                _mm256_blendv_epi8(b(0x80), b(7), _mm256_cmpeq_epi8(p2, b(0xA3))),
                b(6),
                _mm256_cmpeq_epi8(p2, b(0x9B)),
            ),
            _mm256_shuffle_epi8(mh8, _mm256_and_si256(p2, b(0x0F))),
            p2_hi8,
        );
        let vm_ok = _mm256_cmpgt_epi8(_mm256_or_si256(vid, mid), b(-1i8 as u8));
        let idx1 = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16::<3>(vid), b(0x38)),
            _mm256_and_si256(mid, b(7)),
        );
        let n1 = _mm256_and_si256(idx1, b(0x0F));
        let g16 = _mm256_cmpgt_epi8(idx1, b(15));
        let g32 = _mm256_cmpgt_epi8(idx1, b(31));
        let k0 = _mm256_or_si256(n1, g16);
        let k1 = _mm256_or_si256(n1, _mm256_or_si256(_mm256_andnot_si256(g16, b(0xFF)), g32));
        let k2 = _mm256_or_si256(n1, _mm256_andnot_si256(g32, b(0xFF)));

        let b0_t0 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(VIET_1M_B0.0.as_ptr().cast())) };
        let b0_t1 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(VIET_1M_B0.0.as_ptr().add(16).cast())) };
        let b0_t2 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(VIET_1M_B0.0.as_ptr().add(32).cast())) };
        let o0_1m = _mm256_and_si256(vm_ok, lookup48(b0_t0, b0_t1, b0_t2, k0, k1, k2));

        let b1_t0 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(VIET_1M_B1.0.as_ptr().cast())) };
        let b1_t1 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(VIET_1M_B1.0.as_ptr().add(16).cast())) };
        let b1_t2 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(VIET_1M_B1.0.as_ptr().add(32).cast())) };
        let o1_1m_u = lookup48(b1_t0, b1_t1, b1_t2, k0, k1, k2);
        let is_c3 = _mm256_cmpeq_epi8(o0_1m, b(0xC3));
        let o1_delta = _mm256_blendv_epi8(
            is_lower_bit,
            _mm256_and_si256(_mm256_slli_epi16::<5>(is_lower_bit), b(0x20)),
            is_c3,
        );
        let o1_1m = _mm256_add_epi8(o1_1m_u, o1_delta);
        let is_1m_valid = _mm256_movemask_epi8(o0_1m) as u32;
        let is_1m_3b_vec = _mm256_and_si256(
            _mm256_cmpgt_epi8(zero, o0_1m),
            _mm256_cmpeq_epi8(_mm256_and_si256(o0_1m, b(0x40)), zero),
        );
        let is_1m_3b = _mm256_movemask_epi8(is_1m_3b_vec) as u32;

        // --- 2-mark Vietnamese (`[a, CC, p2, CC, p4]` -> 3 B `E1 BA/BB b2`) ---
        let th8 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(VIET_TONE_HI8.0.as_ptr().cast())) };
        let v2m_bu = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(VIET_2M_BASE_U.0.as_ptr().cast())) };
        let dot_first = _mm256_cmpeq_epi8(p2, b(0xA3));
        let shape = _mm256_blendv_epi8(p2, p4, dot_first);
        let tone = _mm256_blendv_epi8(p4, p2, dot_first);
        let is_horn_p2 = _mm256_cmpeq_epi8(p2, b(0x9B));
        let bad_order = _mm256_or_si256(
            _mm256_and_si256(dot_first, _mm256_cmpeq_epi8(p4, b(0x9B))),
            _mm256_andnot_si256(_mm256_or_si256(dot_first, is_horn_p2), _mm256_cmpeq_epi8(p4, b(0xA3))),
        );
        let sid = _mm256_blendv_epi8(
            _mm256_blendv_epi8(
                _mm256_blendv_epi8(b(0x80), b(2), _mm256_cmpeq_epi8(shape, b(0x9B))),
                b(1),
                _mm256_cmpeq_epi8(shape, b(0x86)),
            ),
            zero,
            _mm256_cmpeq_epi8(shape, b(0x82)),
        );
        let tone_hi8 = _mm256_cmpeq_epi8(_mm256_and_si256(tone, b(0xF0)), b(0x80));
        let toff = _mm256_blendv_epi8(
            _mm256_blendv_epi8(b(0x80), b(8), _mm256_cmpeq_epi8(tone, b(0xA3))),
            _mm256_shuffle_epi8(th8, _mm256_and_si256(tone, b(0x0F))),
            tone_hi8,
        );
        let vid2 = _mm256_or_si256(vid, _mm256_cmpgt_epi8(vid, b(3)));
        let idx2m = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16::<2>(sid), b(0x0C)),
            _mm256_and_si256(vid2, b(3)),
        );
        let bu = _mm256_shuffle_epi8(v2m_bu, idx2m);
        let ok_2m_vec = _mm256_andnot_si256(
            bad_order,
            _mm256_cmpgt_epi8(
                _mm256_or_si256(_mm256_or_si256(vid2, sid), _mm256_or_si256(toff, bu)),
                b(-1i8 as u8),
            ),
        );
        let is_2m_valid = _mm256_movemask_epi8(ok_2m_vec) as u32;

        let u = _mm256_add_epi8(_mm256_add_epi8(bu, toff), is_lower_bit);
        let v2_b1 = _mm256_sub_epi8(b(0xBA), _mm256_cmpgt_epi8(u, b(63)));
        let v2_b2 = _mm256_or_si256(_mm256_and_si256(u, b(0x3F)), b(0x80));

        // Mark every byte of an invalid 1-mark or 2-mark cluster as `bad` (and catch orphan `CC`
        // bytes via `bad_cc`) so any invalid cluster straddling from lanes `0..4` stops `own` at
        // lane `4` (`0` bytes emitted) before `latin_nfc_exit_retract` rewinds it.
        let bad_cc = is_cc & !((b1_base << 1) | (b2_base << 1) | (b2_base << 3));
        let bad_b1 = b1_base & !is_1m_valid;
        let bad_b2 = b2_base & (!is_2m_valid | (is_cc >> 5));
        let bad = (bad_all
            | bad_cc
            | bad_b1
            | (bad_b1 << 1)
            | (bad_b1 << 2)
            | bad_b2
            | (bad_b2 << 1)
            | (bad_b2 << 2)
            | (bad_b2 << 3)
            | (bad_b2 << 4))
            & OWN_28;

        let own = if bad == 0 {
            OWN_28
        } else {
            OWN_28 & ((1u32 << bad.trailing_zeros()) - 1)
        };
        let base1_3b = _mm256_and_si256(base1_v, is_1m_3b_vec);
        let base_any = _mm256_or_si256(base1_v, base2_v);
        let base_e1 = _mm256_or_si256(base2_v, base1_3b);

        let out_k0 = _mm256_blendv_epi8(o0_1m, b(0xE1), base_e1);
        let out_k1 = _mm256_blendv_epi8(_mm256_blendv_epi8(o1_1m, o0_1m, base1_3b), v2_b1, base2_v);
        let out_k2 = _mm256_blendv_epi8(o1_1m, v2_b2, base2_v);

        let k1_up1 = shift_up1(out_k1, zero);
        let m_up1 = shift_up1(base_any, zero);
        let k2_up2 = shift_up2(out_k2, zero);
        let m_up2 = shift_up2(base_e1, zero);

        let out = _mm256_blendv_epi8(
            _mm256_blendv_epi8(_mm256_blendv_epi8(v, out_k0, base_any), k1_up1, m_up1),
            k2_up2,
            m_up2,
        );
        let m1_2b = b1_base & !is_1m_3b;
        let drop = (m1_2b << 2) | (b2_base << 3) | (b2_base << 4);
        let keep = own & !drop;
        // SAFETY: at least 48 B are reserved at `d`.
        d = unsafe { emit_keep_32(out, keep, d) };

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 4;
            break;
        }
        i += 28;
    }

    dst.dst = d;
    *idx = i;
}
