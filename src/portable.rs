//! Portable 64-bit SWAR engine: non-SIMD targets, short strings, and SIMD tails.

use alloc::borrow::Cow;
use alloc::string::String;

use crate::dirty::*;
use crate::tables::*;

const H: u64 = 0x8080_8080_8080_8080;
const L: u64 = 0x0101_0101_0101_0101;
const V6: u64 = 0x3F3F_3F3F_3F3F_3F3F;

#[inline(always)]
pub(crate) unsafe fn read_u64_le(bytes: &[u8], i: usize) -> u64 {
    u64::from_le(unsafe { (bytes.as_ptr().add(i) as *const u64).read_unaligned() })
}

/// Loads `rem` bytes (`1..=7`) from `p` into a zero-padded little-endian `u64` without reading
/// outside `[p, p + rem)`. Branchless within `4..=7` and `1..=3` (overlapped `u32` / 3-byte read).
#[inline(always)]
pub(crate) unsafe fn load_partial_u64(p: *const u8, rem: usize) -> u64 {
    debug_assert!((1..=7).contains(&rem));
    if rem >= 4 {
        let lo = u32::from_le(unsafe { (p as *const u32).read_unaligned() }) as u64;
        let hi = u32::from_le(unsafe { (p.add(rem - 4) as *const u32).read_unaligned() }) as u64;
        lo | (hi << ((rem - 4) * 8))
    } else {
        let b0 = unsafe { *p } as u64;
        let b1 = unsafe { *p.add(rem >> 1) } as u64;
        let b2 = unsafe { *p.add(rem - 1) } as u64;
        b0 | (b1 << ((rem >> 1) * 8)) | (b2 << ((rem - 1) * 8))
    }
}

/// Maskless 3-op SWAR zero-lane core: bit 7 of lane `k` is 1 iff byte `k` == 0 (for all `0..=255`).
/// Bits `0..=6` are arbitrary; safe to combine with `&`/`|`/`!` before a final `& H` (e.g. `leads`).
/// Combines multi-byte exact/masked tests via `zero_lane_raw((w0 ^ K0) | (w1 ^ K1) | (w2 ^ K2))`!
#[inline(always)]
pub(crate) const fn zero_lane_raw(x: u64) -> u64 {
    (H | (x >> 1)).wrapping_sub(x)
}

/// Maskless 4-op SWAR zero-lane test: bit 7 is 1 iff byte lane == 0 (for all `0..=255`), bits 0..6 = 0.
#[inline(always)]
pub(crate) const fn zero_lane(x: u64) -> u64 {
    zero_lane_raw(x) & H
}

/// For lanes known `< 64`: bit 7 is 1 iff `x < a` (`a <= 64`).
/// Power-of-two aligned thresholds (`0x10`, `0x20`, `0x30`) use pure shifts with zero 64-bit constants.
#[inline(always)]
const fn lt_7(x: u64, a: u8) -> u64 {
    if a == 0x10 {
        !((x << 2) | (x << 3))
    } else if a == 0x20 {
        !(x << 2)
    } else if a == 0x30 {
        !((x << 2) & (x << 3))
    } else {
        !x.wrapping_add(L * (128 - a) as u64)
    }
}

/// For lanes known `< 64`: bit 7 is 1 iff `x >= a` (`a <= 64`).
/// Power-of-two aligned thresholds (`0x10`, `0x20`, `0x30`) use pure shifts with zero 64-bit constants.
#[inline(always)]
const fn ge_7(x: u64, a: u8) -> u64 {
    if a == 0x10 {
        (x << 2) | (x << 3)
    } else if a == 0x20 {
        x << 2
    } else if a == 0x30 {
        (x << 2) & (x << 3)
    } else {
        x.wrapping_add(L * (128 - a) as u64)
    }
}

/// For lanes known `< 64`: bit 7 is 1 iff `x < a || x >= b` (OUTSIDE `[a, b)`, `0 <= a < b <= 64`).
///
/// Uses Knuth TAOCP 7.1.3 Ex. 99 2-op XOR+ADD `(x ^ a) + (128 - len)` whenever `a` is aligned to
/// `len.next_power_of_two()` (latency 2, 2 ops!), pure shifts for `0x10..0x20` / `0x20..0x30`,
/// and parallel `lt_7(x, a) | ge_7(x, b)` (latency 2) for unaligned intervals.
#[inline(always)]
const fn out_7(x: u64, a: u8, b: u8) -> u64 {
    let len = b - a;
    if a == 0x10 && b == 0x20 {
        !(!(x << 2) & (x << 3))
    } else if a == 0x20 && b == 0x30 {
        !((x << 2) & !(x << 3))
    } else if (a & (len.next_power_of_two() - 1)) == 0 {
        (x ^ (L * a as u64)).wrapping_add(L * (128 - len) as u64)
    } else {
        lt_7(x, a) | ge_7(x, b)
    }
}

/// For lanes known `< 64`: bit 7 is 1 iff `a <= x < b` (`0 <= a < b <= 64`).
#[inline(always)]
const fn in_7(x: u64, a: u8, b: u8) -> u64 {
    let len = b - a;
    if a == 0x10 && b == 0x20 {
        !(x << 2) & (x << 3)
    } else if a == 0x20 && b == 0x30 {
        (x << 2) & !(x << 3)
    } else if (a & (len.next_power_of_two() - 1)) == 0 {
        !(x ^ (L * a as u64)).wrapping_add(L * (128 - len) as u64)
    } else {
        ge_7(x, a) & lt_7(x, b)
    }
}

/// Knuth TAOCP 7.1.3 Exercise 99 heterogeneous multi-byte matcher: tests up to 8 independent
/// per-byte conditions `(b_j ^ a_j) < len_j` in a single `u64` with 5 bitwise ops and 0 branches.
#[inline(always)]
const fn knuth_ex99_match(w: u64, a: u64, c: u64, mask_lo: u64, mask_hi: u64) -> bool {
    let y = w ^ a;
    ((((y & mask_lo).wrapping_add(c)) | y) & mask_hi) == 0
}

// Exhaustive compile-time proof of all Knuth SWAR primitives (including zero inter-lane carries
// across packed 8-lane words) and branchless `utf8_char_len`.
const _: () = {
    let mut x = 0u64;
    while x < 64 {
        let w = x * L;
        assert!((lt_7(w, 0x10) & H != 0) == (x < 0x10));
        assert!((lt_7(w, 0x20) & H != 0) == (x < 0x20));
        assert!((lt_7(w, 0x30) & H != 0) == (x < 0x30));
        assert!((ge_7(w, 0x10) & H != 0) == (x >= 0x10));
        assert!((ge_7(w, 0x20) & H != 0) == (x >= 0x20));
        assert!((ge_7(w, 0x30) & H != 0) == (x >= 0x30));
        // Shift-specialized, Knuth Ex. 99 aligned, and general unaligned intervals:
        assert!((in_7(w, 0x10, 0x20) & H != 0) == (x >= 0x10 && x < 0x20));
        assert!((in_7(w, 0x20, 0x30) & H != 0) == (x >= 0x20 && x < 0x30));
        assert!((in_7(w, 0x24, 0x30) & H != 0) == (x >= 0x24 && x < 0x30));
        assert!((in_7(w, 0x10, 0x1B) & H != 0) == (x >= 0x10 && x < 0x1B));
        assert!((in_7(w, 0x08, 0x0D) & H != 0) == (x >= 0x08 && x < 0x0D));
        assert!((in_7(w, 0x38, 0x3B) & H != 0) == (x >= 0x38 && x < 0x3B));
        assert!((in_7(w, 0x24, 0x2A) & H != 0) == (x >= 0x24 && x < 0x2A));
        assert!((in_7(w, 0x0F, 0x16) & H != 0) == (x >= 0x0F && x < 0x16));
        assert!((out_7(w, 0x16, 0x2E) & H != 0) == (x < 0x16 || x >= 0x2E));
        assert!((out_7(w, 0x0B, 0x31) & H != 0) == (x < 0x0B || x >= 0x31));
        x += 1;
    }
    // Verify mixed-lane packed word (no inter-lane carry pollution in general `out_7`):
    let mixed = 0x3F_2A_29_24_23_10_0F_00u64;
    assert!((in_7(mixed, 0x24, 0x2A) & H) == 0x00_00_80_80_00_00_00_00u64);
    assert!((out_7(mixed, 0x16, 0x2E) & H) == 0x80_00_00_00_00_80_80_80u64);
    // Verify branchless `utf8_char_len` across all valid UTF-8 lead bytes:
    let mut b = 0u32;
    while b <= 0xF7 {
        let len = (b as u8).leading_ones() as usize;
        let cl = if len == 0 { 1 } else { len };
        if b < 0x80 {
            assert!(cl == 1);
        } else if b >= 0xC2 && b < 0xE0 {
            assert!(cl == 2);
        } else if b >= 0xE0 && b < 0xF0 {
            assert!(cl == 3);
        } else if b >= 0xF0 {
            assert!(cl == 4);
        }
        b += 1;
    }
};

/// For lanes known `< 64`: bit 7 is 1 iff `x != a` (`a < 64`).
#[inline(always)]
const fn ne_6(x: u64, a: u8) -> u64 {
    (x ^ (L * a as u64)).wrapping_add(L * 0x7F)
}

/// For lanes known `< 64`: bit 7 is 1 iff `x == a` (`a < 64`).
#[inline(always)]
const fn eq_6(x: u64, a: u8) -> u64 {
    !ne_6(x, a)
}

/// Stage-1 SWAR hot-lead mask for NFC (`COMPAT=false`) / NFKC (`COMPAT=true`).
/// Bit 7 of lane `k` is 1 iff byte `k` is a UTF-8 lead byte outside the Stage-1 calm set.
#[inline(always)]
pub(crate) const fn hot_stage1_nfc<const COMPAT: bool>(w: u64) -> u64 {
    let leads = w & (w << 1) & H;
    let v = w & V6;
    let c_lo = if COMPAT {
        // NFKC calm: `C3`, `D0..D1`, `D3..D4` (Knuth Ex. 99 3-op aligned `0x10..0x15`)
        eq_6(v, 0x03) | (in_7(v, 0x10, 0x15) & ne_6(v, 0x12))
    } else {
        // NFC calm: `C2..CB`, `CF..D1`, `D3..D5`
        lt_7(v, 0x0C) | (in_7(v, 0x0F, 0x16) & ne_6(v, 0x12))
    };
    // Both NFC & NFKC calm: `E4..E9`, `EB..EE`
    let c_hi = in_7(v, 0x24, 0x2F) & ne_6(v, 0x2A);
    leads & !(c_lo | c_hi)
}

/// Stage-1 SWAR hot-lead mask for NFD (`COMPAT=false`) / NFKD (`COMPAT=true`).
#[inline(always)]
pub(crate) const fn hot_stage1_nfd<const COMPAT: bool>(w: u64) -> u64 {
    let leads = w & (w << 1) & H;
    let v = w & V6;
    let calm = if COMPAT {
        // NFKD calm: `E4..E9`
        in_7(v, 0x24, 0x2A)
    } else {
        // NFD calm: `C2`, `E4..E9`
        eq_6(v, 0x02) | in_7(v, 0x24, 0x2A)
    };
    leads & !calm
}

/// Branchless UTF-8 lead-byte length (`1..=4`) via `leading_ones` (`lzcnt`/`clz`).
#[inline(always)]
pub(crate) fn utf8_char_len(b0: u8) -> usize {
    let n = b0.leading_ones() as usize;
    if n == 0 { 1 } else { n }
}

/// Exact scalar Stage-2 hit check for NFC / NFD / NFKC / NFKD at lead byte `bytes[i] == b0`.
#[inline(always)]
pub(crate) fn is_stage2_hit<const NFD: bool, const COMPAT: bool>(bytes: &[u8], i: usize, b0: u8) -> bool {
    let hot_bits = match (NFD, COMPAT) {
        (false, false) => HOT_BITS_NFC,
        (true, false) => HOT_BITS_NFD,
        (false, true) => HOT_BITS_NFKC,
        (true, true) => HOT_BITS_NFKD,
    };
    if ((hot_bits >> (b0 & 63)) & 1) == 0 {
        return false;
    }
    // SAFETY: `i` is a valid UTF-8 lead byte in `bytes`.
    unsafe {
        if NFD && (b0 == 0xEB || b0 == 0xEC) {
            return true;
        }
        let b1 = *bytes.get_unchecked(i + 1);
        if COMPAT {
            let off_2b = if NFD {
                OFF_NFKD_2B_HOT_BITS
            } else {
                OFF_NFKC_2B_HOT_BITS
            };
            if b0 < 0xE0 {
                let idx = (b0 & 31) as usize;
                return ((read_u64(off_2b + idx * 8) >> (b1 & 63)) & 1) != 0;
            }
            if NFD && ((b0 == 0xEA && b1 >= 0xB0) || (b0 == 0xED && b1 <= 0x9E)) {
                return true;
            }
            let b2 = *bytes.get_unchecked(i + 2);
            if b0 == 0xE2 {
                let m = (b1 & 63) as usize;
                if m == 0 {
                    return ((NFKC_E2_80_BITS >> (b2 & 63)) & 1) != 0;
                }
                let lo = *DATA
                    .0
                    .get_unchecked((if NFD { OFF_NFKD_E2_LO } else { OFF_NFKC_E2_LO }) + m);
                let len = *DATA
                    .0
                    .get_unchecked((if NFD { OFF_NFKD_E2_LEN } else { OFF_NFKC_E2_LEN }) + m);
                return b2.wrapping_sub(lo) <= len;
            }
            if b0 == 0xEF {
                return b1 >= 0xA4 && !(b1 == 0xB8 && b2 < 0x90);
            }
            if b0 == 0xF0 {
                if b1 == 0x9F {
                    return b2.wrapping_sub(0x84) <= 5 || b2 == 0xAF;
                }
                let m = (b1 & 63) as usize;
                let lo = *DATA
                    .0
                    .get_unchecked((if NFD { OFF_NFKD_F0_LO } else { OFF_NFKC_F0_LO }) + m);
                let len = *DATA
                    .0
                    .get_unchecked((if NFD { OFF_NFKD_F0_LEN } else { OFF_NFKC_F0_LEN }) + m);
                return b2.wrapping_sub(lo) <= len;
            }
            let off_g = if NFD { OFF_NFKD_G } else { OFF_NFKC_G };
            let off_v = if NFD { OFF_NFKD_V } else { OFF_NFKC_V };
            let off_hb = if NFD { OFF_NFKD_HOT_BITS } else { OFF_NFKC_HOT_BITS };
            let g = *DATA.0.get_unchecked(off_g + (b0 & 63) as usize);
            let slot = (g.wrapping_add(b1) & 127) as usize;
            if *DATA.0.get_unchecked(off_v + slot) != b0 {
                return false;
            }
            return ((read_u64(off_hb + slot * 8) >> (b2 & 63)) & 1) != 0;
        }
        if NFD && ((b0 == 0xEA && b1 >= 0xB0) || (b0 == 0xED && b1 <= 0x9E)) {
            return true;
        }
        let off_g = if NFD { OFF_NFD_G } else { OFF_G };
        let off_v = if NFD { OFF_NFD_V } else { OFF_V };
        let g = *DATA.0.get_unchecked(off_g + (b0 & 63) as usize);
        let (slot, next) = if b0 >= 0xE0 {
            let b2 = *bytes.get_unchecked(i + 2);
            ((g.wrapping_add(b1) & 127) as usize, b2)
        } else {
            ((g & 127) as usize, b1)
        };
        if *DATA.0.get_unchecked(off_v + slot) != b0 {
            return false;
        }
        if NFD {
            ((read_u64(OFF_NFD_HOT_BITS + slot * 8) >> (next & 63)) & 1) != 0
        } else {
            let lo = *DATA.0.get_unchecked(OFF_LO + slot);
            let len = *DATA.0.get_unchecked(OFF_LEN + slot);
            next.wrapping_sub(lo) <= len
        }
    }
}

#[inline(always)]
fn is_e0_calm_next<const COMPAT: bool, const NFD: bool>(bytes: &[u8], next: usize) -> bool {
    let len = bytes.len();
    if next >= len {
        return true;
    }
    let b0 = unsafe { *bytes.get_unchecked(next) };
    if b0 < 0x80 {
        return true;
    }
    if b0 != 0xE0 {
        return false;
    }
    // SAFETY: `b0 == 0xE0` in valid UTF-8 guarantees `next + 2 < len`.
    let b1 = unsafe { *bytes.get_unchecked(next + 1) };
    let b2 = unsafe { *bytes.get_unchecked(next + 2) };
    match b1 {
        0xA4 => {
            if NFD {
                b2 != 0xA9 && b2 != 0xB1 && b2 != 0xB4 && b2 != 0xBC
            } else {
                b2 != 0xBC
            }
        }
        0xA6 | 0xAC => b2 != 0xBC && (NFD || b2 != 0xBE),
        0xA8 => b2 != 0xB3 && b2 != 0xB6 && b2 != 0xBC,
        0xAA | 0xB0 | 0xB2 => b2 != 0xBC,
        0xAE => b2 != if NFD { 0x94 } else { 0xBE },
        0xB4 => b2 != 0xBB && b2 != 0xBC && (NFD || b2 != 0xBE),
        0xB6 => true,
        0xB8 | 0xBA => b2.wrapping_sub(0xB8) > 2 && (!COMPAT || b2 != 0xB3),
        0xB9 => b2.wrapping_sub(0x88) > 3,
        0xBB => b2.wrapping_sub(0x88) > 3 && (!COMPAT || b2.wrapping_sub(0x9C) > 1),
        _ => false,
    }
}

/// Returns `true` iff the char immediately before `pos` is ASCII (or start of string) or an `E0`
/// char on page `want_b1` that is NFC-calm & `!has_decomp` (and inert when `REQUIRE_INERT`).
#[inline(always)]
fn prev_e0_ok<const REQUIRE_INERT: bool>(bytes: &[u8], pos: usize, want_b1: u8) -> bool {
    if pos == 0 {
        return true;
    }
    let pb2 = unsafe { *bytes.get_unchecked(pos - 1) };
    if pb2 < 0x80 {
        return true;
    }
    if pos < 3
        || unsafe { *bytes.get_unchecked(pos - 3) } != 0xE0
        || unsafe { *bytes.get_unchecked(pos - 2) } != want_b1
    {
        return false;
    }
    match want_b1 {
        0xA4 => {
            pb2 != 0xA9
                && pb2 != 0xB1
                && pb2 != 0xB4
                && pb2 != 0xBC
                && (!REQUIRE_INERT || (pb2 != 0xA8 && pb2 != 0xB0 && pb2 != 0xB3))
        }
        0xA6 | 0xAC => pb2 != 0xBC && pb2 != 0xBE,
        0xA8 => pb2 != 0xB3 && pb2 != 0xB6 && pb2 != 0xBC,
        0xAA | 0xB0 => pb2 != 0xBC,
        0xB2 => pb2 != 0xBC && (!REQUIRE_INERT || pb2 != 0xBF),
        0xAE => pb2 != 0x94 && pb2 != 0xBE && (!REQUIRE_INERT || pb2 != 0x92),
        0xB4 => pb2 != 0xBB && pb2 != 0xBC && pb2 != 0xBE,
        0xB6 => true,
        _ => false,
    }
}

/// Checks whether an `E0` mark/vowel at `pos` (all 9 Indic viramas, 4 `ā` vowel signs, 7 nuktas,
/// Malayalam `BB/BC`, Bengali 2-mark `য়া`/`ড়া`/`য়্`, Sinhala `8A/8F/9F`, or Thai/Lao 1- & 2-mark
/// clusters via Knuth TAOCP 7.1.3 Ex. 99) is provably normalized, returning its byte skip (3 or 6).
#[inline(always)]
fn safe_e0_mark_skip<const COMPAT: bool, const NFD: bool>(bytes: &[u8], pos: usize) -> usize {
    // SAFETY: `bytes[pos] == 0xE0` in valid UTF-8 guarantees `pos + 2 < bytes.len()`.
    let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
    let b2 = unsafe { *bytes.get_unchecked(pos + 2) };

    // 1. All 9 Indic viramas `E0 {A5,A7,A9,AB,AD,AF,B1,B3,B5} 8D` (`ccc=9, qc=Yes, !decomp`).
    if b2 == 0x8D && (b1 & 1) == 1 && b1.wrapping_sub(0xA5) <= 0x10 {
        if (NFD || prev_e0_ok::<false>(bytes, pos, b1 - 1)) && is_e0_calm_next::<COMPAT, NFD>(bytes, pos + 3) {
            return 3;
        }
        return 0;
    }

    // 2. 4 Indic `ā` vowel signs `E0 {A6,AC,AE,B4} BE` (`ccc=0, QC_MAYBE`).
    if !NFD && b2 == 0xBE && (b1 == 0xA6 || b1 == 0xAC || b1 == 0xAE || b1 == 0xB4) {
        if prev_e0_ok::<true>(bytes, pos, b1) && is_e0_calm_next::<COMPAT, false>(bytes, pos + 3) {
            return 3;
        }
        return 0;
    }

    // 3. All 7 Indic nuktas (`E0 {A4..B2} BC`) + Malayalam `E0 B4 {BB,BC}` + Bengali 2-mark clusters.
    if (b2 == 0xBC && (b1 & 1) == 0 && b1.wrapping_sub(0xA4) <= 0x10 && b1 != 0xAE) || (b1 == 0xB4 && b2 == 0xBB) {
        let prev_ok = NFD
            || if b1 == 0xA4 {
                prev_e0_ok::<true>(bytes, pos, 0xA4)
            } else {
                prev_e0_ok::<false>(bytes, pos, b1)
            };
        if prev_ok {
            if is_e0_calm_next::<COMPAT, NFD>(bytes, pos + 3) {
                return 3;
            }
            // Bengali 2-mark cluster `E0 A6 BC` + (`E0 A6 BE` or `E0 A7 8D`) + calm.
            if !NFD && b1 == 0xA6 && pos + 5 < bytes.len() && unsafe { *bytes.get_unchecked(pos + 3) } == 0xE0 {
                let nb1 = unsafe { *bytes.get_unchecked(pos + 4) };
                let nb2 = unsafe { *bytes.get_unchecked(pos + 5) };
                if ((nb1 == 0xA6 && nb2 == 0xBE) || (nb1 == 0xA7 && nb2 == 0x8D))
                    && is_e0_calm_next::<COMPAT, false>(bytes, pos + 6)
                {
                    return 6;
                }
            }
        }
        return 0;
    }

    // 4. Sinhala `E0 B7 {8A,8F,9F}` (in NFD only `8A` is a pure mark; `8F/9F` are calm in NFD).
    if b1 == 0xB7 && (b2 == 0x8A || (!NFD && (b2 == 0x8F || b2 == 0x9F))) {
        if (NFD || prev_e0_ok::<true>(bytes, pos, 0xB6)) && is_e0_calm_next::<COMPAT, NFD>(bytes, pos + 3) {
            return 3;
        }
        return 0;
    }

    // 5. Thai (`E0 B8/B9`) & Lao (`E0 BA/BB`): tone marks & Knuth Ex. 99 6-byte 2-mark cluster.
    if (b1 & 0xFD) == 0xB9 && b2.wrapping_sub(0x88) <= 3 {
        let prev_ok = NFD
            || pos == 0
            || unsafe { *bytes.get_unchecked(pos - 1) } < 0x80
            || (pos >= 3
                && unsafe { *bytes.get_unchecked(pos - 3) } == 0xE0
                && (unsafe { *bytes.get_unchecked(pos - 2) } & 0xFE) == (b1 & 0xFE)
                && is_e0_calm_next::<COMPAT, NFD>(bytes, pos - 3));
        return if prev_ok && is_e0_calm_next::<COMPAT, NFD>(bytes, pos + 3) {
            3
        } else {
            0
        };
    }
    if (b1 & 0xFD) == 0xB8 && b2.wrapping_sub(0xB8) <= 2 {
        let prev_ok = NFD
            || pos == 0
            || unsafe { *bytes.get_unchecked(pos - 1) } < 0x80
            || (pos >= 3
                && unsafe { *bytes.get_unchecked(pos - 3) } == 0xE0
                && (unsafe { *bytes.get_unchecked(pos - 2) } & 0xFE) == b1
                && is_e0_calm_next::<COMPAT, NFD>(bytes, pos - 3));
        if !prev_ok {
            return 0;
        }
        let next = pos + 3;
        if is_e0_calm_next::<COMPAT, NFD>(bytes, next) {
            return 3;
        }
        if next + 2 < bytes.len() {
            // Knuth TAOCP 7.1.3 Ex. 99: 1 load + 5 ops checks all 6 bytes of a Thai or Lao 2-mark cluster!
            const MASK_LO: u64 = 0x0000_7F7F_7F7F_7F7F;
            const MASK_HI: u64 = 0x0000_8080_8080_8080;
            const TL_C: u64 = 0x0000_7C7F_7F7D_7F7F; // 128 - {4, 1, 1, 3, 1, 1}
            const TH_A: u64 = 0x0000_88B9_E0B8_B8E0;
            const LO_A: u64 = 0x0000_88BB_E0B8_BAE0;
            let w = if pos + 8 <= bytes.len() {
                unsafe { read_u64_le(bytes, pos) }
            } else {
                unsafe { load_partial_u64(bytes.as_ptr().add(pos), bytes.len() - pos) }
            };
            let target_a = if b1 == 0xB8 { TH_A } else { LO_A };
            if knuth_ex99_match(w, target_a, TL_C, MASK_LO, MASK_HI) && is_e0_calm_next::<COMPAT, NFD>(bytes, next + 3)
            {
                return 6;
            }
        }
    }
    0
}

#[inline(always)]
fn is_e1_calm_next<const NFD: bool>(bytes: &[u8], next: usize) -> bool {
    if next >= bytes.len() {
        return true;
    }
    let b0 = unsafe { *bytes.get_unchecked(next) };
    if b0 < 0x80 {
        return true;
    }
    if b0 != 0xE1 {
        return false;
    }
    let b1 = unsafe { *bytes.get_unchecked(next + 1) };
    let b2 = unsafe { *bytes.get_unchecked(next + 2) };
    match b1 {
        0x80 => b2 != 0xAE && b2 != 0xB7 && b2 != 0xB9 && b2 != 0xBA && (!NFD || b2 != 0xA6),
        0x81 | 0x9E => true,
        0x9F => b2 != 0x92 && b2 != 0x9D,
        _ => false,
    }
}

/// Checks whether an `E1` mark at `pos` (Khmer COENG `E1 9F 92`, Myanmar `E1 80 {B7,B9,BA}` +
/// ordered 2-mark clusters) is provably normalized, returning its byte skip (3 or 6).
#[inline(always)]
fn safe_e1_mark_skip<const NFD: bool>(bytes: &[u8], pos: usize) -> usize {
    let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
    let b2 = unsafe { *bytes.get_unchecked(pos + 2) };
    if b1 == 0x9F && b2 == 0x92 {
        let prev_ok = NFD
            || pos == 0
            || unsafe { *bytes.get_unchecked(pos - 1) } < 0x80
            || (pos >= 3
                && unsafe { *bytes.get_unchecked(pos - 3) } == 0xE1
                && (unsafe { *bytes.get_unchecked(pos - 2) } & 0xFE) == 0x9E
                && is_e1_calm_next::<NFD>(bytes, pos - 3));
        return if prev_ok && is_e1_calm_next::<NFD>(bytes, pos + 3) {
            3
        } else {
            0
        };
    }
    if b1 == 0x80 && (b2 == 0xB7 || b2 == 0xB9 || b2 == 0xBA) {
        let prev_ok = NFD
            || pos == 0
            || unsafe { *bytes.get_unchecked(pos - 1) } < 0x80
            || (pos >= 3
                && unsafe { *bytes.get_unchecked(pos - 3) } == 0xE1
                && (unsafe { *bytes.get_unchecked(pos - 2) } & 0xFE) == 0x80
                && is_e1_calm_next::<true>(bytes, pos - 3));
        if !prev_ok {
            return 0;
        }
        let next = pos + 3;
        if is_e1_calm_next::<NFD>(bytes, next) {
            return 3;
        }
        if next + 2 < bytes.len()
            && unsafe { *bytes.get_unchecked(next) } == 0xE1
            && unsafe { *bytes.get_unchecked(next + 1) } == 0x80
            && unsafe { (*bytes.get_unchecked(next + 2)).wrapping_sub(0xB9) <= 1 }
            && is_e1_calm_next::<NFD>(bytes, next + 3)
        {
            return 6;
        }
    }
    0
}

/// Out-of-line calm-character skip inside sticky SWAR loops (keeps every sticky loop tiny in L1i).
#[cold]
#[inline(never)]
fn calm_bridge_skip<const NFD: bool, const COMPAT: bool>(bytes: &[u8], pos: usize) -> usize {
    let s = try_ascii_bridge_skip::<COMPAT>(bytes, pos);
    if s != 0 {
        return s;
    }
    let b0 = unsafe { *bytes.get_unchecked(pos) };
    if !is_stage2_hit::<NFD, COMPAT>(bytes, pos, b0) {
        return utf8_char_len(b0);
    }
    0
}

/// Ultra-fast bridge for mostly-ASCII text (`en`, `emoji`) that skips isolated calm emoji
/// (`F0 9F`), punctuation (`E2 80` curly quotes/dashes/ZWJ), and variation selectors (`EF B8 80..8F`)
/// without leaving the 32B/iter ASCII fast path.
#[inline(always)]
fn try_ascii_bridge_skip<const COMPAT: bool>(bytes: &[u8], pos: usize) -> usize {
    let b0 = unsafe { *bytes.get_unchecked(pos) };
    if b0 == 0xF0 {
        let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
        if b1 == 0x9F {
            if !COMPAT {
                return 4;
            }
            let b2 = unsafe { *bytes.get_unchecked(pos + 2) };
            if b2.wrapping_sub(0x84) > 5 && b2 != 0xAF {
                return 4;
            }
        }
    } else if b0 == 0xE2 {
        let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
        if b1 == 0x80 {
            let b2 = unsafe { *bytes.get_unchecked(pos + 2) };
            let calm = if COMPAT {
                ((NFKC_E2_80_BITS >> (b2 & 63)) & 1) == 0
            } else {
                b2.wrapping_sub(0x80) > 1
            };
            if calm {
                return 3;
            }
        }
    } else if b0 == 0xEF {
        let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
        let b2 = unsafe { *bytes.get_unchecked(pos + 2) };
        if b1 == 0xB8 && b2 < 0x90 {
            return 3;
        }
    }
    0
}

/// Fast check whether the character at `next` is provably NFD/NFKD-calm (so a preceding
/// single non-decomposing combining mark like `CC 80..BF` or `E3 82 99/9A` is guaranteed clean).
#[inline(always)]
fn is_next_nfd_calm<const COMPAT: bool>(bytes: &[u8], next: usize) -> bool {
    if next >= bytes.len() {
        return true;
    }
    let nb = unsafe { *bytes.get_unchecked(next) };
    nb < 0x80 || !is_stage2_hit::<true, COMPAT>(bytes, next, nb)
}

#[inline(always)]
const fn hot_ko_nfc_8(w0: u64, w1: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let calm = in_7(v0, 0x24, 0x2F) & (ne_6(v0, 0x2A) | ((w1 & (w1 << 1)) << 2));
    leads & !calm
}

#[inline(always)]
const fn hot_e3_nfc_8<const COMPAT: bool>(w0: u64, w1: u64, w2: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    let v2 = w2 & V6;
    let is_e3 = eq_6(v0, 0x23);
    let e3_calm = if COMPAT {
        is_e3
            & ((eq_6(v1, 0x00) & in_7(v2, 0x01, 0x2A))
                | eq_6(v1, 0x01)
                | (eq_6(v1, 0x02) & out_7(v2, 0x19, 0x20))
                | (eq_6(v1, 0x03) & ne_6(v2, 0x3F))
                | ge_7(v1, 0x10))
    } else {
        let e3_hot = (eq_6(v1, 0x00) & in_7(v2, 0x2A, 0x30)) | (eq_6(v1, 0x02) & in_7(v2, 0x19, 0x1B));
        (is_e3 & !e3_hot) | (eq_6(v0, 0x2F) & ge_7(v1, 0x39))
    };
    leads & !(e3_calm | in_7(v0, 0x24, 0x2A))
}

#[inline(always)]
const fn hot_ar_nfc_8<const COMPAT: bool>(w0: u64, w1: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    let d8 = eq_6(v0, 0x18) & out_7(v1, 0x10, 0x1B);
    let d9 = if COMPAT {
        eq_6(v0, 0x19) & (lt_7(v1, 0x0B) | in_7(v1, 0x20, 0x30))
    } else {
        eq_6(v0, 0x19) & (lt_7(v1, 0x0B) | in_7(v1, 0x20, 0x30) | ge_7(v1, 0x31))
    };
    let da = eq_6(v0, 0x1A);
    let db = eq_6(v0, 0x1B) & out_7(v1, 0x16, 0x2E);
    leads & !(d8 | d9 | da | db)
}

#[inline(always)]
const fn hot_he_8(w0: u64, w1: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    leads & !(eq_6(v0, 0x17) & ge_7(v1, 0x0A))
}

#[inline(always)]
const fn hot_el_nfc_8<const COMPAT: bool>(w0: u64, w1: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let calm = if COMPAT {
        let v0 = w0 & V6;
        let v1 = w1 & V6;
        (eq_6(v0, 0x0E) & ge_7(v1, 0x08)) | (eq_6(v0, 0x0F) & lt_7(v1, 0x10))
    } else {
        // Pack `(w0 in {CE, CF})` and `!(w0 == CE && w1 == 87)` via 3-op `zero_lane_raw` (0 `V6` masks!).
        let ce_cf = zero_lane_raw((w0 & (L * 0xFE)) ^ (L * 0xCE));
        let ce_87 = zero_lane_raw((w0 ^ (L * 0xCE)) | (w1 ^ (L * 0x87)));
        ce_cf & !ce_87
    };
    leads & !calm
}

#[inline(always)]
const fn hot_el_nfd_8(w0: u64, w1: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    let ce = eq_6(v0, 0x0E) & (in_7(v1, 0x11, 0x2A) | ge_7(v1, 0x31));
    let cf = eq_6(v0, 0x0F) & lt_7(v1, 0x0A);
    leads & !(ce | cf)
}

#[inline(always)]
const fn hot_e1_am_8(w0: u64, w1: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    leads & !(eq_6(v0, 0x21) & in_7(v1, 0x08, 0x0D))
}

#[inline(always)]
const fn hot_e1_ka_8(w0: u64, w1: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    // Pack 2-byte match `(w0 == 0xE1 && w1 == 0x83)` into ONE 3-op `zero_lane_raw` (0 `V6` masks!).
    leads & !zero_lane_raw((w0 ^ (L * 0xE1)) | (w1 ^ (L * 0x83)))
}

#[inline(always)]
const fn hot_e1_ka_compat_8(w0: u64, w1: u64, w2: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let d0 = w0 ^ (L * 0xE1);
    let e1_8283 = zero_lane_raw(d0 | ((w1 & (L * 0xFE)) ^ (L * 0x82)));
    let bad = zero_lane_raw(d0 | (w1 ^ (L * 0x83)) | (w2 ^ (L * 0xBC)))
        | zero_lane_raw(d0 | (w1 ^ (L * 0x82)) | (w2 ^ (L * 0x8D)));
    leads & !(e1_8283 & !bad)
}

#[inline(always)]
const fn hot_e1_vi_nfc_8(w0: u64, w1: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let lat = lt_7(w0 & V6, 0x0C);
    // Pack `(w0 == 0xE1 && w1 in 0xB8..=0xBB)` into ONE 3-op `zero_lane_raw`!
    let vi = zero_lane_raw((w0 ^ (L * 0xE1)) | ((w1 & (L * 0xFC)) ^ (L * 0xB8)));
    leads & !(lat | vi)
}

#[inline(always)]
const fn hot_e1_vi_nfkc_8(w0: u64, w1: u64, w2: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    let lat = eq_6(v0, 0x03)
        | (eq_6(v0, 0x04) & lt_7(v1, 0x32))
        | (eq_6(v0, 0x05) & ne_6(v1, 0x00) & ne_6(v1, 0x09) & ne_6(v1, 0x3F));
    let d0 = w0 ^ (L * 0xE1);
    let vi = zero_lane_raw(d0 | ((w1 & (L * 0xFC)) ^ (L * 0xB8)))
        & !zero_lane_raw(d0 | (w1 ^ (L * 0xBA)) | ((w2 & (L * 0xFE)) ^ (L * 0x9A)));
    leads & !(lat | vi)
}

#[inline(always)]
const fn hot_e1_km_8(w0: u64, w1: u64, w2: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    // Pack entire Khmer `E1 {9E,9F}` minus `{E1 9F 92, E1 9F 9D}` into 3 `zero_lane_raw` calls!
    let d0 = w0 ^ (L * 0xE1);
    let d1_9f = w1 ^ (L * 0x9F);
    let e1_9e9f = zero_lane_raw(d0 | ((w1 & (L * 0xFE)) ^ (L * 0x9E)));
    let bad = zero_lane_raw(d0 | d1_9f | (w2 ^ (L * 0x92))) | zero_lane_raw(d0 | d1_9f | (w2 ^ (L * 0x9D)));
    leads & !(e1_9e9f & !bad)
}

#[inline(always)]
const fn hot_e1_my_8<const NFD: bool>(w0: u64, w1: u64, w2: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    // Pack Myanmar `E1 {80,81}` minus `{AE, B7, B9, BA}` (+ `A6` in NFD) via `zero_lane_raw`!
    let d0 = w0 ^ (L * 0xE1);
    let d1_80 = w1 ^ (L * 0x80);
    let e1_8081 = zero_lane_raw(d0 | ((w1 & (L * 0xFE)) ^ (L * 0x80)));
    let mut bad = zero_lane_raw(d0 | d1_80 | (w2 ^ (L * 0xAE)))
        | zero_lane_raw(d0 | d1_80 | (w2 ^ (L * 0xB7)))
        | zero_lane_raw(d0 | d1_80 | (w2 ^ (L * 0xB9)))
        | zero_lane_raw(d0 | d1_80 | (w2 ^ (L * 0xBA)));
    if NFD {
        bad |= zero_lane_raw(d0 | d1_80 | (w2 ^ (L * 0xA6)));
    }
    leads & !(e1_8081 & !bad)
}

#[inline(always)]
const fn hot_latin_nfkc_8(w0: u64, w1: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    let c3 = eq_6(v0, 0x03);
    let c2 = eq_6(v0, 0x02) & (lt_7(v1, 0x20) | eq_6(v1, 0x2B) | eq_6(v1, 0x3B));
    let c4 = eq_6(v0, 0x04) & lt_7(v1, 0x32);
    let c5 = eq_6(v0, 0x05) & ne_6(v1, 0x00) & ne_6(v1, 0x09) & ne_6(v1, 0x3F);
    leads & !(c3 | c2 | c4 | c5)
}

#[inline(always)]
const fn hot_ko_nfd_8(w0: u64, w1: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    // Pack Hangul Jamo `(w0 == 0xE1 && w1 in 0x84..=0x87)` into ONE 3-op `zero_lane_raw`!
    let e1_jamo = zero_lane_raw((w0 ^ (L * 0xE1)) | ((w1 & (L * 0xFC)) ^ (L * 0x84)));
    leads & !(e1_jamo | in_7(w0 & V6, 0x24, 0x2A))
}

#[inline(always)]
const fn hot_ru_nfd_8(w0: u64, w1: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    let d0 = eq_6(v0, 0x10) & ge_7(v1, 0x10) & ne_6(v1 & 0x1F1F_1F1F_1F1F_1F1F, 0x19);
    let d1 = eq_6(v0, 0x11) & lt_7(v1, 0x10);
    leads & !(d0 | d1)
}

#[inline(always)]
const fn hot_ar_nfd_8(w0: u64, w1: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    let d8 = eq_6(v0, 0x18) & ge_7(v1, 0x27);
    let d9 = eq_6(v0, 0x19) & lt_7(v1, 0x0B);
    let da = eq_6(v0, 0x1A);
    let db = eq_6(v0, 0x1B) & (in_7(v1, 0x03, 0x13) | ge_7(v1, 0x2E));
    leads & !(d8 | d9 | da | db)
}

#[inline(always)]
const fn hot_cc_nfd_8<const COMPAT: bool>(w0: u64, w1: u64, w2: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    // `CC 80..BF` followed by ASCII (`!w2` has bit 7 = 1) is provably isolated & NFD/NFKD-clean;
    // `C3 9F` (`ß`) is NFD/NFKD-calm.
    let cc_ok = eq_6(v0, 0x0C) & !w2;
    let c3_ss = eq_6(v0, 0x03) & eq_6(v1, 0x1F);
    let c2_ok = if COMPAT {
        eq_6(v0, 0x02) & (lt_7(v1, 0x20) | eq_6(v1, 0x2B) | eq_6(v1, 0x3B))
    } else {
        eq_6(v0, 0x02)
    };
    leads & !(cc_ok | c3_ss | c2_ok)
}

#[inline(always)]
const fn hot_cjk_nfd_8<const COMPAT: bool>(w0: u64, w1: u64, w2: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    let v2 = w2 & V6;
    if COMPAT {
        let e3_80 = eq_6(v0, 0x23) & eq_6(v1, 0x00) & in_7(v2, 0x01, 0x2A);
        leads & !(in_7(v0, 0x24, 0x2A) | e3_80)
    } else {
        let e3_80 = eq_6(v0, 0x23) & eq_6(v1, 0x00) & out_7(v2, 0x2A, 0x30);
        let ef_calm = eq_6(v0, 0x2F) & ge_7(v1, 0x39);
        leads & !(in_7(v0, 0x24, 0x2A) | e3_80 | ef_calm)
    }
}

#[inline(always)]
const fn hot_ja_nfd_8<const COMPAT: bool>(w0: u64, w1: u64, w2: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    let v2 = w2 & V6;
    let is_e3 = eq_6(v0, 0x23);
    let p80 = eq_6(v1, 0x00) & if COMPAT { in_7(v2, 0x01, 0x2A) } else { lt_7(v2, 0x2A) };
    let is_81 = eq_6(v1, 0x01);
    let is_82 = eq_6(v1, 0x02);
    let is_83 = eq_6(v1, 0x03);
    let is_kana_64 = is_81 | (is_82 & ge_7(v2, 0x20)) | (is_83 & lt_7(v2, 0x20));
    let h = v2 ^ ((w1 & (L * 2)) << 4);
    let odd = (h & L) << 7;
    let h_calm = lt_7(h, 0x0C)
        | (in_7(h, 0x0C, 0x23) & odd)
        | eq_6(h, 0x23)
        | (in_7(h, 0x24, 0x2A) & !odd)
        | in_7(h, 0x2A, 0x30)
        | ge_7(h, 0x3E);
    let p82_tail = is_82 & lt_7(v2, 0x19) & ne_6(v2, 0x14);
    let p83_tail = is_83 & ((in_7(v2, 0x20, 0x37) & ne_6(v2, 0x34)) | in_7(v2, 0x3B, 0x3E));
    let e3_calm = is_e3 & (p80 | (is_kana_64 & h_calm) | p82_tail | p83_tail);
    let ef_calm = if COMPAT { 0 } else { eq_6(v0, 0x2F) & ge_7(v1, 0x39) };
    leads & !(in_7(v0, 0x24, 0x2A) | e3_calm | ef_calm)
}

#[inline(always)]
const fn hot_e0_8<const COMPAT: bool, const NFD: bool, const SUB: u8>(w0: u64, w1: u64, w2: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    let v2 = w2 & V6;
    let is_e0 = eq_6(v0, 0x20);
    let calm = if SUB == 0xA4 {
        let a4_ok = if NFD {
            ne_6(v2, 0x29) & ne_6(v2, 0x31) & ne_6(v2, 0x34) & ne_6(v2, 0x3C)
        } else {
            ne_6(v2, 0x3C)
        };
        is_e0 & ((eq_6(v1, 0x24) & a4_ok) | (eq_6(v1, 0x25) & ne_6(v2, 0x0D) & out_7(v2, 0x11, 0x20)))
    } else if SUB == 0xAE && !NFD {
        // Pack Tamil `E0 {AE,AF}` minus `{E0 AE BE, E0 AF 8D, E0 AF 97}` via 3-op `zero_lane_raw`!
        let d0 = w0 ^ (L * 0xE0);
        let d1_af = w1 ^ (L * 0xAF);
        let e0_aeaf = zero_lane_raw(d0 | ((w1 & (L * 0xFE)) ^ (L * 0xAE)));
        let bad = zero_lane_raw(d0 | (w1 ^ (L * 0xAE)) | (w2 ^ (L * 0xBE)))
            | zero_lane_raw(d0 | d1_af | (w2 ^ (L * 0x8D)))
            | zero_lane_raw(d0 | d1_af | (w2 ^ (L * 0x97)));
        e0_aeaf & !bad
    } else if SUB == 0xAE {
        is_e0 & ((eq_6(v1, 0x2E) & ne_6(v2, 0x14)) | (eq_6(v1, 0x2F) & out_7(v2, 0x0A, 0x0E)))
    } else if SUB == 0xB6 && !NFD {
        // Pack Sinhala `E0 {B6,B7}` minus `{E0 B7 8A, E0 B7 8F, E0 B7 9F}` into 3 `zero_lane_raw` calls!
        let d0 = w0 ^ (L * 0xE0);
        let d1_b7 = w1 ^ (L * 0xB7);
        let e0_b6b7 = zero_lane_raw(d0 | ((w1 & (L * 0xFE)) ^ (L * 0xB6)));
        let bad = zero_lane_raw(d0 | d1_b7 | (w2 ^ (L * 0x8A)))
            | zero_lane_raw(d0 | d1_b7 | ((w2 & (L * 0xEF)) ^ (L * 0x8F)));
        e0_b6b7 & !bad
    } else if SUB == 0xB6 {
        // Sinhala NFD: `E0 B6` (100% calm) + `E0 B7` (`lt 8A | in 8B..99 | >= 9F`).
        let b7_ok = lt_7(v2, 0x0A) | in_7(v2, 0x0B, 0x1A) | ge_7(v2, 0x1F);
        is_e0 & (eq_6(v1, 0x36) | (eq_6(v1, 0x37) & b7_ok))
    } else if SUB == 0xB8 {
        // Thai (`E0 B8/B9`) & Lao (`E0 BA/BB`): identical byte offsets via `v1 & 0x3D`!
        let v1_tl = v1 & (L * 0x3D);
        let ev_ok = if COMPAT {
            out_7(v2, 0x38, 0x3B) & ne_6(v2, 0x33)
        } else {
            out_7(v2, 0x38, 0x3B)
        };
        let od_ok = if COMPAT {
            out_7(v2, 0x08, 0x0C) & !(eq_6(v1, 0x3B) & in_7(v2, 0x1C, 0x1E))
        } else {
            out_7(v2, 0x08, 0x0C)
        };
        is_e0 & ((eq_6(v1_tl, 0x38) & ev_ok) | (eq_6(v1_tl, 0x39) & od_ok))
    } else {
        // Remaining 7 Indic scripts (`E0 {A6..B5}`): even pages & odd pages!
        let odd_bit = (v1 & L) << 7;
        let ev = !odd_bit & in_7(v1, 0x26, 0x36);
        let ev_ok = ne_6(v2, 0x3C)
            & ne_6(v2, 0x3E)
            & !(eq_6(v1, 0x28) & (eq_6(v2, 0x33) | eq_6(v2, 0x36)))
            & !(eq_6(v1, 0x34) & eq_6(v2, 0x3B))
            & !(eq_6(v1, 0x2E) & eq_6(v2, 0x14));
        let od = odd_bit & in_7(v1, 0x27, 0x36);
        let od_lo = if NFD {
            in_7(v2, 0x01, 0x07) & !(eq_6(v1, 0x33) & eq_6(v2, 0x02))
        } else {
            lt_7(v2, 0x0D) & !(eq_6(v1, 0x33) & eq_6(v2, 0x02))
        };
        let od_ok = od_lo | in_7(v2, 0x0E, 0x11) | (ge_7(v2, 0x20) & !(eq_6(v1, 0x27) & eq_6(v2, 0x3E)));
        is_e0 & ((ev & ev_ok) | (od & od_ok))
    };
    leads & !calm
}

/// Generic 16 B/iter 2-word SWAR sticky scanner (`(w0, w1)`) with independent unaligned loads.
#[inline(always)]
fn scan_swar_16_2<const ASCII24: bool>(
    bytes: &[u8],
    idx: &mut usize,
    mut hot: impl FnMut(u64, u64) -> u64,
    mut on_hit: impl FnMut(usize) -> usize,
) -> bool {
    let len = bytes.len();
    let mut i = *idx;
    if i + 17 > len {
        return true;
    }
    while i + 17 <= len {
        let a0 = unsafe { read_u64_le(bytes, i) };
        let a1 = unsafe { read_u64_le(bytes, i + 1) };
        let b0 = unsafe { read_u64_le(bytes, i + 8) };
        let b1 = unsafe { read_u64_le(bytes, i + 9) };
        let h0 = hot(a0, a1);
        let h1 = hot(b0, b1);
        if (h0 | h1) != 0 {
            let mut end_skip = 0usize;
            let mut rem0 = h0;
            while rem0 != 0 {
                let off = (rem0.trailing_zeros() >> 3) as usize;
                rem0 &= rem0 - 1;
                if off < end_skip {
                    continue;
                }
                let skip = on_hit(i + off);
                if skip == 0 {
                    *idx = i + off;
                    return true;
                }
                end_skip = off + skip;
            }
            let mut rem1 = h1;
            while rem1 != 0 {
                let off = 8 + (rem1.trailing_zeros() >> 3) as usize;
                rem1 &= rem1 - 1;
                if off < end_skip {
                    continue;
                }
                let skip = on_hit(i + off);
                if skip == 0 {
                    *idx = i + off;
                    return true;
                }
                end_skip = off + skip;
            }
            i += if end_skip > 16 { end_skip } else { 16 };
            continue;
        }
        i += 16;
        if ((a0 | b0) & H) == 0 && (!ASCII24 || (i + 8 <= len && (unsafe { read_u64_le(bytes, i) } & H) == 0)) {
            *idx = i;
            return false;
        }
    }
    *idx = i;
    false
}

/// Generic 16 B/iter 3-word SWAR sticky scanner (`(w0, w1, w2)`) with independent unaligned loads.
#[inline(always)]
fn scan_swar_16_3(
    bytes: &[u8],
    idx: &mut usize,
    mut hot: impl FnMut(u64, u64, u64) -> u64,
    mut on_hit: impl FnMut(usize) -> usize,
) -> bool {
    let len = bytes.len();
    let mut i = *idx;
    if i + 18 > len {
        return true;
    }
    while i + 18 <= len {
        let a0 = unsafe { read_u64_le(bytes, i) };
        let a1 = unsafe { read_u64_le(bytes, i + 1) };
        let a2 = unsafe { read_u64_le(bytes, i + 2) };
        let b0 = unsafe { read_u64_le(bytes, i + 8) };
        let b1 = unsafe { read_u64_le(bytes, i + 9) };
        let b2 = unsafe { read_u64_le(bytes, i + 10) };
        let h0 = hot(a0, a1, a2);
        let h1 = hot(b0, b1, b2);
        if (h0 | h1) != 0 {
            let mut end_skip = 0usize;
            let mut rem0 = h0;
            while rem0 != 0 {
                let off = (rem0.trailing_zeros() >> 3) as usize;
                rem0 &= rem0 - 1;
                if off < end_skip {
                    continue;
                }
                let skip = on_hit(i + off);
                if skip == 0 {
                    *idx = i + off;
                    return true;
                }
                end_skip = off + skip;
            }
            let mut rem1 = h1;
            while rem1 != 0 {
                let off = 8 + (rem1.trailing_zeros() >> 3) as usize;
                rem1 &= rem1 - 1;
                if off < end_skip {
                    continue;
                }
                let skip = on_hit(i + off);
                if skip == 0 {
                    *idx = i + off;
                    return true;
                }
                end_skip = off + skip;
            }
            i += if end_skip > 16 { end_skip } else { 16 };
            continue;
        }
        i += 16;
        if ((a0 | b0) & H) == 0 {
            *idx = i;
            return false;
        }
    }
    *idx = i;
    false
}

#[inline(always)]
fn scan_e0_16<const COMPAT: bool, const NFD: bool, const SUB: u8>(bytes: &[u8], idx: &mut usize) -> bool {
    scan_swar_16_3(bytes, idx, hot_e0_8::<COMPAT, NFD, SUB>, |pos| {
        if unsafe { *bytes.get_unchecked(pos) } == 0xE0 {
            let s = safe_e0_mark_skip::<COMPAT, NFD>(bytes, pos);
            if s != 0 {
                return s;
            }
        }
        calm_bridge_skip::<NFD, COMPAT>(bytes, pos)
    })
}

/// Sticky 16 B/iter SWAR Stage-2 scanner for NFC/NFKC across all 20+ living scripts.
/// Marked `#[inline(never)]` so short-string SIMD tails stay compact in L1i cache.
#[inline(never)]
fn scan_sticky_nfc_swar<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, b0: u8) -> bool {
    let i = *idx;
    match b0 {
        0xEA => scan_swar_16_2::<false>(bytes, idx, hot_ko_nfc_8, |p| {
            calm_bridge_skip::<false, COMPAT>(bytes, p)
        }),
        0xE3 | 0xEF if b0 == 0xE3 || (!COMPAT && unsafe { *bytes.get_unchecked(i + 1) } >= 0xB9) => {
            scan_swar_16_3(bytes, idx, hot_e3_nfc_8::<COMPAT>, |p| {
                calm_bridge_skip::<false, COMPAT>(bytes, p)
            })
        }
        0xD8 | 0xD9 | 0xDB => scan_swar_16_2::<false>(bytes, idx, hot_ar_nfc_8::<COMPAT>, |p| {
            calm_bridge_skip::<false, COMPAT>(bytes, p)
        }),
        0xD7 => scan_swar_16_2::<false>(bytes, idx, hot_he_8, |p| calm_bridge_skip::<false, COMPAT>(bytes, p)),
        0xCE | 0xCF => scan_swar_16_2::<false>(bytes, idx, hot_el_nfc_8::<COMPAT>, |p| {
            calm_bridge_skip::<false, COMPAT>(bytes, p)
        }),
        0xE1 if i + 18 <= bytes.len() => match unsafe { *bytes.get_unchecked(i + 1) } {
            0x88..=0x8D => {
                scan_swar_16_2::<false>(bytes, idx, hot_e1_am_8, |p| calm_bridge_skip::<false, COMPAT>(bytes, p))
            }
            0x82 | 0x83 => {
                if COMPAT {
                    scan_swar_16_3(bytes, idx, hot_e1_ka_compat_8, |p| {
                        calm_bridge_skip::<false, true>(bytes, p)
                    })
                } else {
                    scan_swar_16_2::<false>(bytes, idx, hot_e1_ka_8, |p| calm_bridge_skip::<false, false>(bytes, p))
                }
            }
            0xB8..=0xBB => {
                if COMPAT {
                    scan_swar_16_3(bytes, idx, hot_e1_vi_nfkc_8, |p| {
                        calm_bridge_skip::<false, true>(bytes, p)
                    })
                } else {
                    scan_swar_16_2::<true>(bytes, idx, hot_e1_vi_nfc_8, |p| {
                        calm_bridge_skip::<false, false>(bytes, p)
                    })
                }
            }
            0x9E | 0x9F => scan_swar_16_3(bytes, idx, hot_e1_km_8, |p| {
                if unsafe { *bytes.get_unchecked(p) } == 0xE1 {
                    let s = safe_e1_mark_skip::<false>(bytes, p);
                    if s != 0 {
                        return s;
                    }
                }
                calm_bridge_skip::<false, COMPAT>(bytes, p)
            }),
            0x80 | 0x81 => scan_swar_16_3(bytes, idx, hot_e1_my_8::<false>, |p| {
                if unsafe { *bytes.get_unchecked(p) } == 0xE1 {
                    let s = safe_e1_mark_skip::<false>(bytes, p);
                    if s != 0 {
                        return s;
                    }
                }
                calm_bridge_skip::<false, COMPAT>(bytes, p)
            }),
            _ => true,
        },
        0xE0 if i + 18 <= bytes.len() => match unsafe { *bytes.get_unchecked(i + 1) } & 0xFE {
            0xA4 => scan_e0_16::<COMPAT, false, 0xA4>(bytes, idx),
            0xAE => scan_e0_16::<COMPAT, false, 0xAE>(bytes, idx),
            0xB6 => scan_e0_16::<COMPAT, false, 0xB6>(bytes, idx),
            0xB8 | 0xBA => scan_e0_16::<COMPAT, false, 0xB8>(bytes, idx),
            0xA6 | 0xA8 | 0xAA | 0xAC | 0xB0 | 0xB2 | 0xB4 => scan_e0_16::<COMPAT, false, 0xA6>(bytes, idx),
            _ => true,
        },
        0xC2 | 0xC4 | 0xC5 if COMPAT => scan_swar_16_2::<true>(bytes, idx, hot_latin_nfkc_8, |p| {
            calm_bridge_skip::<false, true>(bytes, p)
        }),
        _ => true,
    }
}

/// Sticky 16 B/iter SWAR Stage-2 scanner for NFD/NFKD across all 20+ living scripts.
#[inline(never)]
fn scan_sticky_nfd_swar<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, b0: u8) -> bool {
    let len = bytes.len();
    let i = *idx;
    match b0 {
        0xE1 if i + 18 <= len => match unsafe { *bytes.get_unchecked(i + 1) } {
            0x84..=0x87 => {
                scan_swar_16_2::<false>(bytes, idx, hot_ko_nfd_8, |p| calm_bridge_skip::<true, COMPAT>(bytes, p))
            }
            0x88..=0x8D => {
                scan_swar_16_2::<false>(bytes, idx, hot_e1_am_8, |p| calm_bridge_skip::<true, COMPAT>(bytes, p))
            }
            0x82 | 0x83 => {
                if COMPAT {
                    scan_swar_16_3(bytes, idx, hot_e1_ka_compat_8, |p| {
                        calm_bridge_skip::<true, true>(bytes, p)
                    })
                } else {
                    scan_swar_16_2::<false>(bytes, idx, hot_e1_ka_8, |p| calm_bridge_skip::<true, false>(bytes, p))
                }
            }
            0x9E | 0x9F => scan_swar_16_3(bytes, idx, hot_e1_km_8, |p| {
                if unsafe { *bytes.get_unchecked(p) } == 0xE1 {
                    let s = safe_e1_mark_skip::<true>(bytes, p);
                    if s != 0 {
                        return s;
                    }
                }
                calm_bridge_skip::<true, COMPAT>(bytes, p)
            }),
            0x80 | 0x81 => scan_swar_16_3(bytes, idx, hot_e1_my_8::<true>, |p| {
                if unsafe { *bytes.get_unchecked(p) } == 0xE1 {
                    let s = safe_e1_mark_skip::<true>(bytes, p);
                    if s != 0 {
                        return s;
                    }
                }
                calm_bridge_skip::<true, COMPAT>(bytes, p)
            }),
            _ => true,
        },
        0xD0 | 0xD1 => scan_swar_16_2::<false>(bytes, idx, hot_ru_nfd_8, |pos| {
            if unsafe { *bytes.get_unchecked(pos) } == 0xCC && is_next_nfd_calm::<COMPAT>(bytes, pos + 2) {
                return 2;
            }
            calm_bridge_skip::<true, COMPAT>(bytes, pos)
        }),
        0xD8 | 0xD9 | 0xDB => {
            scan_swar_16_2::<false>(bytes, idx, hot_ar_nfd_8, |p| calm_bridge_skip::<true, COMPAT>(bytes, p))
        }
        0xD7 => scan_swar_16_2::<false>(bytes, idx, hot_he_8, |p| calm_bridge_skip::<true, COMPAT>(bytes, p)),
        0xCE | 0xCF => scan_swar_16_2::<false>(bytes, idx, hot_el_nfd_8, |pos| {
            if unsafe { *bytes.get_unchecked(pos) } == 0xCC && is_next_nfd_calm::<COMPAT>(bytes, pos + 2) {
                return 2;
            }
            calm_bridge_skip::<true, COMPAT>(bytes, pos)
        }),
        0xCC | 0xC3 => scan_swar_16_3(bytes, idx, hot_cc_nfd_8::<COMPAT>, |pos| {
            let b0 = unsafe { *bytes.get_unchecked(pos) };
            if b0 == 0xCC && is_next_nfd_calm::<COMPAT>(bytes, pos + 2) {
                return 2;
            }
            if b0 == 0xC3 && LATIN_NFD_MARK[0].0[(unsafe { *bytes.get_unchecked(pos + 1) } & 63) as usize] == 0 {
                return 2;
            }
            calm_bridge_skip::<true, COMPAT>(bytes, pos)
        }),
        0xE3 | 0xEF
            if (b0 == 0xE3 && unsafe { *bytes.get_unchecked(i + 1) } == 0x80)
                || (!COMPAT && b0 == 0xEF && unsafe { *bytes.get_unchecked(i + 1) } >= 0xB9) =>
        {
            scan_swar_16_3(bytes, idx, hot_cjk_nfd_8::<COMPAT>, |p| {
                calm_bridge_skip::<true, COMPAT>(bytes, p)
            })
        }
        0xE3 => scan_swar_16_3(bytes, idx, hot_ja_nfd_8::<COMPAT>, |pos| {
            if unsafe { *bytes.get_unchecked(pos) } == 0xE3 {
                let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
                let b2 = unsafe { *bytes.get_unchecked(pos + 2) };
                if b1 == 0x82 && (b2 == 0x99 || b2 == 0x9A) && is_next_nfd_calm::<COMPAT>(bytes, pos + 3) {
                    return 3;
                }
            }
            calm_bridge_skip::<true, COMPAT>(bytes, pos)
        }),
        0xE0 if i + 18 <= len => match unsafe { *bytes.get_unchecked(i + 1) } & 0xFE {
            0xA4 => scan_e0_16::<COMPAT, true, 0xA4>(bytes, idx),
            0xAE => scan_e0_16::<COMPAT, true, 0xAE>(bytes, idx),
            0xB6 => scan_e0_16::<COMPAT, true, 0xB6>(bytes, idx),
            0xB8 | 0xBA => scan_e0_16::<COMPAT, true, 0xB8>(bytes, idx),
            0xA6 | 0xA8 | 0xAA | 0xAC | 0xB0 | 0xB2 | 0xB4 => scan_e0_16::<COMPAT, true, 0xA6>(bytes, idx),
            _ => true,
        },
        _ => true,
    }
}

/// Scans `bytes` from `*idx` using 32 B ASCII SWAR, 32 B/8 B Stage-1 SWAR (with 32 B ASCII
/// hysteresis), and 16 B funnel-shift sticky Stage-2 SWAR.
/// Returns `true` with `*idx` at the next Stage-2 hit, or `false` if the rest is clean.
#[inline(always)]
fn find_next_hit_swar<const NFD: bool, const COMPAT: bool>(bytes: &[u8], idx: &mut usize) -> bool {
    let len = bytes.len();
    let mut i = *idx;

    'outer: while i < len {
        // 1. Pure ASCII fast path (32B/iter + 8B/iter).
        while i + 32 <= len {
            let w0 = unsafe { read_u64_le(bytes, i) };
            let w1 = unsafe { read_u64_le(bytes, i + 8) };
            let w2 = unsafe { read_u64_le(bytes, i + 16) };
            let w3 = unsafe { read_u64_le(bytes, i + 24) };
            if ((w0 | w1 | w2 | w3) & H) != 0 {
                break;
            }
            i += 32;
        }
        let mut non_ascii_w = 0u64;
        while i + 8 <= len {
            let w = unsafe { read_u64_le(bytes, i) };
            if (w & H) != 0 {
                non_ascii_w = w;
                break;
            }
            i += 8;
        }
        if i >= len {
            *idx = len;
            return false;
        }
        // Bridge isolated emoji / curly quotes / dashes / VS16 straight back into the ASCII loop!
        if non_ascii_w != 0 {
            let pos = i + ((non_ascii_w & H).trailing_zeros() >> 3) as usize;
            let skip = try_ascii_bridge_skip::<COMPAT>(bytes, pos);
            if skip != 0 {
                i = pos + skip;
                continue 'outer;
            }
        }

        // 2. Stage-1 calm-lead SWAR (16 B/iter with 24 B pure-ASCII hysteresis, then 8 B/iter).
        let hot1 = |w| {
            if NFD {
                hot_stage1_nfd::<COMPAT>(w)
            } else {
                hot_stage1_nfc::<COMPAT>(w)
            }
        };
        let mut hit_pos = usize::MAX;
        while i + 16 <= len {
            let w0 = unsafe { read_u64_le(bytes, i) };
            let w1 = unsafe { read_u64_le(bytes, i + 8) };
            let h0 = hot1(w0);
            let h1 = hot1(w1);
            if (h0 | h1) != 0 {
                hit_pos = if h0 != 0 {
                    i + (h0.trailing_zeros() >> 3) as usize
                } else {
                    i + 8 + (h1.trailing_zeros() >> 3) as usize
                };
                break;
            }
            i += 16;
            if ((w0 | w1) & H) == 0 && (i + 8 <= len && (unsafe { read_u64_le(bytes, i) } & H) == 0) {
                continue 'outer;
            }
        }
        if hit_pos == usize::MAX {
            while i + 8 <= len {
                let w = unsafe { read_u64_le(bytes, i) };
                let h = hot1(w);
                if h != 0 {
                    hit_pos = i + (h.trailing_zeros() >> 3) as usize;
                    break;
                }
                i += 8;
            }
        }

        if hit_pos == usize::MAX {
            // Remaining `< 8` bytes: one branchless SWAR load instead of a byte loop.
            let rem = len - i;
            if rem == 0 {
                *idx = len;
                return false;
            }
            // SAFETY: `1 <= rem <= 7` and `i + rem == len`.
            let w = unsafe { load_partial_u64(bytes.as_ptr().add(i), rem) };
            let h = hot1(w);
            if h == 0 {
                *idx = len;
                return false;
            }
            hit_pos = i + (h.trailing_zeros() >> 3) as usize;
        }

        // 3. Stage-2 sticky SWAR for script-heavy leads, then fast skips and exact Stage-2 check.
        i = hit_pos;
        let b0 = unsafe { *bytes.get_unchecked(i) };
        let sticky_hit = if NFD {
            scan_sticky_nfd_swar::<COMPAT>(bytes, &mut i, b0)
        } else {
            scan_sticky_nfc_swar::<COMPAT>(bytes, &mut i, b0)
        };
        if !sticky_hit {
            continue;
        }
        let skip = try_ascii_bridge_skip::<COMPAT>(bytes, i);
        if skip != 0 {
            i += skip;
            continue;
        }
        let b0 = unsafe { *bytes.get_unchecked(i) };
        if NFD {
            if b0 == 0xCC && is_next_nfd_calm::<COMPAT>(bytes, i + 2) {
                i += 2;
                continue;
            }
            if b0 == 0xE3
                && unsafe {
                    *bytes.get_unchecked(i + 1) == 0x82
                        && (*bytes.get_unchecked(i + 2) == 0x99 || *bytes.get_unchecked(i + 2) == 0x9A)
                }
                && is_next_nfd_calm::<COMPAT>(bytes, i + 3)
            {
                i += 3;
                continue;
            }
        }
        if b0 == 0xE0 {
            let skip = safe_e0_mark_skip::<COMPAT, NFD>(bytes, i);
            if skip != 0 {
                i += skip;
                continue;
            }
        } else if b0 == 0xE1 {
            let skip = safe_e1_mark_skip::<NFD>(bytes, i);
            if skip != 0 {
                i += skip;
                continue;
            }
        }
        if !is_stage2_hit::<NFD, COMPAT>(bytes, i, b0) {
            i += utf8_char_len(b0);
            continue;
        }
        *idx = i;
        return true;
    }
    *idx = len;
    false
}

pub(crate) fn nfc_from<const COMPAT: bool>(text: &str, mut i: usize, out: &mut Out, written: &mut usize) {
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let bytes = text.as_bytes();
    let len = bytes.len();

    while i < len && (bytes[i] & 0xC0) == 0x80 {
        i += 1;
    }

    while find_next_hit_swar::<false, COMPAT>(bytes, &mut i) {
        // Fast path for isolated `ASCII + CC xx` (and 2-mark Vietnamese `ASCII + CC xx + CC yy`)
        // on short strings: bypass `decode_utf8`/`verify_span`/`SpanBuf`/`compose_pair` entirely!
        if i > 0 && unsafe { *bytes.get_unchecked(i) } == 0xCC && i + 2 <= len {
            let prev = unsafe { *bytes.get_unchecked(i - 1) };
            if (0x40..0x80).contains(&prev) {
                let b1 = unsafe { *bytes.get_unchecked(i + 1) };
                if i + 2 >= len || unsafe { *bytes.get_unchecked(i + 2) } < 0x80 {
                    let utf8 = ASCII_MARK_UTF8[(((b1 & 0x3F) as usize) << 6) | (prev & 0x3F) as usize];
                    if utf8 == 0 {
                        i += 2;
                        continue;
                    }
                    if utf8 != 0xFFFF {
                        let cp = (((utf8 & 0x1F) as u32) << 6) | (((utf8 >> 8) & 0x3F) as u32);
                        i = normalize_dirty_run::<COMPAT, TIER_PORTABLE>(text, i - 1, i + 2, Some(cp), out, written);
                        continue;
                    }
                } else if i + 4 <= len
                    && unsafe { *bytes.get_unchecked(i + 2) } == 0xCC
                    && (i + 4 >= len || unsafe { *bytes.get_unchecked(i + 4) } < 0x80)
                    && let Some((vb1, vb2)) = compose_viet_2m(prev, b1, unsafe { *bytes.get_unchecked(i + 3) })
                {
                    let cp = 0x1000u32 | (((vb1 & 0x3F) as u32) << 6) | (vb2 & 0x3F) as u32;
                    i = normalize_dirty_run::<COMPAT, TIER_PORTABLE>(text, i - 1, i + 4, Some(cp), out, written);
                    continue;
                }
            }
        }
        let (c, next_i) = decode_utf8(bytes, i);
        let id = prop_id(c);
        if id <= max_calm {
            i = next_i;
            continue;
        }
        let (span_start, span_end, already_norm) = verify_span::<COMPAT>(bytes, i, c, id, next_i);
        if !already_norm {
            i = normalize_dirty_run::<COMPAT, TIER_PORTABLE>(text, span_start, span_end, None, out, written);
        } else {
            i = span_end;
        }
    }
}

pub(crate) fn is_nfc_from<const COMPAT: bool>(text: &str, mut i: usize) -> bool {
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let bytes = text.as_bytes();
    let len = bytes.len();

    while i < len && (bytes[i] & 0xC0) == 0x80 {
        i += 1;
    }

    while find_next_hit_swar::<false, COMPAT>(bytes, &mut i) {
        let (c, next_i) = decode_utf8(bytes, i);
        let id = prop_id(c);
        if id <= max_calm {
            i = next_i;
            continue;
        }
        let (_, flags) = prop_meta(id);
        if (flags & 3) == QC_NO || (COMPAT && (flags & FLAG_COMPAT_DECOMP) != 0) {
            return false;
        }
        let (span_start, span_end, already_norm) = verify_span::<COMPAT>(bytes, i, c, id, next_i);
        if !already_norm && !span_is_nfc_exact::<COMPAT>(bytes, span_start, span_end) {
            return false;
        }
        i = span_end;
    }
    true
}

pub(crate) fn nfd_from<const COMPAT: bool>(text: &str, mut i: usize, out: &mut Option<String>, written: &mut usize) {
    let bytes = text.as_bytes();
    let len = bytes.len();

    while i < len && (bytes[i] & 0xC0) == 0x80 {
        i += 1;
    }

    let decomp_mask = if COMPAT {
        FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        FLAG_DECOMP
    };
    while find_next_hit_swar::<true, COMPAT>(bytes, &mut i) {
        let (c, next_i) = decode_utf8(bytes, i);
        let id = prop_id(c);
        let calm = if COMPAT { is_nfkd_calm(id) } else { is_nfd_calm(id) };
        if calm {
            i = next_i;
            continue;
        }
        if is_hard_nfd_boundary(bytes, next_i) {
            let (_, flags) = prop_meta(id);
            if (flags & decomp_mask) != 0 {
                i = normalize_nfd_dirty_run::<COMPAT, TIER_PORTABLE>(text, i, next_i, out, written);
            } else {
                i = next_i;
            }
            continue;
        }
        let (span_end, already_norm) = verify_nfd_span::<COMPAT>(bytes, id, next_i);
        if !already_norm {
            i = normalize_nfd_dirty_run::<COMPAT, TIER_PORTABLE>(text, i, span_end, out, written);
        } else {
            i = span_end;
        }
    }
}

pub(crate) fn is_nfd_from<const COMPAT: bool>(text: &str, mut i: usize) -> bool {
    let bytes = text.as_bytes();
    let len = bytes.len();

    while i < len && (bytes[i] & 0xC0) == 0x80 {
        i += 1;
    }

    while find_next_hit_swar::<true, COMPAT>(bytes, &mut i) {
        let (c, next_i) = decode_utf8(bytes, i);
        let id = prop_id(c);
        let calm = if COMPAT { is_nfkd_calm(id) } else { is_nfd_calm(id) };
        if calm {
            i = next_i;
            continue;
        }
        let (span_end, already_norm) = verify_nfd_span::<COMPAT>(bytes, id, next_i);
        if !already_norm {
            return false;
        }
        i = span_end;
    }
    true
}

pub(crate) fn nfc_compat<const COMPAT: bool>(text: &str) -> Cow<'_, str> {
    let mut out = Out::new();
    let mut written = 0usize;
    nfc_from::<COMPAT>(text, 0, &mut out, &mut written);
    if !out.active {
        Cow::Borrowed(text)
    } else {
        out.buf.push_str(&text[written..]);
        Cow::Owned(out.buf)
    }
}

#[allow(dead_code)]
pub(crate) fn nfc_or_borrow<'a, const COMPAT: bool>(text: &'a str, scratch: &'a mut String) -> &'a str {
    let mut out = Out::from_scratch(core::mem::take(scratch));
    let mut written = 0usize;
    nfc_from::<COMPAT>(text, 0, &mut out, &mut written);
    let dirty = out.active;
    if dirty {
        out.buf.push_str(&text[written..]);
    }
    *scratch = out.buf;
    if dirty { scratch.as_str() } else { text }
}

pub(crate) fn nfd_compat<const COMPAT: bool>(text: &str) -> Cow<'_, str> {
    let mut out: Option<String> = None;
    let mut written = 0usize;
    nfd_from::<COMPAT>(text, 0, &mut out, &mut written);
    match out {
        None => Cow::Borrowed(text),
        Some(mut s) => {
            s.push_str(&text[written..]);
            Cow::Owned(s)
        }
    }
}

pub(crate) fn nfc_into<const COMPAT: bool>(text: &str, dst: &mut String) {
    dst.reserve(text.len());
    let mut out = Out::from_append(core::mem::take(dst));
    let mut written = 0usize;
    nfc_from::<COMPAT>(text, 0, &mut out, &mut written);
    out.buf.push_str(&text[written..]);
    *dst = out.buf;
}

pub(crate) fn nfd_into<const COMPAT: bool>(text: &str, dst: &mut String) {
    dst.reserve(text.len());
    let mut out = Some(core::mem::take(dst));
    let mut written = 0usize;
    nfd_from::<COMPAT>(text, 0, &mut out, &mut written);
    let mut s = out.unwrap();
    s.push_str(&text[written..]);
    *dst = s;
}
