//! Portable 64-bit SWAR engine: non-SIMD targets, short strings, and SIMD tails.

use alloc::borrow::Cow;
use alloc::string::String;

use crate::dirty::*;
use crate::tables::*;

const H: u64 = 0x8080_8080_8080_8080;
const L: u64 = 0x0101_0101_0101_0101;
const V6: u64 = 0x3F3F_3F3F_3F3F_3F3F;

#[inline(always)]
unsafe fn read_u64_le(bytes: &[u8], i: usize) -> u64 {
    u64::from_le(unsafe { (bytes.as_ptr().add(i) as *const u64).read_unaligned() })
}

/// Maskless SWAR zero-lane test: bit 7 is 1 iff byte lane == 0 (for all `0..=255`).
#[inline(always)]
pub(crate) const fn zero_lane(x: u64) -> u64 {
    ((H | (x >> 1)).wrapping_sub(x)) & H
}

/// For lanes known `< 128`: bit 7 is 1 iff `x < a` (`a <= 128`).
#[inline(always)]
const fn lt_7(x: u64, a: u8) -> u64 {
    !x.wrapping_add(L * (128 - a) as u64)
}

/// For lanes known `< 128`: bit 7 is 1 iff `x >= a` (`a <= 128`).
#[inline(always)]
const fn ge_7(x: u64, a: u8) -> u64 {
    x.wrapping_add(L * (128 - a) as u64)
}

/// For lanes known `< 128`: bit 7 is 1 iff `a <= x < b` (`a <= b <= 128`).
#[inline(always)]
const fn in_7(x: u64, a: u8, b: u8) -> u64 {
    ge_7(x, a) & lt_7(x, b)
}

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
        // NFKC calm: `C3`, `D0..D1`, `D3..D4`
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

#[inline(always)]
pub(crate) fn utf8_char_len(b0: u8) -> usize {
    if b0 < 0x80 {
        1
    } else if b0 < 0xE0 {
        2
    } else if b0 < 0xF0 {
        3
    } else {
        4
    }
}

#[inline(always)]
pub(crate) fn is_stage2_hit(bytes: &[u8], i: usize, b0: u8) -> bool {
    if ((HOT_BITS_NFC >> (b0 & 63)) & 1) == 0 {
        return false;
    }
    // SAFETY: `i` is a valid UTF-8 lead byte in `bytes`.
    unsafe {
        let g = *DATA.0.get_unchecked(OFF_G + (b0 & 63) as usize);
        let (slot, next) = if b0 >= 0xE0 {
            let b1 = *bytes.get_unchecked(i + 1);
            let b2 = *bytes.get_unchecked(i + 2);
            ((g.wrapping_add(b1) & 127) as usize, b2)
        } else {
            let b1 = *bytes.get_unchecked(i + 1);
            ((g & 127) as usize, b1)
        };
        let owner = *DATA.0.get_unchecked(OFF_V + slot);
        if owner != b0 {
            return false;
        }
        let lo = *DATA.0.get_unchecked(OFF_LO + slot);
        let len = *DATA.0.get_unchecked(OFF_LEN + slot);
        next.wrapping_sub(lo) <= len
    }
}

#[inline(always)]
pub(crate) fn is_nfkc_stage2_hit(bytes: &[u8], i: usize, b0: u8) -> bool {
    if ((HOT_BITS_NFKC >> (b0 & 63)) & 1) == 0 {
        return false;
    }
    // SAFETY: `i` is a valid UTF-8 lead byte in `bytes`.
    unsafe {
        let b1 = *bytes.get_unchecked(i + 1);
        if b0 < 0xE0 {
            let idx = (b0 & 31) as usize;
            return ((read_u64(OFF_NFKC_2B_HOT_BITS + idx * 8) >> (b1 & 63)) & 1) != 0;
        }
        let b2 = *bytes.get_unchecked(i + 2);
        if b0 == 0xE2 {
            let m = (b1 & 63) as usize;
            if m == 0 {
                return ((NFKC_E2_80_BITS >> (b2 & 63)) & 1) != 0;
            }
            let lo = *DATA.0.get_unchecked(OFF_NFKC_E2_LO + m);
            let len = *DATA.0.get_unchecked(OFF_NFKC_E2_LEN + m);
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
            let lo = *DATA.0.get_unchecked(OFF_NFKC_F0_LO + m);
            let len = *DATA.0.get_unchecked(OFF_NFKC_F0_LEN + m);
            return b2.wrapping_sub(lo) <= len;
        }
        let g = *DATA.0.get_unchecked(OFF_NFKC_G + (b0 & 63) as usize);
        let slot = (g.wrapping_add(b1) & 127) as usize;
        if *DATA.0.get_unchecked(OFF_NFKC_V + slot) != b0 {
            return false;
        }
        ((read_u64(OFF_NFKC_HOT_BITS + slot * 8) >> (b2 & 63)) & 1) != 0
    }
}

#[inline(always)]
fn is_e0_calm_next_nfc<const COMPAT: bool>(bytes: &[u8], next: usize) -> bool {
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
        0xA4 => b2 != 0xBC,
        0xAE => b2 != 0xBE,
        0xB8 => b2.wrapping_sub(0xB8) > 2 && (!COMPAT || b2 != 0xB3),
        0xB9 => b2.wrapping_sub(0x88) > 3,
        _ => false,
    }
}

#[inline(always)]
fn is_e0_calm_next_nfd<const COMPAT: bool>(bytes: &[u8], next: usize) -> bool {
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
    let b1 = unsafe { *bytes.get_unchecked(next + 1) };
    let b2 = unsafe { *bytes.get_unchecked(next + 2) };
    match b1 {
        0xA4 => b2 != 0xA9 && b2 != 0xB1 && b2 != 0xB4 && b2 != 0xBC,
        0xAE => b2 != 0x94,
        0xB8 => b2.wrapping_sub(0xB8) > 2 && (!COMPAT || b2 != 0xB3),
        0xB9 => b2.wrapping_sub(0x88) > 3,
        _ => false,
    }
}

/// Checks whether an `E0` mark/vowel at `pos` (Devanagari/Tamil virama, Tamil `U+0BBE`,
/// Devanagari nukta `U+093C`, or Thai vowel/tone mark) is provably isolated and already
/// normalized, returning its byte skip (3 or 6) if safe.
#[inline(always)]
fn safe_e0_mark_skip<const COMPAT: bool, const NFD: bool>(bytes: &[u8], pos: usize) -> usize {
    // SAFETY: `bytes[pos] == 0xE0` in valid UTF-8 guarantees `pos + 2 < bytes.len()`.
    let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
    let b2 = unsafe { *bytes.get_unchecked(pos + 2) };
    if !NFD && b1 == 0xAE && b2 == 0xBE {
        // Tamil `U+0BBE` (`ா`, `ccc=0, QC_MAYBE`): safe whenever preceded by inert `E0 AE 95..=BD`.
        if pos >= 3
            && unsafe { *bytes.get_unchecked(pos - 3) == 0xE0 }
            && unsafe { *bytes.get_unchecked(pos - 2) == 0xAE }
            && unsafe { (*bytes.get_unchecked(pos - 1)).wrapping_sub(0x95) <= 0x28 }
        {
            return 3;
        }
        return 0;
    }
    if !NFD && b1 == 0xA4 && b2 == 0xBC {
        // Devanagari nukta `U+093C` (`ccc=7, QC_MAYBE`): safe between inert `E0 A4` and calm `E0 A4`/ASCII.
        if pos >= 3
            && unsafe { *bytes.get_unchecked(pos - 3) == 0xE0 }
            && unsafe { *bytes.get_unchecked(pos - 2) == 0xA4 }
        {
            let pb2 = unsafe { *bytes.get_unchecked(pos - 1) };
            if pb2 != 0xA8
                && pb2 != 0xA9
                && pb2 != 0xB0
                && pb2 != 0xB1
                && pb2 != 0xB3
                && pb2 != 0xB4
                && pb2 != 0xBC
                && is_e0_calm_next_nfc::<COMPAT>(bytes, pos + 3)
            {
                return 3;
            }
        }
        return 0;
    }
    let is_single_safe = (b2 == 0x8D && (b1 == 0xA5 || b1 == 0xAF)) || (b1 == 0xB9 && b2.wrapping_sub(0x88) <= 3);
    if is_single_safe {
        let next_ok = if NFD {
            is_e0_calm_next_nfd::<COMPAT>(bytes, pos + 3)
        } else {
            is_e0_calm_next_nfc::<COMPAT>(bytes, pos + 3)
        };
        return if next_ok { 3 } else { 0 };
    }
    if b1 == 0xB8 && b2.wrapping_sub(0xB8) <= 2 {
        // Thai vowel (`ccc <= 103`): safe alone before calm, or followed by tone (`ccc == 107`) + calm.
        let next = pos + 3;
        let next_ok = if NFD {
            is_e0_calm_next_nfd::<COMPAT>(bytes, next)
        } else {
            is_e0_calm_next_nfc::<COMPAT>(bytes, next)
        };
        if next_ok {
            return 3;
        }
        if next + 2 < bytes.len()
            && unsafe { *bytes.get_unchecked(next) == 0xE0 }
            && unsafe { *bytes.get_unchecked(next + 1) == 0xB9 }
            && unsafe { (*bytes.get_unchecked(next + 2)).wrapping_sub(0x88) <= 3 }
        {
            let after = next + 3;
            let after_ok = if NFD {
                is_e0_calm_next_nfd::<COMPAT>(bytes, after)
            } else {
                is_e0_calm_next_nfc::<COMPAT>(bytes, after)
            };
            if after_ok {
                return 6;
            }
        }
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
                | (eq_6(v1, 0x02) & !in_7(v2, 0x19, 0x20))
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
    let d8 = eq_6(v0, 0x18) & !in_7(v1, 0x10, 0x1B);
    let d9 = if COMPAT {
        eq_6(v0, 0x19) & (lt_7(v1, 0x0B) | in_7(v1, 0x20, 0x30))
    } else {
        eq_6(v0, 0x19) & (lt_7(v1, 0x0B) | in_7(v1, 0x20, 0x30) | ge_7(v1, 0x31))
    };
    leads & !(d8 | d9)
}

#[inline(always)]
const fn hot_e0_nfc_8<const COMPAT: bool, const SUB: u8>(w0: u64, w1: u64, w2: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    let v2 = w2 & V6;
    let is_e0 = eq_6(v0, 0x20);
    let calm = if SUB == 0xA4 {
        is_e0 & ((eq_6(v1, 0x24) & ne_6(v2, 0x3C)) | (eq_6(v1, 0x25) & ne_6(v2, 0x0D) & !in_7(v2, 0x11, 0x20)))
    } else if SUB == 0xAE {
        is_e0 & ((eq_6(v1, 0x2E) & ne_6(v2, 0x3E)) | (eq_6(v1, 0x2F) & ne_6(v2, 0x0D) & ne_6(v2, 0x17)))
    } else {
        let b8_ok = if COMPAT {
            !in_7(v2, 0x38, 0x3B) & ne_6(v2, 0x33)
        } else {
            !in_7(v2, 0x38, 0x3B)
        };
        is_e0 & ((eq_6(v1, 0x38) & b8_ok) | (eq_6(v1, 0x39) & !in_7(v2, 0x08, 0x0C)))
    };
    leads & !calm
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
fn scan_e0_nfc_16<const COMPAT: bool, const SUB: u8>(bytes: &[u8], idx: &mut usize) -> bool {
    let len = bytes.len();
    let mut i = *idx;
    while i + 18 <= len {
        let a0 = unsafe { read_u64_le(bytes, i) };
        let a1 = unsafe { read_u64_le(bytes, i + 1) };
        let a2 = unsafe { read_u64_le(bytes, i + 2) };
        let b0 = unsafe { read_u64_le(bytes, i + 8) };
        let b1 = unsafe { read_u64_le(bytes, i + 9) };
        let b2 = unsafe { read_u64_le(bytes, i + 10) };
        let h0 = hot_e0_nfc_8::<COMPAT, SUB>(a0, a1, a2);
        let h1 = hot_e0_nfc_8::<COMPAT, SUB>(b0, b1, b2);
        if (h0 | h1) != 0 {
            let pos = if h0 != 0 {
                i + (h0.trailing_zeros() >> 3) as usize
            } else {
                i + 8 + (h1.trailing_zeros() >> 3) as usize
            };
            if unsafe { *bytes.get_unchecked(pos) } == 0xE0 {
                let skip = safe_e0_mark_skip::<COMPAT, false>(bytes, pos);
                if skip != 0 {
                    i = pos + skip;
                    continue;
                }
            }
            *idx = pos;
            return true;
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

/// Sticky 16B/iter SWAR Stage-2 scanner for NFC/NFKC scripts (`ko`, `ja`/`zh`, `ar`, `hi`, `ta`, `th`,
/// and `latin1` NFKC) using independent unaligned loads (zero loop-carried data dependency).
#[inline(always)]
fn scan_sticky_nfc_swar<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, b0: u8) -> bool {
    let len = bytes.len();
    let mut i = *idx;
    match b0 {
        0xEA => {
            if i + 17 > len {
                return true;
            }
            while i + 17 <= len {
                let a0 = unsafe { read_u64_le(bytes, i) };
                let a1 = unsafe { read_u64_le(bytes, i + 1) };
                let b0 = unsafe { read_u64_le(bytes, i + 8) };
                let b1 = unsafe { read_u64_le(bytes, i + 9) };
                let h0 = hot_ko_nfc_8(a0, a1);
                let h1 = hot_ko_nfc_8(b0, b1);
                if (h0 | h1) != 0 {
                    *idx = if h0 != 0 {
                        i + (h0.trailing_zeros() >> 3) as usize
                    } else {
                        i + 8 + (h1.trailing_zeros() >> 3) as usize
                    };
                    return true;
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
        0xE3 | 0xEF if b0 == 0xE3 || (!COMPAT && unsafe { *bytes.get_unchecked(i + 1) } >= 0xB9) => {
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
                let h0 = hot_e3_nfc_8::<COMPAT>(a0, a1, a2);
                let h1 = hot_e3_nfc_8::<COMPAT>(b0, b1, b2);
                if (h0 | h1) != 0 {
                    *idx = if h0 != 0 {
                        i + (h0.trailing_zeros() >> 3) as usize
                    } else {
                        i + 8 + (h1.trailing_zeros() >> 3) as usize
                    };
                    return true;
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
        0xD8 | 0xD9 => {
            if i + 17 > len {
                return true;
            }
            while i + 17 <= len {
                let a0 = unsafe { read_u64_le(bytes, i) };
                let a1 = unsafe { read_u64_le(bytes, i + 1) };
                let b0 = unsafe { read_u64_le(bytes, i + 8) };
                let b1 = unsafe { read_u64_le(bytes, i + 9) };
                let h0 = hot_ar_nfc_8::<COMPAT>(a0, a1);
                let h1 = hot_ar_nfc_8::<COMPAT>(b0, b1);
                if (h0 | h1) != 0 {
                    *idx = if h0 != 0 {
                        i + (h0.trailing_zeros() >> 3) as usize
                    } else {
                        i + 8 + (h1.trailing_zeros() >> 3) as usize
                    };
                    return true;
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
        0xE0 => {
            if i + 18 > len {
                return true;
            }
            match unsafe { *bytes.get_unchecked(i + 1) } & 0xFE {
                0xA4 => scan_e0_nfc_16::<COMPAT, 0xA4>(bytes, idx),
                0xAE => scan_e0_nfc_16::<COMPAT, 0xAE>(bytes, idx),
                0xB8 => scan_e0_nfc_16::<COMPAT, 0xB8>(bytes, idx),
                _ => true,
            }
        }
        0xC2 | 0xC4 | 0xC5 if COMPAT => {
            if i + 17 > len {
                return true;
            }
            while i + 17 <= len {
                let a0 = unsafe { read_u64_le(bytes, i) };
                let a1 = unsafe { read_u64_le(bytes, i + 1) };
                let b0 = unsafe { read_u64_le(bytes, i + 8) };
                let b1 = unsafe { read_u64_le(bytes, i + 9) };
                let h0 = hot_latin_nfkc_8(a0, a1);
                let h1 = hot_latin_nfkc_8(b0, b1);
                if (h0 | h1) != 0 {
                    *idx = if h0 != 0 {
                        i + (h0.trailing_zeros() >> 3) as usize
                    } else {
                        i + 8 + (h1.trailing_zeros() >> 3) as usize
                    };
                    return true;
                }
                i += 16;
                // Only exit to ASCII loop on 32B-like long runs (two consecutive pure-ASCII 8B words
                // are common in Latin-1 words, so keep going unless the next 8B is also ASCII).
                if ((a0 | b0) & H) == 0 && i + 8 <= len && (unsafe { read_u64_le(bytes, i) } & H) == 0 {
                    *idx = i;
                    return false;
                }
            }
            *idx = i;
            false
        }
        _ => true,
    }
}

/// Scans `bytes` from `*idx` using 32B ASCII SWAR, 16B/8B Stage-1 SWAR, and 16B sticky Stage-2 SWAR.
/// Returns `true` with `*idx` at the next Stage-2 hit, or `false` if the rest is clean.
#[inline(always)]
fn find_next_nfc_hit_swar<const COMPAT: bool>(bytes: &[u8], idx: &mut usize) -> bool {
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

        // 2. Stage-1 calm-lead SWAR (16B/iter + 8B/iter).
        let mut hit_pos = usize::MAX;
        while i + 16 <= len {
            let w0 = unsafe { read_u64_le(bytes, i) };
            let w1 = unsafe { read_u64_le(bytes, i + 8) };
            let h0 = hot_stage1_nfc::<COMPAT>(w0);
            let h1 = hot_stage1_nfc::<COMPAT>(w1);
            if (h0 | h1) != 0 {
                hit_pos = if h0 != 0 {
                    i + (h0.trailing_zeros() >> 3) as usize
                } else {
                    i + 8 + (h1.trailing_zeros() >> 3) as usize
                };
                break;
            }
            i += 16;
            if ((w0 | w1) & H) == 0 {
                continue 'outer;
            }
        }
        if hit_pos == usize::MAX {
            while i + 8 <= len {
                let w = unsafe { read_u64_le(bytes, i) };
                let h = hot_stage1_nfc::<COMPAT>(w);
                if h != 0 {
                    hit_pos = i + (h.trailing_zeros() >> 3) as usize;
                    break;
                }
                i += 8;
            }
        }

        if hit_pos == usize::MAX {
            // Remaining `< 8` bytes: skip any continuation bytes of already-verified chars.
            while i < len && (unsafe { *bytes.get_unchecked(i) } & 0xC0) == 0x80 {
                i += 1;
            }
            while i < len {
                let b0 = unsafe { *bytes.get_unchecked(i) };
                if b0 < 0x80 {
                    i += 1;
                    continue;
                }
                let hit = if COMPAT {
                    is_nfkc_stage2_hit(bytes, i, b0)
                } else {
                    is_stage2_hit(bytes, i, b0)
                };
                if !hit {
                    i += utf8_char_len(b0);
                    continue;
                }
                *idx = i;
                return true;
            }
            *idx = len;
            return false;
        }

        // 3. Stage-2 sticky SWAR for script-heavy leads, then exact Stage-2 check.
        i = hit_pos;
        let b0 = unsafe { *bytes.get_unchecked(i) };
        if !scan_sticky_nfc_swar::<COMPAT>(bytes, &mut i, b0) {
            continue;
        }
        let skip = try_ascii_bridge_skip::<COMPAT>(bytes, i);
        if skip != 0 {
            i += skip;
            continue;
        }
        let b0 = unsafe { *bytes.get_unchecked(i) };
        if b0 == 0xE0 {
            let skip = safe_e0_mark_skip::<COMPAT, false>(bytes, i);
            if skip != 0 {
                i += skip;
                continue;
            }
        }
        let hit = if COMPAT {
            is_nfkc_stage2_hit(bytes, i, b0)
        } else {
            is_stage2_hit(bytes, i, b0)
        };
        if !hit {
            i += utf8_char_len(b0);
            continue;
        }
        *idx = i;
        return true;
    }
    *idx = len;
    false
}

pub(crate) fn nfc_from<const COMPAT: bool>(text: &str, mut i: usize, out: &mut Option<String>, written: &mut usize) {
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let bytes = text.as_bytes();
    let len = bytes.len();

    while i < len && (bytes[i] & 0xC0) == 0x80 {
        i += 1;
    }

    while find_next_nfc_hit_swar::<COMPAT>(bytes, &mut i) {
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

    while find_next_nfc_hit_swar::<COMPAT>(bytes, &mut i) {
        let (c, next_i) = decode_utf8(bytes, i);
        let id = prop_id(c);
        if id <= max_calm {
            i = next_i;
            continue;
        }
        let (span_start, span_end, already_norm) = verify_span::<COMPAT>(bytes, i, c, id, next_i);
        if !already_norm && !span_is_nfc_exact::<COMPAT>(bytes, span_start, span_end) {
            return false;
        }
        i = span_end;
    }
    true
}

#[inline(always)]
pub(crate) fn is_nfd_stage2_hit(bytes: &[u8], i: usize, b0: u8) -> bool {
    if ((HOT_BITS_NFD >> (b0 & 63)) & 1) == 0 {
        return false;
    }
    // SAFETY: `i` is a valid UTF-8 lead byte in `bytes`.
    unsafe {
        if b0 == 0xEB || b0 == 0xEC {
            return true;
        }
        let b1 = *bytes.get_unchecked(i + 1);
        if (b0 == 0xEA && b1 >= 0xB0) || (b0 == 0xED && b1 <= 0x9E) {
            return true;
        }
        let g = *DATA.0.get_unchecked(OFF_NFD_G + (b0 & 63) as usize);
        let (slot, next) = if b0 >= 0xE0 {
            let b2 = *bytes.get_unchecked(i + 2);
            ((g.wrapping_add(b1) & 127) as usize, b2)
        } else {
            ((g & 127) as usize, b1)
        };
        let owner = *DATA.0.get_unchecked(OFF_NFD_V + slot);
        if owner != b0 {
            return false;
        }
        ((read_u64(OFF_NFD_HOT_BITS + slot * 8) >> (next & 63)) & 1) != 0
    }
}

#[inline(always)]
pub(crate) fn is_nfkd_stage2_hit(bytes: &[u8], i: usize, b0: u8) -> bool {
    if ((HOT_BITS_NFKD >> (b0 & 63)) & 1) == 0 {
        return false;
    }
    // SAFETY: `i` is a valid UTF-8 lead byte in `bytes`.
    unsafe {
        if b0 == 0xEB || b0 == 0xEC {
            return true;
        }
        let b1 = *bytes.get_unchecked(i + 1);
        if b0 < 0xE0 {
            let idx = (b0 & 31) as usize;
            return ((read_u64(OFF_NFKD_2B_HOT_BITS + idx * 8) >> (b1 & 63)) & 1) != 0;
        }
        if (b0 == 0xEA && b1 >= 0xB0) || (b0 == 0xED && b1 <= 0x9E) {
            return true;
        }
        let b2 = *bytes.get_unchecked(i + 2);
        if b0 == 0xE2 {
            let m = (b1 & 63) as usize;
            if m == 0 {
                return ((NFKC_E2_80_BITS >> (b2 & 63)) & 1) != 0;
            }
            let lo = *DATA.0.get_unchecked(OFF_NFKD_E2_LO + m);
            let len = *DATA.0.get_unchecked(OFF_NFKD_E2_LEN + m);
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
            let lo = *DATA.0.get_unchecked(OFF_NFKD_F0_LO + m);
            let len = *DATA.0.get_unchecked(OFF_NFKD_F0_LEN + m);
            return b2.wrapping_sub(lo) <= len;
        }
        let g = *DATA.0.get_unchecked(OFF_NFKD_G + (b0 & 63) as usize);
        let slot = (g.wrapping_add(b1) & 127) as usize;
        if *DATA.0.get_unchecked(OFF_NFKD_V + slot) != b0 {
            return false;
        }
        ((read_u64(OFF_NFKD_HOT_BITS + slot * 8) >> (b2 & 63)) & 1) != 0
    }
}

/// Fast check whether the character at `next` is provably NFD/NFKD-calm (so a preceding
/// single non-decomposing combining mark like `CC 80..BF` or `E3 82 99/9A` is guaranteed clean).
#[inline(always)]
fn is_next_nfd_calm<const COMPAT: bool>(bytes: &[u8], next: usize) -> bool {
    if next >= bytes.len() {
        return true;
    }
    let nb = unsafe { *bytes.get_unchecked(next) };
    if nb < 0x80 {
        return true;
    }
    if COMPAT {
        !is_nfkd_stage2_hit(bytes, next, nb)
    } else {
        !is_nfd_stage2_hit(bytes, next, nb)
    }
}

#[inline(always)]
const fn hot_ko_nfd_8(w0: u64, w1: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let e1_jamo = eq_6(v0, 0x21) & eq_6(w1 & 0x3C3C_3C3C_3C3C_3C3C, 0x04);
    leads & !(e1_jamo | in_7(v0, 0x24, 0x2A))
}

#[inline(always)]
const fn hot_ru_nfd_8(w0: u64, w1: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    let d0 = eq_6(v0, 0x10) & ge_7(v1, 0x1A) & ne_6(v1, 0x39);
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
    leads & !(d8 | d9)
}

#[inline(always)]
const fn hot_cc_nfd_8<const COMPAT: bool>(w0: u64, w2: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    // `CC 80..BF` followed immediately by ASCII (`!w2` has bit 7 = 1) is provably isolated & NFD/NFKD-clean!
    let cc_ok = eq_6(v0, 0x0C) & !w2;
    let calm = if COMPAT { cc_ok } else { cc_ok | eq_6(v0, 0x02) };
    leads & !calm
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
        let e3_80 = eq_6(v0, 0x23) & eq_6(v1, 0x00) & !in_7(v2, 0x2A, 0x30);
        let ef_calm = eq_6(v0, 0x2F) & ge_7(v1, 0x39);
        leads & !(in_7(v0, 0x24, 0x2A) | e3_80 | ef_calm)
    }
}

#[inline(always)]
const fn hot_e0_nfd_8<const COMPAT: bool, const SUB: u8>(w0: u64, w1: u64, w2: u64) -> u64 {
    let leads = w0 & (w0 << 1) & H;
    let v0 = w0 & V6;
    let v1 = w1 & V6;
    let v2 = w2 & V6;
    let is_e0 = eq_6(v0, 0x20);
    let calm = if SUB == 0xA4 {
        let a4_ok = ne_6(v2, 0x29) & ne_6(v2, 0x31) & ne_6(v2, 0x34) & ne_6(v2, 0x3C);
        is_e0 & ((eq_6(v1, 0x24) & a4_ok) | (eq_6(v1, 0x25) & ne_6(v2, 0x0D) & !in_7(v2, 0x11, 0x20)))
    } else if SUB == 0xAE {
        is_e0 & ((eq_6(v1, 0x2E) & ne_6(v2, 0x14)) | (eq_6(v1, 0x2F) & !in_7(v2, 0x0A, 0x0E)))
    } else {
        let b8_ok = if COMPAT {
            !in_7(v2, 0x38, 0x3B) & ne_6(v2, 0x33)
        } else {
            !in_7(v2, 0x38, 0x3B)
        };
        is_e0 & ((eq_6(v1, 0x38) & b8_ok) | (eq_6(v1, 0x39) & !in_7(v2, 0x08, 0x0C)))
    };
    leads & !calm
}

#[inline(always)]
fn scan_e0_nfd_16<const COMPAT: bool, const SUB: u8>(bytes: &[u8], idx: &mut usize) -> bool {
    let len = bytes.len();
    let mut i = *idx;
    while i + 18 <= len {
        let a0 = unsafe { read_u64_le(bytes, i) };
        let a1 = unsafe { read_u64_le(bytes, i + 1) };
        let a2 = unsafe { read_u64_le(bytes, i + 2) };
        let b0 = unsafe { read_u64_le(bytes, i + 8) };
        let b1 = unsafe { read_u64_le(bytes, i + 9) };
        let b2 = unsafe { read_u64_le(bytes, i + 10) };
        let h0 = hot_e0_nfd_8::<COMPAT, SUB>(a0, a1, a2);
        let h1 = hot_e0_nfd_8::<COMPAT, SUB>(b0, b1, b2);
        if (h0 | h1) != 0 {
            let pos = if h0 != 0 {
                i + (h0.trailing_zeros() >> 3) as usize
            } else {
                i + 8 + (h1.trailing_zeros() >> 3) as usize
            };
            if unsafe { *bytes.get_unchecked(pos) } == 0xE0 {
                let skip = safe_e0_mark_skip::<COMPAT, true>(bytes, pos);
                if skip != 0 {
                    i = pos + skip;
                    continue;
                }
            }
            *idx = pos;
            return true;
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

/// Sticky 16B/iter SWAR Stage-2 scanner for NFD/NFKD scripts (`ko` Jamo `E1`, `ru` `D0/D1`,
/// `ar` `D8/D9`, `latin1` `CC`, `zh` `E3 80`/`EF`, `ja` `E3`, `hi`/`ta`/`th` `E0`).
#[inline(always)]
fn scan_sticky_nfd_swar<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, b0: u8) -> bool {
    let len = bytes.len();
    let mut i = *idx;
    match b0 {
        0xE1 => {
            if i + 17 > len {
                return true;
            }
            while i + 17 <= len {
                let a0 = unsafe { read_u64_le(bytes, i) };
                let a1 = unsafe { read_u64_le(bytes, i + 1) };
                let b0 = unsafe { read_u64_le(bytes, i + 8) };
                let b1 = unsafe { read_u64_le(bytes, i + 9) };
                let h0 = hot_ko_nfd_8(a0, a1);
                let h1 = hot_ko_nfd_8(b0, b1);
                if (h0 | h1) != 0 {
                    *idx = if h0 != 0 {
                        i + (h0.trailing_zeros() >> 3) as usize
                    } else {
                        i + 8 + (h1.trailing_zeros() >> 3) as usize
                    };
                    return true;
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
        0xD0 | 0xD1 => {
            if i + 17 > len {
                return true;
            }
            while i + 17 <= len {
                let a0 = unsafe { read_u64_le(bytes, i) };
                let a1 = unsafe { read_u64_le(bytes, i + 1) };
                let b0 = unsafe { read_u64_le(bytes, i + 8) };
                let b1 = unsafe { read_u64_le(bytes, i + 9) };
                let h0 = hot_ru_nfd_8(a0, a1);
                let h1 = hot_ru_nfd_8(b0, b1);
                if (h0 | h1) != 0 {
                    let pos = if h0 != 0 {
                        i + (h0.trailing_zeros() >> 3) as usize
                    } else {
                        i + 8 + (h1.trailing_zeros() >> 3) as usize
                    };
                    if unsafe { *bytes.get_unchecked(pos) } == 0xCC && is_next_nfd_calm::<COMPAT>(bytes, pos + 2) {
                        i = pos + 2;
                        continue;
                    }
                    *idx = pos;
                    return true;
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
        0xD8 | 0xD9 => {
            if i + 17 > len {
                return true;
            }
            while i + 17 <= len {
                let a0 = unsafe { read_u64_le(bytes, i) };
                let a1 = unsafe { read_u64_le(bytes, i + 1) };
                let b0 = unsafe { read_u64_le(bytes, i + 8) };
                let b1 = unsafe { read_u64_le(bytes, i + 9) };
                let h0 = hot_ar_nfd_8(a0, a1);
                let h1 = hot_ar_nfd_8(b0, b1);
                if (h0 | h1) != 0 {
                    *idx = if h0 != 0 {
                        i + (h0.trailing_zeros() >> 3) as usize
                    } else {
                        i + 8 + (h1.trailing_zeros() >> 3) as usize
                    };
                    return true;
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
        0xCC => {
            if i + 18 > len {
                return true;
            }
            while i + 18 <= len {
                let a0 = unsafe { read_u64_le(bytes, i) };
                let a2 = unsafe { read_u64_le(bytes, i + 2) };
                let b0 = unsafe { read_u64_le(bytes, i + 8) };
                let b2 = unsafe { read_u64_le(bytes, i + 10) };
                let h0 = hot_cc_nfd_8::<COMPAT>(a0, a2);
                let h1 = hot_cc_nfd_8::<COMPAT>(b0, b2);
                if (h0 | h1) != 0 {
                    *idx = if h0 != 0 {
                        i + (h0.trailing_zeros() >> 3) as usize
                    } else {
                        i + 8 + (h1.trailing_zeros() >> 3) as usize
                    };
                    return true;
                }
                i += 16;
                if ((a0 | b0) & H) == 0 && i + 8 <= len && (unsafe { read_u64_le(bytes, i) } & H) == 0 {
                    *idx = i;
                    return false;
                }
            }
            *idx = i;
            false
        }
        0xE3 | 0xEF
            if (b0 == 0xE3 && unsafe { *bytes.get_unchecked(i + 1) } == 0x80)
                || (!COMPAT && b0 == 0xEF && unsafe { *bytes.get_unchecked(i + 1) } >= 0xB9) =>
        {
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
                let h0 = hot_cjk_nfd_8::<COMPAT>(a0, a1, a2);
                let h1 = hot_cjk_nfd_8::<COMPAT>(b0, b1, b2);
                if (h0 | h1) != 0 {
                    *idx = if h0 != 0 {
                        i + (h0.trailing_zeros() >> 3) as usize
                    } else {
                        i + 8 + (h1.trailing_zeros() >> 3) as usize
                    };
                    return true;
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
        0xE3 => {
            // Japanese Already-NFD/NFKD Kana + Kanji tight bitset scanner (`OFF_NFD/NFKD_HOT_BITS`).
            let g_e3 = unsafe {
                *DATA
                    .0
                    .get_unchecked((if COMPAT { OFF_NFKD_G } else { OFF_NFD_G }) + 0x23)
            };
            let v_off = if COMPAT { OFF_NFKD_V } else { OFF_NFD_V };
            let bits_off = if COMPAT { OFF_NFKD_HOT_BITS } else { OFF_NFD_HOT_BITS };
            while i < len {
                let c0 = unsafe { *bytes.get_unchecked(i) };
                if c0 < 0x80 {
                    i += 1;
                    continue;
                }
                if c0 == 0xE3 {
                    let b1 = unsafe { *bytes.get_unchecked(i + 1) };
                    let b2 = unsafe { *bytes.get_unchecked(i + 2) };
                    let slot = (g_e3.wrapping_add(b1) & 127) as usize;
                    let hit = unsafe {
                        *DATA.0.get_unchecked(v_off + slot) == 0xE3
                            && ((read_u64(bits_off + slot * 8) >> (b2 & 63)) & 1) != 0
                    };
                    if !hit {
                        i += 3;
                        continue;
                    }
                    if b1 == 0x82 && (b2 == 0x99 || b2 == 0x9A) && is_next_nfd_calm::<COMPAT>(bytes, i + 3) {
                        i += 3;
                        continue;
                    }
                    *idx = i;
                    return true;
                }
                if c0.wrapping_sub(0xE4) <= 5 {
                    i += 3;
                    continue;
                }
                *idx = i;
                return true;
            }
            *idx = len;
            false
        }
        0xE0 => {
            if i + 18 > len {
                return true;
            }
            match unsafe { *bytes.get_unchecked(i + 1) } & 0xFE {
                0xA4 => scan_e0_nfd_16::<COMPAT, 0xA4>(bytes, idx),
                0xAE => scan_e0_nfd_16::<COMPAT, 0xAE>(bytes, idx),
                0xB8 => scan_e0_nfd_16::<COMPAT, 0xB8>(bytes, idx),
                _ => true,
            }
        }
        _ => true,
    }
}

#[inline(always)]
fn find_next_nfd_hit_swar<const COMPAT: bool>(bytes: &[u8], idx: &mut usize) -> bool {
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
        if non_ascii_w != 0 {
            let pos = i + ((non_ascii_w & H).trailing_zeros() >> 3) as usize;
            let skip = try_ascii_bridge_skip::<COMPAT>(bytes, pos);
            if skip != 0 {
                i = pos + skip;
                continue 'outer;
            }
        }

        // 2. Stage-1 calm-lead SWAR (16B/iter + 8B/iter).
        let mut hit_pos = usize::MAX;
        while i + 16 <= len {
            let w0 = unsafe { read_u64_le(bytes, i) };
            let w1 = unsafe { read_u64_le(bytes, i + 8) };
            let h0 = hot_stage1_nfd::<COMPAT>(w0);
            let h1 = hot_stage1_nfd::<COMPAT>(w1);
            if (h0 | h1) != 0 {
                hit_pos = if h0 != 0 {
                    i + (h0.trailing_zeros() >> 3) as usize
                } else {
                    i + 8 + (h1.trailing_zeros() >> 3) as usize
                };
                break;
            }
            i += 16;
            if ((w0 | w1) & H) == 0 {
                continue 'outer;
            }
        }
        if hit_pos == usize::MAX {
            while i + 8 <= len {
                let w = unsafe { read_u64_le(bytes, i) };
                let h = hot_stage1_nfd::<COMPAT>(w);
                if h != 0 {
                    hit_pos = i + (h.trailing_zeros() >> 3) as usize;
                    break;
                }
                i += 8;
            }
        }

        if hit_pos == usize::MAX {
            while i < len && (unsafe { *bytes.get_unchecked(i) } & 0xC0) == 0x80 {
                i += 1;
            }
            while i < len {
                let b0 = unsafe { *bytes.get_unchecked(i) };
                if b0 < 0x80 {
                    i += 1;
                    continue;
                }
                let hit = if COMPAT {
                    is_nfkd_stage2_hit(bytes, i, b0)
                } else {
                    is_nfd_stage2_hit(bytes, i, b0)
                };
                if !hit {
                    i += utf8_char_len(b0);
                    continue;
                }
                *idx = i;
                return true;
            }
            *idx = len;
            return false;
        }

        // 3. Sticky Stage-2 SWAR, then fast skips for emoji/ZWJ/VS16/isolated marks.
        i = hit_pos;
        let b0 = unsafe { *bytes.get_unchecked(i) };
        if !scan_sticky_nfd_swar::<COMPAT>(bytes, &mut i, b0) {
            continue;
        }
        let skip = try_ascii_bridge_skip::<COMPAT>(bytes, i);
        if skip != 0 {
            i += skip;
            continue;
        }
        let b0 = unsafe { *bytes.get_unchecked(i) };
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
        if b0 == 0xE0 {
            let skip = safe_e0_mark_skip::<COMPAT, true>(bytes, i);
            if skip != 0 {
                i += skip;
                continue;
            }
        }
        let hit = if COMPAT {
            is_nfkd_stage2_hit(bytes, i, b0)
        } else {
            is_nfd_stage2_hit(bytes, i, b0)
        };
        if !hit {
            i += utf8_char_len(b0);
            continue;
        }
        *idx = i;
        return true;
    }
    *idx = len;
    false
}

pub(crate) fn nfd_from<const COMPAT: bool>(text: &str, mut i: usize, out: &mut Option<String>, written: &mut usize) {
    let bytes = text.as_bytes();
    let len = bytes.len();

    while i < len && (bytes[i] & 0xC0) == 0x80 {
        i += 1;
    }

    while find_next_nfd_hit_swar::<COMPAT>(bytes, &mut i) {
        let (c, next_i) = decode_utf8(bytes, i);
        let id = prop_id(c);
        let calm = if COMPAT { is_nfkd_calm(id) } else { is_nfd_calm(id) };
        if calm {
            i = next_i;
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

    while find_next_nfd_hit_swar::<COMPAT>(bytes, &mut i) {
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

pub(crate) fn nfc_into<const COMPAT: bool>(text: &str, dst: &mut String) {
    dst.reserve(text.len());
    let mut out = Some(core::mem::take(dst));
    let mut written = 0usize;
    nfc_from::<COMPAT>(text, 0, &mut out, &mut written);
    let mut s = out.unwrap();
    s.push_str(&text[written..]);
    *dst = s;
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

pub(crate) fn nfc(text: &str) -> Cow<'_, str> {
    let mut out: Option<String> = None;
    let mut written = 0usize;
    nfc_from::<false>(text, 0, &mut out, &mut written);
    match out {
        None => Cow::Borrowed(text),
        Some(mut s) => {
            s.push_str(&text[written..]);
            Cow::Owned(s)
        }
    }
}

pub(crate) fn is_nfc(text: &str) -> bool {
    is_nfc_from::<false>(text, 0)
}

pub(crate) fn nfd(text: &str) -> Cow<'_, str> {
    let mut out: Option<String> = None;
    let mut written = 0usize;
    nfd_from::<false>(text, 0, &mut out, &mut written);
    match out {
        None => Cow::Borrowed(text),
        Some(mut s) => {
            s.push_str(&text[written..]);
            Cow::Owned(s)
        }
    }
}

pub(crate) fn is_nfd(text: &str) -> bool {
    is_nfd_from::<false>(text, 0)
}

pub(crate) fn nfkc(text: &str) -> Cow<'_, str> {
    let mut out: Option<String> = None;
    let mut written = 0usize;
    nfc_from::<true>(text, 0, &mut out, &mut written);
    match out {
        None => Cow::Borrowed(text),
        Some(mut s) => {
            s.push_str(&text[written..]);
            Cow::Owned(s)
        }
    }
}

pub(crate) fn is_nfkc(text: &str) -> bool {
    is_nfc_from::<true>(text, 0)
}

pub(crate) fn nfkd(text: &str) -> Cow<'_, str> {
    let mut out: Option<String> = None;
    let mut written = 0usize;
    nfd_from::<true>(text, 0, &mut out, &mut written);
    match out {
        None => Cow::Borrowed(text),
        Some(mut s) => {
            s.push_str(&text[written..]);
            Cow::Owned(s)
        }
    }
}

pub(crate) fn is_nfkd(text: &str) -> bool {
    is_nfd_from::<true>(text, 0)
}
