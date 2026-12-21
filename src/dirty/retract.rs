//! Boundary exit-retract helpers for fixed-stride SIMD Hangul, Kana, and Latin streaming kernels.

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
use super::{is_hard_nfd_boundary, kana_idx};
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
use crate::tables::*;

/// Exit retract of the fixed-stride Hangul `NFD -> NFC/NFKC` kernels, once per Hangul run:
/// 1. Back up to the start of a character cut by `i`, dropping the output of its owned bytes
///    (1 B each for a copied character or an `L`, none for a dropped `V`/`T`). A cut `V`/`T`
///    leaves `i` on a jamo that is not `L`, so step 2 retracts its whole syllable.
/// 2. If `bytes[i]` is neither ASCII nor `L`, retract one complete character/syllable so no
///    combining mark or trailing jamo at `i` can interact with or rewind past `*written`.
///
/// # Safety
/// `bytes[start_i..i]` was streamed into the output ending at `d` (copied and `L` bytes 1:1, `V`/`T`
/// dropped), `start_i` is a character boundary at an `L` jamo and `i <= bytes.len()`.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
#[inline(always)]
pub(crate) unsafe fn hangul_nfc_exit_retract(
    bytes: &[u8],
    start_i: usize,
    mut i: usize,
    mut d: *mut u8,
) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    if i > start_i && i < len {
        let is_l_at = |p: usize| -> bool {
            p + 3 <= len && unsafe { *ptr.add(p) == 0xE1 && *ptr.add(p + 1) == 0x84 && *ptr.add(p + 2) <= 0x92 }
        };
        let is_v_at = |p: usize| -> bool {
            p + 3 <= len
                && unsafe {
                    *ptr.add(p) == 0xE1 && *ptr.add(p + 1) == 0x85 && (*ptr.add(p + 2)).wrapping_sub(0xA1) <= 20
                }
        };
        let is_t_at = |p: usize| -> bool {
            p + 3 <= len
                && unsafe {
                    *ptr.add(p) == 0xE1
                        && ((*ptr.add(p + 1) == 0x86 && *ptr.add(p + 2) >= 0xA8)
                            || (*ptr.add(p + 1) == 0x87 && *ptr.add(p + 2) <= 0x82))
                }
        };

        let mut j = i;
        while (unsafe { *ptr.add(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            if !(is_v_at(j) || is_t_at(j)) {
                d = unsafe { d.sub(i - j) };
            }
            i = j;
        }

        if i > start_i && i < len && unsafe { *ptr.add(i) } >= 0x80 && !is_l_at(i) {
            let mut p = i - 1;
            while (unsafe { *ptr.add(p) } & 0xC0) == 0x80 {
                p -= 1;
            }
            if p >= start_i + 6 && is_t_at(p) && is_v_at(p - 3) && is_l_at(p - 6) {
                d = unsafe { d.sub(3) };
                i = p - 6;
            } else if p >= start_i + 3 && is_v_at(p) && is_l_at(p - 3) {
                d = unsafe { d.sub(3) };
                i = p - 3;
            } else {
                d = unsafe { d.sub(i - p) };
                i = p;
            }
        }
    }
    (i, d)
}

/// Returns `true` iff `ptr[p..p+clen]` is Fullwidth ASCII (`U+FF01..=U+FF5E`) or Ideographic Space
/// (`U+3000`), which the `COMPAT` Kana/CJK streaming kernels contract `3 B -> 1 B` ASCII.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
#[inline(always)]
unsafe fn is_fullwidth_or_3000_bytes(ptr: *const u8, p: usize, clen: usize) -> bool {
    if clen != 3 {
        return false;
    }
    let b0 = unsafe { *ptr.add(p) };
    let b1 = unsafe { *ptr.add(p + 1) };
    let b2 = unsafe { *ptr.add(p + 2) };
    (b0 == 0xEF && ((b1 == 0xBC && b2 >= 0x81) || (b1 == 0xBD && b2 <= 0x9E)))
        || (b0 == 0xE3 && b1 == 0x80 && b2 == 0x80)
}

/// Exit retract for the fixed-stride Kana/CJK `NFD -> NFC/NFKC` streaming kernels:
/// 1. Backs up over any UTF-8 character cut at `i` (always a copied calm char, never a contracted char).
/// 2. If `bytes[i] >= 0x80`, retracts one preceding character, composed Kana (`6 B -> 3 B`), or
///    `COMPAT` Fullwidth ASCII / `U+3000` (`3 B -> 1 B`) so a following combining mark at `i` can
///    never interact with or rewind past `*written`.
///
/// # Safety
/// `bytes[start_i..i]` was streamed into the output ending at `d` (calm chars copied 1:1, algebraic
/// `3B Kana + E3 82 99/9A` written as 3 B, and if `FW_CONTRACT`, Fullwidth ASCII / `U+3000` written
/// as 1 B, never cutting inside a contracted char), `start_i` is a character boundary, and `i <= bytes.len()`.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
#[inline(always)]
pub(crate) unsafe fn kana_nfc_exit_retract<const FW_CONTRACT: bool>(
    bytes: &[u8],
    start_i: usize,
    mut i: usize,
    mut d: *mut u8,
) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    if i > start_i && i < len {
        let mut j = i;
        while (unsafe { *ptr.add(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            d = unsafe { d.sub(i - j) };
            i = j;
        }
        if i > start_i && unsafe { *ptr.add(i) } >= 0x80 {
            if i >= start_i + 6
                && unsafe {
                    *ptr.add(i - 3) == 0xE3
                        && *ptr.add(i - 2) == 0x82
                        && (*ptr.add(i - 1) == 0x99 || *ptr.add(i - 1) == 0x9A)
                }
            {
                d = unsafe { d.sub(3) };
                i -= 6;
            } else {
                let mut p = i - 1;
                while (unsafe { *ptr.add(p) } & 0xC0) == 0x80 {
                    p -= 1;
                }
                if FW_CONTRACT && unsafe { is_fullwidth_or_3000_bytes(ptr, p, i - p) } {
                    d = unsafe { d.sub(1) };
                } else {
                    d = unsafe { d.sub(i - p) };
                }
                i = p;
            }
        }
    }
    (i, d)
}

/// Exit retract for the fixed-stride Kana/CJK `NFC -> NFD/NFKD` streaming kernels:
/// 1. Backs up over any calm UTF-8 character cut at `i`.
/// 2. If `bytes[i]` is not a hard NFD boundary, retracts one preceding character (6 B if it was an
///    algebraic voiced Kana, 1 B if `FW_CONTRACT` and Fullwidth ASCII / `U+3000`, else its UTF-8
///    byte length) so a following mark reorders cleanly.
///
/// # Safety
/// `bytes[start_i..i]` was streamed into the output ending at `d` (calm chars copied 1:1, algebraic
/// voiced Kana expanded 3 B -> 6 B, and if `FW_CONTRACT`, Fullwidth ASCII / `U+3000` contracted
/// 3 B -> 1 B, never cutting inside a transformed char), `start_i` is a character boundary, and
/// `i <= bytes.len()`.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
#[inline(always)]
pub(crate) unsafe fn kana_nfd_exit_retract<const FW_CONTRACT: bool>(
    bytes: &[u8],
    start_i: usize,
    mut i: usize,
    mut d: *mut u8,
) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    if i > start_i && i < len {
        let mut j = i;
        while (unsafe { *ptr.add(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            let emitted = if j + 2 < len && unsafe { *ptr.add(j) } == 0xE3 && {
                let cp = 0x3000u32
                    | (((unsafe { *ptr.add(j + 1) } & 0x3F) as u32) << 6)
                    | (unsafe { *ptr.add(j + 2) } & 0x3F) as u32;
                let h = kana_idx(cp);
                h < 64 && ((KANA_VOICED_64 >> h) & 1) != 0
            } {
                (i - j) * 2
            } else if FW_CONTRACT && j + 2 < len && unsafe { is_fullwidth_or_3000_bytes(ptr, j, 3) } {
                1
            } else {
                i - j
            };
            d = unsafe { d.sub(emitted) };
            i = j;
        }
        if i > start_i && !is_hard_nfd_boundary(bytes, i) {
            let mut p = i - 1;
            while (unsafe { *ptr.add(p) } & 0xC0) == 0x80 {
                p -= 1;
            }
            if i - p == 3 && unsafe { *ptr.add(p) } == 0xE3 {
                let cp = 0x3000u32
                    | (((unsafe { *ptr.add(p + 1) } & 0x3F) as u32) << 6)
                    | (unsafe { *ptr.add(p + 2) } & 0x3F) as u32;
                let h = kana_idx(cp);
                if h < 64 && ((KANA_VOICED_64 >> h) & 1) != 0 {
                    d = unsafe { d.sub(6) };
                    i = p;
                    return (i, d);
                }
            }
            if FW_CONTRACT && unsafe { is_fullwidth_or_3000_bytes(ptr, p, i - p) } {
                d = unsafe { d.sub(1) };
            } else {
                d = unsafe { d.sub(i - p) };
            }
            i = p;
        }
    }
    (i, d)
}

/// Exit retract for the fixed-stride Latin `NFD -> NFC/NFKC` streaming kernels:
/// 1. Backs up over any char or composed `ASCII + CC + b2` pair cut at `i`.
/// 2. If `bytes[i] >= 0x80`, retracts one preceding char or composed `ASCII + CC + b2` (`3 B -> 2 B`)
///    so a following combining mark at `i` can never interact with or rewind past `*written`.
///
/// # Safety
/// `bytes[start_i..i]` was streamed into the output ending at `d` (calm chars copied 1:1, every
/// `ASCII 40..7F + CC b2` with a 2-byte `ASCII_MARK_UTF8` entry written as `[o0, o1]`), `start_i`
/// is a character boundary with `bytes[start_i] != 0xCC`, and `i <= bytes.len()`.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
#[inline(always)]
pub(crate) unsafe fn latin_nfc_exit_retract(
    bytes: &[u8],
    start_i: usize,
    mut i: usize,
    mut d: *mut u8,
) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    if i > start_i && i < len {
        let mut j = i;
        while (unsafe { *ptr.add(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            if j == i - 1 && unsafe { *ptr.add(j) } == 0xCC {
                // Cut 2-mark Vietnamese `[a, CC1, m1, CC2 | m2]` (emitted 3 B `[E1, b1, b2]`).
                if j >= start_i + 3
                    && unsafe { *ptr.add(j - 2) } == 0xCC
                    && compose_viet_2m(unsafe { *ptr.add(j - 3) }, unsafe { *ptr.add(j - 1) }, unsafe {
                        *ptr.add(i)
                    })
                    .is_some()
                {
                    d = unsafe { d.sub(3) };
                    i = j - 3;
                    return (i, d);
                }
                if j > start_i {
                    let a = unsafe { *ptr.add(j - 1) };
                    if (a & 0xC0) == 0x40 {
                        let b2 = unsafe { *ptr.add(i) };
                        let u = ASCII_MARK_UTF8[(((b2 & 63) as usize) << 6) | (a & 63) as usize];
                        if u != 0 {
                            // Both 2B Latin/C6 (`[o0, o1]`) and 3B 1-mark/2-mark Vietnamese (`[0xE1, b1]`) emitted 2 B before `i`.
                            d = unsafe { d.sub(2) };
                            i = j - 1;
                            return (i, d);
                        }
                    }
                }
            }
            d = unsafe { d.sub(i - j) };
            i = j;
        }
        if i > start_i && unsafe { *ptr.add(i) } >= 0x80 {
            if i >= start_i + 5
                && unsafe { *ptr.add(i - 2) == 0xCC && *ptr.add(i - 4) == 0xCC }
                && compose_viet_2m(unsafe { *ptr.add(i - 5) }, unsafe { *ptr.add(i - 3) }, unsafe {
                    *ptr.add(i - 1)
                })
                .is_some()
            {
                d = unsafe { d.sub(3) };
                i -= 5;
                return (i, d);
            }
            // Cut 2-mark Vietnamese `[a, CC1, m1 | CC2, m2]` (emitted 3 B `[E1, b1, b2]`).
            if i >= start_i + 3
                && i + 1 < len
                && unsafe { *ptr.add(i) == 0xCC && *ptr.add(i - 2) == 0xCC }
                && compose_viet_2m(unsafe { *ptr.add(i - 3) }, unsafe { *ptr.add(i - 1) }, unsafe {
                    *ptr.add(i + 1)
                })
                .is_some()
            {
                d = unsafe { d.sub(3) };
                i -= 3;
                return (i, d);
            }
            if i >= start_i + 3 && unsafe { *ptr.add(i - 2) } == 0xCC {
                let a = unsafe { *ptr.add(i - 3) };
                if (a & 0xC0) == 0x40 {
                    let b2 = unsafe { *ptr.add(i - 1) };
                    let u = ASCII_MARK_UTF8[(((b2 & 63) as usize) << 6) | (a & 63) as usize];
                    if u != 0 {
                        d = unsafe { d.sub(if u == 0xFFFF { 3 } else { 2 }) };
                        i -= 3;
                        return (i, d);
                    }
                }
            }
            let mut p = i - 1;
            while (unsafe { *ptr.add(p) } & 0xC0) == 0x80 {
                p -= 1;
            }
            d = unsafe { d.sub(i - p) };
            i = p;
        }
    }
    (i, d)
}

/// Exit retract for the fixed-stride Latin `NFC -> NFD/NFKD` streaming kernels:
/// 1. Backs up over any calm UTF-8 char or cut decomposable `C3..C5` (`2 B` emitted for its lead).
/// 2. If `bytes[i]` is not a hard NFD boundary, retracts one preceding char (`3 B` if it was a
///    decomposable `C3..C5`, else its UTF-8 byte length) so a following mark reorders cleanly.
///
/// # Safety
/// `bytes[start_i..i]` was streamed into the output ending at `d` (calm chars copied 1:1,
/// decomposable `C3..C5` expanded 2 B -> 3 B with lead emitting 2 B and tail 1 B), `start_i` is
/// a character boundary, and `i <= bytes.len()`.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
#[inline(always)]
pub(crate) unsafe fn latin_nfd_exit_retract(
    bytes: &[u8],
    start_i: usize,
    mut i: usize,
    mut d: *mut u8,
) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let is_dec_lat = |p: usize| -> bool {
        let b0 = unsafe { *ptr.add(p) };
        let row = b0.wrapping_sub(0xC3);
        if row <= 2 {
            return LATIN_NFD_UTF8[((row as usize) << 6) | (unsafe { *ptr.add(p + 1) } & 63) as usize] > 1;
        }
        if b0 == 0xC6 {
            let b1 = unsafe { *ptr.add(p + 1) };
            return (b1 & 0xFE) == 0xA0 || b1 == 0xAF || b1 == 0xB0;
        }
        false
    };
    let is_dec_vi5 = |p: usize| -> bool {
        if unsafe { *ptr.add(p) } != 0xE1 {
            return false;
        }
        let b1 = unsafe { *ptr.add(p + 1) };
        if (b1 & 0xFE) != 0xBA {
            return false;
        }
        let b2 = unsafe { *ptr.add(p + 2) };
        let vidx = (((b1 & 1) << 5) | ((b2 & 63) >> 1)).wrapping_sub(16);
        vidx < 45 && VIET_NFD_M1.0[vidx as usize] != 0xCC
    };
    if i > start_i && i < len {
        let mut j = i;
        while (unsafe { *ptr.add(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            let emitted = if is_dec_lat(j) {
                2
            } else if j + 2 < len && is_dec_vi5(j) {
                (i - j) * 2
            } else {
                i - j
            };
            d = unsafe { d.sub(emitted) };
            i = j;
        }
        if i > start_i && !is_hard_nfd_boundary(bytes, i) {
            let mut p = i - 1;
            while (unsafe { *ptr.add(p) } & 0xC0) == 0x80 {
                p -= 1;
            }
            let emitted = if i - p == 2 && is_dec_lat(p) {
                3
            } else if i - p == 3 && is_dec_vi5(p) {
                5
            } else {
                i - p
            };
            d = unsafe { d.sub(emitted) };
            i = p;
        }
    }
    (i, d)
}

/// Exit retract for the fixed-stride Greek `NFC -> NFD/NFKD` streaming kernel:
/// each simple decomposing `CE/CF b1` emits 2 B (`[out_b0, base_b1]`) for its lead byte and
/// 2 B (`[0xCC, mark]`) for its trail byte (total 4 B).
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
#[inline(always)]
pub(crate) unsafe fn greek_nfd_exit_retract(
    bytes: &[u8],
    start_i: usize,
    mut i: usize,
    mut d: *mut u8,
) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let is_dec_greek = |p: usize| -> bool {
        let b0 = unsafe { *ptr.add(p) };
        (b0 & 0xFE) == 0xCE
            && (GREEK_NFD_META.0[(((b0 & 1) as usize) << 6) | (unsafe { *ptr.add(p + 1) } & 63) as usize] & 0x80) != 0
    };
    if i > start_i && i < len {
        let mut j = i;
        while (unsafe { *ptr.add(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            let emitted = if is_dec_greek(j) { 2 } else { i - j };
            d = unsafe { d.sub(emitted) };
            i = j;
        }
        if i > start_i && !is_hard_nfd_boundary(bytes, i) {
            let mut p = i - 1;
            while (unsafe { *ptr.add(p) } & 0xC0) == 0x80 {
                p -= 1;
            }
            let emitted = if i - p == 2 && is_dec_greek(p) { 4 } else { i - p };
            d = unsafe { d.sub(emitted) };
            i = p;
        }
    }
    (i, d)
}

/// Exit retract for the fixed-stride Greek `NFD -> NFC/NFKC` streaming kernel:
/// each composed `[CE/CF, b1, CC, 81/88] -> [out_b0, out_b1]` emits 1 B at `p`, 1 B at `p+1`,
/// and 0 B at `p+2`/`p+3`.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
#[inline(always)]
pub(crate) unsafe fn greek_nfc_exit_retract(
    bytes: &[u8],
    start_i: usize,
    mut i: usize,
    mut d: *mut u8,
) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let is_comp_greek = |p: usize| -> bool {
        let b0 = unsafe { *ptr.add(p) };
        if (b0 & 0xFE) != 0xCE || unsafe { *ptr.add(p + 2) } != 0xCC {
            return false;
        }
        let idx = (((b0 & 1) as usize) << 6) | (unsafe { *ptr.add(p + 1) } & 63) as usize;
        match unsafe { *ptr.add(p + 3) } {
            0x81 => GREEK_NFC_81.0[idx] != 0,
            0x88 => GREEK_NFC_88.0[idx] != 0,
            _ => false,
        }
    };
    if i > start_i && i < len {
        let mut j = i;
        while (unsafe { *ptr.add(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            if j == i - 1 && unsafe { *ptr.add(j) } == 0xCC && j >= start_i + 2 && is_comp_greek(j - 2) {
                d = unsafe { d.sub(2) };
                i = j - 2;
                return (i, d);
            }
            d = unsafe { d.sub(i - j) };
            i = j;
        }
        if i > start_i && unsafe { *ptr.add(i) } >= 0x80 {
            if i >= start_i + 4 && is_comp_greek(i - 4) {
                d = unsafe { d.sub(2) };
                i -= 4;
                return (i, d);
            }
            let mut p = i - 1;
            while (unsafe { *ptr.add(p) } & 0xC0) == 0x80 {
                p -= 1;
            }
            d = unsafe { d.sub(i - p) };
            i = p;
        }
    }
    (i, d)
}

/// Exit retract for the fixed-stride Arabic (`D8/D9`) `NFD -> NFC/NFKC` streaming kernels:
/// each composed `[D8/D9, b1, D9, 93..=95] -> [D8, out_b1]` emits 1 B at `p`, 1 B at `p+1`,
/// and 0 B at `p+2`/`p+3`.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
#[inline(always)]
pub(crate) unsafe fn arabic_nfc_exit_retract(
    bytes: &[u8],
    start_i: usize,
    mut i: usize,
    mut d: *mut u8,
) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let is_comp_arabic = |p: usize| -> bool {
        if p + 4 > len {
            return false;
        }
        let b0 = unsafe { *ptr.add(p) };
        let b1 = unsafe { *ptr.add(p + 1) };
        let m0 = unsafe { *ptr.add(p + 2) };
        let m1 = unsafe { *ptr.add(p + 3) };
        if m0 != 0xD9 {
            return false;
        }
        (b0 == 0xD8 && b1 == 0xA7 && m1.wrapping_sub(0x93) <= 2)
            || (b0 == 0xD9 && (b1 == 0x88 || b1 == 0x8A) && m1 == 0x94)
    };
    if i > start_i && i < len {
        let mut j = i;
        while (unsafe { *ptr.add(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            if j == i - 1 && unsafe { *ptr.add(j) } == 0xD9 && j >= start_i + 2 && is_comp_arabic(j - 2) {
                d = unsafe { d.sub(2) };
                i = j - 2;
                return (i, d);
            }
            d = unsafe { d.sub(i - j) };
            i = j;
        }
        if i > start_i && unsafe { *ptr.add(i) } >= 0x80 {
            if i >= start_i + 4 && is_comp_arabic(i - 4) {
                d = unsafe { d.sub(2) };
                i -= 4;
                return (i, d);
            }
            let mut p = i - 1;
            while (unsafe { *ptr.add(p) } & 0xC0) == 0x80 {
                p -= 1;
            }
            d = unsafe { d.sub(i - p) };
            i = p;
        }
    }
    (i, d)
}

/// Exit retract for the fixed-stride Tamil (`E0 AE/AF`) `NFD -> NFC/NFKC` streaming kernels:
/// each composed 6-byte cluster (`ஒ+ௗ -> ஔ`, `ெ+ா -> ொ`, `ே+ா -> ோ`, `ெ+ௗ -> ௌ`) emits 1 B
/// each at `p, p+1, p+2` (total 3 B) and 0 B at `p+3, p+4, p+5`.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
#[inline(always)]
pub(crate) unsafe fn tamil_nfc_exit_retract(
    bytes: &[u8],
    start_i: usize,
    mut i: usize,
    mut d: *mut u8,
) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let is_comp_tamil = |p: usize| -> bool {
        if p + 6 > len {
            return false;
        }
        let b0 = unsafe { *ptr.add(p) };
        let b1 = unsafe { *ptr.add(p + 1) };
        let b2 = unsafe { *ptr.add(p + 2) };
        let m0 = unsafe { *ptr.add(p + 3) };
        let m1 = unsafe { *ptr.add(p + 4) };
        let m2 = unsafe { *ptr.add(p + 5) };
        if b0 != 0xE0 || m0 != 0xE0 {
            return false;
        }
        (b1 == 0xAF && (b2 == 0x86 || b2 == 0x87) && m1 == 0xAE && m2 == 0xBE)
            || (m1 == 0xAF && m2 == 0x97 && ((b1 == 0xAE && b2 == 0x92) || (b1 == 0xAF && b2 == 0x86)))
    };
    let is_tamil_noncalm = |p: usize| -> bool {
        if p + 3 > len || unsafe { *ptr.add(p) } != 0xE0 {
            return false;
        }
        let b1 = unsafe { *ptr.add(p + 1) };
        let b2 = unsafe { *ptr.add(p + 2) };
        (b1 == 0xAE && b2 == 0xBE) || (b1 == 0xAF && (b2 == 0x8D || b2 == 0x97))
    };
    if i > start_i && i < len {
        let mut j = i;
        while (unsafe { *ptr.add(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            if j >= start_i + 3 && is_comp_tamil(j - 3) {
                d = unsafe { d.sub(3) };
                i = j - 3;
            } else {
                d = unsafe { d.sub(i - j) };
                i = j;
            }
        }
        // Retract at least one complete char/cluster if `bytes[i] >= 0x80`, and keep retracting
        // while `bytes[i]` is a non-calm Tamil char (`ா`/`்`/`ௗ`) so `verify_span` can never
        // rewind past `*written`.
        let mut need = i > start_i && unsafe { *ptr.add(i) } >= 0x80;
        while need {
            if i >= start_i + 6 && is_comp_tamil(i - 6) {
                d = unsafe { d.sub(3) };
                i -= 6;
            } else {
                let mut p = i - 1;
                while (unsafe { *ptr.add(p) } & 0xC0) == 0x80 {
                    p -= 1;
                }
                d = unsafe { d.sub(i - p) };
                i = p;
            }
            need = i > start_i && is_tamil_noncalm(i);
        }
    }
    (i, d)
}
