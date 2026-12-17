//! Compile-time algebraic lookup tables (Kana, Latin-1/Ext-A, ASCII+mark) and exhaustive proofs.

use super::*;

/// Japanese Hiragana (`U+3040..=U+307F`) & Katakana (`U+30A0..=U+30DF`, `+0x60` copy!)
/// dakuten (`±1` + `U+3099`) and handakuten (`±2` + `U+309A`) bitmasks (both directions from 2 `u64`s).
pub(crate) const KANA_DAKUTEN_64: u64 = (1 << 0x0C)
    | (1 << 0x0E)
    | (1 << 0x10)
    | (1 << 0x12)
    | (1 << 0x14)
    | (1 << 0x16)
    | (1 << 0x18)
    | (1 << 0x1A)
    | (1 << 0x1C)
    | (1 << 0x1E)
    | (1 << 0x20)
    | (1 << 0x22)
    | (1 << 0x25)
    | (1 << 0x27)
    | (1 << 0x29)
    | (1 << 0x30)
    | (1 << 0x33)
    | (1 << 0x36)
    | (1 << 0x39)
    | (1 << 0x3C);
pub(crate) const KANA_HANDAKUTEN_64: u64 = (1 << 0x31) | (1 << 0x34) | (1 << 0x37) | (1 << 0x3A) | (1 << 0x3D);
pub(crate) const KANA_VOICED_64: u64 = KANA_DAKUTEN_64 | KANA_HANDAKUTEN_64;

#[repr(C, align(64))]
pub(crate) struct Align64(pub(crate) [u8; 64]);

/// Exact `U+3000..=U+30FF` (`E3 80..83`) non-calm bitsets excluding `U+3099`/`U+309A`:
/// - `bytes[0..32]`: NFD non-calm (bit `cp & 255` is 1 iff `!is_nfd_calm(cp) && cp != 3099 && cp != 309A`)
/// - `bytes[32..64]`: NFKD non-calm (bit `cp & 255` is 1 iff `!is_nfkd_calm(cp) && cp != 3099 && cp != 309A`)
///
/// Indexed by `(((b1 - 0x80) << 3) | ((b2 >> 3) & 7))` (+ 32 for NFKD) in a single `vpermb`.
pub(crate) static E3_NFD_NONCALM_ZMM: Align64 = {
    let mut t = [0u8; 64];
    let mut k = 0usize;
    while k < 256 {
        let cp = 0x3000 + k as u32;
        if cp != 0x3099 && cp != 0x309A {
            let block = (cp >> 6) as usize;
            let off = OFF_BLOCK_IDX + block * 2;
            let row = u16::from_le_bytes([DATA.0[off], DATA.0[off + 1]]) as usize;
            let id = DATA.0[OFF_ROWS + (row << 6) + (cp & 63) as usize];
            let ccc = DATA.0[OFF_META + (id as usize) * 2];
            let flags = DATA.0[OFF_META + (id as usize) * 2 + 1];
            let nfd_calm = ccc == 0 && (flags & FLAG_DECOMP) == 0;
            let nfkd_calm = nfd_calm && (flags & FLAG_COMPAT_DECOMP) == 0;
            if !nfd_calm {
                t[k >> 3] |= 1 << (k & 7);
            }
            if !nfkd_calm {
                t[32 + (k >> 3)] |= 1 << (k & 7);
            }
        }
        k += 1;
    }
    Align64(t)
};

/// Exact `U+3000..=U+30FF` (`E3 80..83`) algebraic voiced Kana decomposition masks:
/// - `bytes[0..32]`: `1` iff `cp` is an algebraic dakuten or handakuten Kana (`KANA_VOICED_64`)
/// - `bytes[32..64]`: `1` iff `cp` is an algebraic handakuten Kana (`KANA_HANDAKUTEN_64`)
pub(crate) static E3_KANA_ALG_VOICED_ZMM: Align64 = {
    let mut t = [0u8; 64];
    let mut h = 0usize;
    while h < 64 {
        let hi_k = 0x40 + h;
        let ka_k = 0xA0 + h;
        if ((KANA_VOICED_64 >> h) & 1) != 0 {
            t[hi_k >> 3] |= 1 << (hi_k & 7);
            t[ka_k >> 3] |= 1 << (ka_k & 7);
        }
        if ((KANA_HANDAKUTEN_64 >> h) & 1) != 0 {
            t[32 + (hi_k >> 3)] |= 1 << (hi_k & 7);
            t[32 + (ka_k >> 3)] |= 1 << (ka_k & 7);
        }
        h += 1;
    }
    Align64(t)
};

/// Full Latin-1 + Latin Extended-A (`C3`, `C4`, `C5` = `U+00C0..=U+017F`, 192 code points) NFD
/// tables built at compile time from `DATA.0`:
/// - `LATIN_NFD_MARK[row].0[col]`:
///   - `0x80..=0xBF`: decomposes in both NFD & NFKD to `[LATIN_NFD_BASE[row].0[col], 0xCC, mark]`
///   - `0x00`: NFD-calm AND NFKD-calm
///   - `0x01`: NFD-calm only (has compatibility decomposition in NFKD: `Ĳ/ĳ/Ŀ/ŀ/ŉ/ſ`)
/// - `LATIN_NFD_UTF8[(row << 6) | col]`: pre-packed LE `u32` (`base | 0xCC00 | (mark << 16)`),
///   `0` for NFD+NFKD calm, `1` for NFKD-only compat.
const fn prop_id_const_alg(c: u32) -> u8 {
    let block = (c >> 6) as usize;
    if block >= PROP_BLOCKS {
        return 0;
    }
    let off = OFF_BLOCK_IDX + block * 2;
    let row = read_u16_const(off) as usize;
    DATA.0[OFF_ROWS + (row << 6) + (c & 63) as usize]
}

const fn flags_const_alg(c: u32) -> u8 {
    DATA.0[OFF_META + (prop_id_const_alg(c) as usize) * 2 + 1]
}

const fn decomp_mph_const(cp: u32) -> u64 {
    let h1 = (cp.wrapping_mul(MPH_A1) >> (32 - DECOMP_MPH_LOG_B)) as usize;
    let h2 = (((cp.wrapping_mul(DECOMP_MPH_A2) as u64) * (DECOMP_MPH_LEN as u64)) >> 32) as usize;
    let s = h2 + read_u16_const(OFF_DECOMP_MPH_G + h1 * 2) as usize;
    let slot = if s >= DECOMP_MPH_LEN { s - DECOMP_MPH_LEN } else { s };
    read_u64_const(OFF_DECOMP_MPH_VALS + slot * 8)
}

const fn compat_mph_const(cp: u32) -> u64 {
    let h1 = (cp.wrapping_mul(MPH_A1) >> (32 - COMPAT_MPH_LOG_B)) as usize;
    let h2 = (((cp.wrapping_mul(COMPAT_MPH_A2) as u64) * (COMPAT_MPH_LEN as u64)) >> 32) as usize;
    let s = h2 + read_u16_const(OFF_COMPAT_MPH_G + h1 * 2) as usize;
    let slot = if s >= COMPAT_MPH_LEN { s - COMPAT_MPH_LEN } else { s };
    read_u64_const(OFF_COMPAT_MPH_VALS + slot * 8)
}

const fn decode_utf8_at_const(buf: &[u8], i: usize) -> (u32, usize) {
    let b0 = buf[i];
    if b0 < 0x80 {
        (b0 as u32, i + 1)
    } else if b0 < 0xE0 {
        ((((b0 & 0x1F) as u32) << 6) | ((buf[i + 1] & 0x3F) as u32), i + 2)
    } else if b0 < 0xF0 {
        (
            (((b0 & 0x0F) as u32) << 12) | (((buf[i + 1] & 0x3F) as u32) << 6) | ((buf[i + 2] & 0x3F) as u32),
            i + 3,
        )
    } else {
        (
            (((b0 & 0x07) as u32) << 18)
                | (((buf[i + 1] & 0x3F) as u32) << 12)
                | (((buf[i + 2] & 0x3F) as u32) << 6)
                | ((buf[i + 3] & 0x3F) as u32),
            i + 4,
        )
    }
}

const fn build_latin_nfd_tables() -> ([Align64; 3], [Align64; 3], [u32; 192]) {
    let mut bases = [[0u8; 64]; 3];
    let mut marks = [[0u8; 64]; 3];
    let mut packed = [0u32; 192];
    let mut row = 0usize;
    while row < 3 {
        let mut col = 0usize;
        while col < 64 {
            let cp = 0xC0u32 + ((row as u32) << 6) + col as u32;
            let fl = flags_const_alg(cp);
            if (fl & FLAG_DECOMP) != 0 {
                assert!((fl & FLAG_COMPAT_DECOMP) == 0);
                let w = decomp_mph_const(cp);
                assert!(((w >> 48) & 7) == 3);
                let b0 = (w & 0xFF) as u8;
                let b1 = ((w >> 8) & 0xFF) as u8;
                let b2 = ((w >> 16) & 0xFF) as u8;
                assert!(b0 < 0x80 && b1 == 0xCC && b2 >= 0x80 && b2 <= 0xBF);
                bases[row][col] = b0;
                marks[row][col] = b2;
                packed[(row << 6) | col] = (b0 as u32) | 0xCC00 | ((b2 as u32) << 16);
            } else if (fl & FLAG_COMPAT_DECOMP) != 0 {
                marks[row][col] = 1;
                packed[(row << 6) | col] = 1;
            }
            col += 1;
        }
        row += 1;
    }
    (
        [Align64(bases[0]), Align64(bases[1]), Align64(bases[2])],
        [Align64(marks[0]), Align64(marks[1]), Align64(marks[2])],
        packed,
    )
}

const LATIN_NFD_BUILT: ([Align64; 3], [Align64; 3], [u32; 192]) = build_latin_nfd_tables();
pub(crate) static LATIN_NFD_BASE: [Align64; 3] = LATIN_NFD_BUILT.0;
pub(crate) static LATIN_NFD_MARK: [Align64; 3] = LATIN_NFD_BUILT.1;
pub(crate) static LATIN_NFD_UTF8: [u32; 192] = LATIN_NFD_BUILT.2;

/// 128-slot displacement perfect hash for ALL primary compositions `ASCII letter + CC 80..BF -> C3..C5`
/// (`U+00C0..=U+017F`, 82 case-folded pairs):
/// - `slot = (g[mark & 63].wrapping_add(ascii & 31)) & 127`
/// - `ver[slot]` stores `(mark & 63) | flags`, where `0x80` = lowercase-only (`y+0308 -> ÿ`),
///   `0x40` = uppercase-only (`I+0307 -> İ`), `0xFF` = empty slot.
///   Because `slot` and `mark` uniquely determine `ascii & 31`, checking `ver[slot]` alone
///   verifies both `ascii` and `mark` with zero false positives!
/// - `o0[slot]` is `0xC3`/`0xC4`/`0xC5`; `o1[slot]` is the uppercase 2nd byte (for lowercase,
///   add `0x20` when `o0 == 0xC3`, or `0x01` when `o0 != 0xC3`; for lowercase-only `ÿ`, `o1` is `0x9F`
///   so adding `0x20` gives `0xBF`).
#[repr(C, align(64))]
pub(crate) struct Align128(pub(crate) [u8; 128]);

const fn build_latin_nfc_hash() -> (Align64, Align128, Align128, Align128) {
    const fn compose_c(a: u32, b: u32) -> u32 {
        let key = ((a as u64) << 21) | (b as u64);
        let mut h = ((a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77)) >> 21) as usize & (COMP_HT_LEN - 1);
        loop {
            let off = OFF_COMP_HT + h * 8;
            let entry = (read_u32_const(off) as u64) | ((read_u32_const(off + 4) as u64) << 32);
            if entry == 0 {
                return 0;
            }
            if (entry >> 21) == key {
                return (entry & 0x1F_FFFF) as u32;
            }
            h = (h + 1) & (COMP_HT_LEN - 1);
        }
    }
    const fn in_latin_viet_1m(cp: u32) -> bool {
        (cp >= 0xC0 && cp <= 0x17F)
            || cp == 0x1A0
            || cp == 0x1A1
            || cp == 0x1AF
            || cp == 0x1B0
            || (cp >= 0x1EA0 && cp <= 0x1EF9)
    }
    // Collect per-mark masks of letters `a in 1..=26` that compose into `C3..C6` or 1-mark `E1 BA/BB`.
    let mut mark_masks = [0u32; 64];
    let mut mark_cnt = [0u8; 64];
    let mut m = 0usize;
    while m < 64 {
        let mut a = 1u32;
        while a <= 26 {
            let cu = compose_c(0x40 + a, 0x300 + m as u32);
            let cl = compose_c(0x60 + a, 0x300 + m as u32);
            let ok_u = in_latin_viet_1m(cu);
            let ok_l = in_latin_viet_1m(cl);
            if ok_u || ok_l {
                mark_masks[m] |= 1u32 << a;
                mark_cnt[m] += 1;
            }
            a += 1;
        }
        m += 1;
    }
    // Sort marks by descending bucket size for greedy first-fit into 128 slots.
    let mut order = [0usize; 64];
    let mut i = 0usize;
    while i < 64 {
        order[i] = i;
        i += 1;
    }
    let mut i = 0usize;
    while i < 64 {
        let mut best = i;
        let mut j = i + 1;
        while j < 64 {
            if mark_cnt[order[j]] > mark_cnt[order[best]] {
                best = j;
            }
            j += 1;
        }
        order.swap(i, best);
        i += 1;
    }

    let mut g = [0u8; 64];
    let mut ver = [0xFFu8; 128];
    let mut o0 = [0u8; 128];
    let mut o1 = [0u8; 128];
    let mut used = [false; 128];

    let mut oi = 0usize;
    while oi < 64 {
        let m = order[oi];
        if mark_cnt[m] == 0 {
            oi += 1;
            continue;
        }
        let mut found = false;
        let mut shift = 0usize;
        while shift < 128 {
            let mut clash = false;
            let mut a = 1usize;
            while a <= 26 {
                if ((mark_masks[m] >> a) & 1) != 0 && used[(shift + a) & 127] {
                    clash = true;
                    break;
                }
                a += 1;
            }
            if !clash {
                g[m] = shift as u8;
                let mut a = 1usize;
                while a <= 26 {
                    if ((mark_masks[m] >> a) & 1) != 0 {
                        let s = (shift + a) & 127;
                        used[s] = true;
                        let cu = compose_c(0x40 + a as u32, 0x300 + m as u32);
                        let cl = compose_c(0x60 + a as u32, 0x300 + m as u32);
                        let ok_u = in_latin_viet_1m(cu);
                        let ok_l = in_latin_viet_1m(cl);
                        const fn enc_o0_o1(cp: u32) -> (u8, u8) {
                            if cp < 0x800 {
                                ((0xC0 | (cp >> 6)) as u8, (0x80 | (cp & 63)) as u8)
                            } else {
                                // `U+1EA0..=U+1EF9` -> `[0xE1, b1, b2]` where `b1 in {0xBA, 0xBB}`.
                                assert!(cp >= 0x1EA0 && cp <= 0x1EF9);
                                ((0x80 | ((cp >> 6) & 63)) as u8, (0x80 | (cp & 63)) as u8)
                            }
                        }
                        if ok_u && ok_l {
                            let (u0, u1) = enc_o0_o1(cu);
                            let (l0, l1) = enc_o0_o1(cl);
                            let delta = if u0 == 0xC3 { 0x20u8 } else { 1u8 };
                            if u0 == l0 && u1.wrapping_add(delta) == l1 {
                                ver[s] = m as u8;
                                o0[s] = u0;
                                o1[s] = u1;
                            } else {
                                // `Y+0308 -> Ÿ (C5 B8)` vs `y+0308 -> ÿ (C3 BF)`: keep lowercase `ÿ` in fast path.
                                assert!(l0 == 0xC3 && l1 >= 0xA0);
                                ver[s] = (m as u8) | 0x80;
                                o0[s] = l0;
                                o1[s] = l1 - 0x20;
                            }
                        } else if ok_u {
                            let (u0, u1) = enc_o0_o1(cu);
                            ver[s] = (m as u8) | 0x40;
                            o0[s] = u0;
                            o1[s] = u1;
                        } else {
                            let (l0, l1) = enc_o0_o1(cl);
                            let delta = if l0 == 0xC3 { 0x20u8 } else { 1u8 };
                            ver[s] = (m as u8) | 0x80;
                            o0[s] = l0;
                            o1[s] = l1 - delta;
                        }
                    }
                    a += 1;
                }
                found = true;
                break;
            }
            shift += 1;
        }
        assert!(found);
        oi += 1;
    }

    // Exhaustive compile-time verification over all 52 ASCII letters × 64 `CC` marks = 3,328 pairs!
    let mut m = 0usize;
    while m < 64 {
        let mut a = 1usize;
        while a <= 26 {
            let mut is_lower = 0usize;
            while is_lower < 2 {
                let ascii = (if is_lower != 0 { 0x60 } else { 0x40 }) + a;
                let s = ((g[m] as usize) + a) & 127;
                let vm = ver[s];
                let forbid = if is_lower != 0 { 0x40u8 } else { 0x80u8 };
                let hit = (vm & 0x3F) == (m as u8) && (vm & forbid) == 0;
                let expect = compose_c(ascii as u32, 0x300 + m as u32);
                if hit {
                    let b0 = o0[s];
                    let delta = if is_lower == 0 {
                        0u8
                    } else if b0 == 0xC3 {
                        0x20u8
                    } else {
                        1u8
                    };
                    let b1 = o1[s].wrapping_add(delta);
                    let got = if b0 >= 0xC0 {
                        (((b0 & 0x1F) as u32) << 6) | (b1 & 0x3F) as u32
                    } else {
                        assert!(b0 == 0xBA || b0 == 0xBB);
                        0x1000u32 | (((b0 & 0x3F) as u32) << 6) | (b1 & 0x3F) as u32
                    };
                    assert!(got == expect);
                } else {
                    // Only `Y+0308` (`Ÿ`) is excluded from `in_latin_viet_1m` (handled by scalar fallback).
                    assert!(!in_latin_viet_1m(expect) || (ascii == b'Y' as usize && m == 8));
                }
                is_lower += 1;
            }
            a += 1;
        }
        m += 1;
    }

    (Align64(g), Align128(ver), Align128(o0), Align128(o1))
}

const LATIN_NFC_HASH_BUILT: (Align64, Align128, Align128, Align128) = build_latin_nfc_hash();
pub(crate) static LATIN_NFC_G: Align64 = LATIN_NFC_HASH_BUILT.0;
pub(crate) static LATIN_NFC_VER: Align128 = LATIN_NFC_HASH_BUILT.1;
pub(crate) static LATIN_NFC_O0: Align128 = LATIN_NFC_HASH_BUILT.2;
pub(crate) static LATIN_NFC_O1: Align128 = LATIN_NFC_HASH_BUILT.3;

/// Case-folded Vietnamese `U+1EA0..=U+1EF9` (`E1 BA A0..E1 BB B9`, 90 chars = 45 pairs) NFD LUTs:
/// `pair_idx = (((b1 & 1) << 5) | ((b2 & 63) >> 1)).wrapping_sub(16)` in `0..45`.
/// - `VIET_NFD_BASE[pair_idx]`: uppercase ASCII base (`A/E/I/O/U/Y`; OR `(b2 & 1) << 5` for case).
/// - `VIET_NFD_M1[pair_idx]`: `0xCC` for 1-mark 3B (`[base, 0xCC, m2]`), else `m1` for 2-mark 5B.
/// - `VIET_NFD_M2[pair_idx]`: `m1` for 1-mark 3B, `m2` for 2-mark 5B (`[base, 0xCC, m1, 0xCC, m2]`).
const fn build_viet_nfd_tables() -> (Align64, Align64, Align64) {
    let mut base = [0u8; 64];
    let mut m1 = [0u8; 64];
    let mut m2 = [0u8; 64];
    let mut idx = 0usize;
    while idx < 45 {
        let cp_u = 0x1EA0u32 + (idx as u32) * 2;
        let cp_l = cp_u + 1;
        assert!((flags_const_alg(cp_u) & FLAG_DECOMP) != 0 && (flags_const_alg(cp_u) & FLAG_COMPAT_DECOMP) == 0);
        assert!((flags_const_alg(cp_l) & FLAG_DECOMP) != 0 && (flags_const_alg(cp_l) & FLAG_COMPAT_DECOMP) == 0);
        let wu = decomp_mph_const(cp_u);
        let wl = decomp_mph_const(cp_l);
        let lu = ((wu >> 48) & 7) as usize;
        let ll = ((wl >> 48) & 7) as usize;
        assert!(lu == ll && (lu == 3 || lu == 5));
        let bu = wu.to_le_bytes();
        let bl = wl.to_le_bytes();
        assert!(bu[0] >= b'A' && bu[0] <= b'Z' && bl[0] == (bu[0] | 0x20));
        assert!(bu[1] == 0xCC && bl[1] == 0xCC && bu[2] == bl[2]);
        base[idx] = bu[0];
        if lu == 3 {
            m1[idx] = 0xCC;
            m2[idx] = bu[2];
        } else {
            assert!(bu[3] == 0xCC && bl[3] == 0xCC && bu[4] == bl[4]);
            m1[idx] = bu[2];
            m2[idx] = bu[4];
        }
        idx += 1;
    }
    (Align64(base), Align64(m1), Align64(m2))
}

const VIET_NFD_BUILT: (Align64, Align64, Align64) = build_viet_nfd_tables();
pub(crate) static VIET_NFD_BASE: Align64 = VIET_NFD_BUILT.0;
pub(crate) static VIET_NFD_M1: Align64 = VIET_NFD_BUILT.1;
pub(crate) static VIET_NFD_M2: Align64 = VIET_NFD_BUILT.2;

/// Algebraic 2-mark Vietnamese `NFD -> NFC` tables (`[ascii, CC, m1, CC, m2] -> [E1, BA/BB, b2]`):
/// covers all 60 two-mark syllables in `U+1EA4..=U+1EF1` via `off = base_off + tone_off + is_lower`.
pub(crate) static VIET_VOWEL_ID: Align64 = {
    let mut a = [0x80u8; 64];
    a[(b'A' & 31) as usize] = 0;
    a[(b'E' & 31) as usize] = 1;
    a[(b'O' & 31) as usize] = 2;
    a[(b'U' & 31) as usize] = 3;
    Align64(a)
};

pub(crate) static VIET_SHAPE_ID: Align64 = {
    let mut a = [0x80u8; 64];
    a[(0x82 & 63) as usize] = 0; // U+0302 circumflex
    a[(0x86 & 63) as usize] = 1; // U+0306 breve
    a[(0x9B & 63) as usize] = 2; // U+031B horn
    Align64(a)
};

pub(crate) static VIET_TONE_OFF: Align64 = {
    let mut a = [0x80u8; 64];
    a[(0x81 & 63) as usize] = 0; // U+0301 acute
    a[(0x80 & 63) as usize] = 2; // U+0300 grave
    a[(0x89 & 63) as usize] = 4; // U+0309 hook above
    a[(0x83 & 63) as usize] = 6; // U+0303 tilde
    a[(0xA3 & 63) as usize] = 8; // U+0323 dot below
    Align64(a)
};

/// Indexed by `(shape_id << 2) | vowel_id` (`0..12`), yielding `cp_base - 0x1E80` (so `b1 = 0xBA + (u >= 64)`,
/// `b2 = 0x80 | (u & 63)`), or `0x80` if invalid.
pub(crate) static VIET_2M_BASE_U: Align64 = {
    let mut a = [0x80u8; 64];
    a[0] = (0x1EA4 - 0x1E80) as u8; // A + ^
    a[1] = (0x1EBE - 0x1E80) as u8; // E + ^
    a[2] = (0x1ED0 - 0x1E80) as u8; // O + ^
    a[4] = (0x1EAE - 0x1E80) as u8; // A + breve
    a[10] = (0x1EDA - 0x1E80) as u8; // O + horn
    a[11] = (0x1EE8 - 0x1E80) as u8; // U + horn
    Align64(a)
};

/// Fast algebraic composition of 2-mark Vietnamese `[ascii, 0xCC, m1, 0xCC, m2] -> (b1, b2)`
/// for `[0xE1, b1, b2]`, returning `Some((b1, b2))` iff it is one of the 60 canonical 2-mark
/// Vietnamese syllables in `U+1EA4..=U+1EF1` (in canonical NFD mark order).
#[inline(always)]
pub(crate) const fn compose_viet_2m(ascii: u8, m1: u8, m2: u8) -> Option<(u8, u8)> {
    let upper = ascii & !0x20;
    if upper < b'A' || upper > b'Z' {
        return None;
    }
    let vid = VIET_VOWEL_ID.0[(ascii & 31) as usize];
    if vid >= 4 {
        return None;
    }
    let (shape, tone) = if m1 == 0xA3 {
        // Dot-below (`ccc=220`) precedes `^`/`˘` (`ccc=230`), never horn (`ccc=216`).
        if m2 == 0x9B {
            return None;
        }
        (m2, m1)
    } else {
        // Horn (`ccc=216`) precedes all 5 tones; `^`/`˘` (`ccc=230`) precedes only `ccc=230` tones (`!= 0xA3`).
        if m1 != 0x9B && m2 == 0xA3 {
            return None;
        }
        (m1, m2)
    };
    let sid = VIET_SHAPE_ID.0[(shape & 63) as usize];
    let toff = VIET_TONE_OFF.0[(tone & 63) as usize];
    if (sid | toff) >= 0x80 {
        return None;
    }
    let bu = VIET_2M_BASE_U.0[((sid << 2) | vid) as usize];
    if bu >= 0x80 {
        return None;
    }
    let is_lower = (ascii >> 5) & 1;
    let u = bu + toff + is_lower;
    let b1 = 0xBA + (u >> 6);
    let b2 = 0x80 | (u & 63);
    Some((b1, b2))
}

/// Greek `CE 80..BF` / `CF 80..BF` (`U+0380..=U+03FF`) SIMD streaming LUTs (128 slots via `vpermt2b`,
/// indexed by `((b0 & 1) << 6) | (b1 & 63)`):
/// - `GREEK_NFD_META`: `0x00` = calm, `0x01` = NFKD-only compat, `0x02` = complex NFD (bail),
///   `0x81`/`0xC1`/`0x88`/`0xC8` = simple 2B -> 4B (`bit 7` = dec, `bit 6` = out_b0 is `0xCF`,
///   `meta & 0xBF` = mark byte `0x81` or `0x88`).
/// - `GREEK_NFD_B1`: base second byte (`0x80..=0xBF`) for simple 2B -> 4B entries.
/// - `GREEK_NFC_81` / `GREEK_NFC_88`: `0x00` = no composition, else `out_b1 | (is_cf << 6)`.
const fn build_greek_tables() -> (Align128, Align128, Align128, Align128) {
    const fn compose_c(a: u32, b: u32) -> u32 {
        let key = ((a as u64) << 21) | (b as u64);
        let mut h = ((a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77)) >> 21) as usize & (COMP_HT_LEN - 1);
        loop {
            let entry = read_u64_const(OFF_COMP_HT + h * 8);
            if entry == 0 {
                return 0;
            }
            if (entry >> 21) == key {
                return (entry & 0x1F_FFFF) as u32;
            }
            h = (h + 1) & (COMP_HT_LEN - 1);
        }
    }
    let mut nfd_meta = [0u8; 128];
    let mut nfd_b1 = [0u8; 128];
    let mut nfc_81 = [0u8; 128];
    let mut nfc_88 = [0u8; 128];
    let mut idx = 0usize;
    while idx < 128 {
        let cp = 0x0380u32 + idx as u32;
        let fl = flags_const_alg(cp);
        if (fl & FLAG_DECOMP) != 0 {
            if (fl & FLAG_COMPAT_DECOMP) != 0 {
                // `U+0385` (`΅`), `U+03D3` (`ϓ`), `U+03D4` (`ϔ`): bail in NFKD, only `ϓ`/`ϔ` are 4B in NFD.
                nfd_meta[idx] = 2;
            } else {
                let w = decomp_mph_const(cp);
                let len = ((w >> 48) & 7) as usize;
                let b = w.to_le_bytes();
                if len == 4 && (b[0] == 0xCE || b[0] == 0xCF) && b[2] == 0xCC && (b[3] == 0x81 || b[3] == 0x88) {
                    nfd_meta[idx] = b[3] | if b[0] == 0xCF { 0x40 } else { 0 };
                    nfd_b1[idx] = b[1];
                } else {
                    nfd_meta[idx] = 2;
                }
            }
        } else if (fl & FLAG_COMPAT_DECOMP) != 0 {
            nfd_meta[idx] = 1;
        }

        let c81 = compose_c(cp, 0x0301);
        if c81 >= 0x0380 && c81 <= 0x03FF && (flags_const_alg(c81) & FLAG_COMPAT_DECOMP) == 0 {
            let b0 = (0xC0 | (c81 >> 6)) as u8;
            let b1 = (0x80 | (c81 & 63)) as u8;
            assert!(b0 == 0xCE || b0 == 0xCF);
            nfc_81[idx] = b1 | if b0 == 0xCF { 0x40 } else { 0 };
        }
        let c88 = compose_c(cp, 0x0308);
        if c88 >= 0x0380 && c88 <= 0x03FF && (flags_const_alg(c88) & FLAG_COMPAT_DECOMP) == 0 {
            let b0 = (0xC0 | (c88 >> 6)) as u8;
            let b1 = (0x80 | (c88 & 63)) as u8;
            assert!(b0 == 0xCE || b0 == 0xCF);
            nfc_88[idx] = b1 | if b0 == 0xCF { 0x40 } else { 0 };
        }
        if nfd_meta[idx] != 2 {
            assert!(prop_id_const_alg(cp) <= MAX_NFC_CALM_ID);
            if nfd_meta[idx] != 1 {
                assert!(prop_id_const_alg(cp) <= MAX_NFKC_CALM_ID);
            }
        }
        idx += 1;
    }
    (Align128(nfd_meta), Align128(nfd_b1), Align128(nfc_81), Align128(nfc_88))
}

const GREEK_TABLES_BUILT: (Align128, Align128, Align128, Align128) = build_greek_tables();
pub(crate) static GREEK_NFD_META: Align128 = GREEK_TABLES_BUILT.0;
pub(crate) static GREEK_NFD_B1: Align128 = GREEK_TABLES_BUILT.1;
pub(crate) static GREEK_NFC_81: Align128 = GREEK_TABLES_BUILT.2;
pub(crate) static GREEK_NFC_88: Align128 = GREEK_TABLES_BUILT.3;

/// Primary composite of `a + b` from the composition hash table, or `0` when there is none.
pub(crate) const fn compose_const(a: u32, b: u32) -> u32 {
    let key = ((a as u64) << 21) | (b as u64);
    let mut h = ((a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77)) >> 21) as usize & (COMP_HT_LEN - 1);
    loop {
        let off = OFF_COMP_HT + h * 8;
        let entry = (read_u32_const(off) as u64) | ((read_u32_const(off + 4) as u64) << 32);
        if entry == 0 {
            return 0;
        }
        if (entry >> 21) == key {
            return (entry & 0x1F_FFFF) as u32;
        }
        h = (h + 1) & (COMP_HT_LEN - 1);
    }
}

/// `ASCII 40..7F + U+0300..033F` primary composites as a dense `[mark][ascii & 63]` LE UTF-8 table:
/// - `0x0000`: no primary composite
/// - `o0 | (o1 << 8)`: 2-byte UTF-8 primary composite (`U+00C0..=U+07FF`)
/// - `0xFFFF`: 3-byte UTF-8 primary composite (`U+0800..=U+FFFF`, handled by scalar fallback)
///
/// Padded by 1 trailing `u16` so 32-bit AVX-512 `scale = 2` gathers at index `4095` stay in bounds.
pub(crate) static ASCII_MARK_UTF8: [u16; 64 * 64 + 1] = {
    let mut t = [0u16; 64 * 64 + 1];
    let mut m = 0;
    while m < 64 {
        let mut a = 0;
        while a < 64 {
            let c = compose_const(0x40 + a as u32, 0x300 + m as u32);
            t[(m << 6) | a] = if c == 0 {
                0
            } else if c < 0x800 {
                assert!(c >= 0x80);
                let o0 = (0xC0 | (c >> 6)) as u16;
                let o1 = (0x80 | (c & 63)) as u16;
                o0 | (o1 << 8)
            } else {
                assert!(c < 0x1_0000);
                0xFFFF
            };
            a += 1;
        }
        m += 1;
    }
    t
};

// Compile-time proofs for dirty-path algebraic identities (Hangul, Kana, NFD boundaries):
const _: () = {
    const fn read_u64_const(off: usize) -> u64 {
        u64::from_le_bytes([
            DATA.0[off],
            DATA.0[off + 1],
            DATA.0[off + 2],
            DATA.0[off + 3],
            DATA.0[off + 4],
            DATA.0[off + 5],
            DATA.0[off + 6],
            DATA.0[off + 7],
        ])
    }
    const fn prop_id_c(c: u32) -> u8 {
        let block = (c >> 6) as usize;
        if block >= PROP_BLOCKS {
            return 0;
        }
        let off = OFF_BLOCK_IDX + block * 2;
        let row = u16::from_le_bytes([DATA.0[off], DATA.0[off + 1]]) as usize;
        DATA.0[OFF_ROWS + (row << 6) + (c & 63) as usize]
    }
    const fn ccc_c(c: u32) -> u8 {
        DATA.0[OFF_META + (prop_id_c(c) as usize) * 2]
    }
    const fn flags_c(c: u32) -> u8 {
        DATA.0[OFF_META + (prop_id_c(c) as usize) * 2 + 1]
    }
    const fn compose_c(a: u32, b: u32) -> u32 {
        let key = ((a as u64) << 21) | (b as u64);
        let mut h = ((a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77)) >> 21) as usize & (COMP_HT_LEN - 1);
        loop {
            let entry = read_u64_const(OFF_COMP_HT + h * 8);
            if entry == 0 {
                return 0;
            }
            if (entry >> 21) == key {
                return (entry & 0x1F_FFFF) as u32;
            }
            h = (h + 1) & (COMP_HT_LEN - 1);
        }
    }

    // A. Hangul fixed-point bijection proof for all 11,172 syllables (`0..S_COUNT`):
    //    parallel `u64` fractional extraction (`push_hangul_nfd`) AND `u16` SIMD `vpmulhuw` formulas!
    let mut s = 0u32;
    while s < S_COUNT {
        let f = (s as u64) * 7_304_367;
        let p = (s as u64) * 153_391_690;
        let l = (f >> 32) as u32;
        let v = (((f as u32 as u64) * 21) >> 32) as u32;
        let t = (((p as u32 as u64) * 7) >> 30) as u32;
        assert!(l == s / N_COUNT && v == (s % N_COUNT) / T_COUNT && t == s % T_COUNT);
        if t != 0 {
            let u = t + 0x27;
            let cp = T_BASE + t;
            assert!(0x86 + (u >> 6) == (0x80 | ((cp >> 6) & 0x3F)));
            assert!((0x80 | (u & 0x3F)) == (0x80 | (cp & 0x3F)));
        }
        // `u16` SIMD `vpmulhuw`: `l = ((s * 57_066) >> 16) >> 9`, `v = ((rem * 37_450) >> 16) >> 4`.
        let l16 = ((s * 57_066) >> 16) >> 9;
        let rem16 = s - l16 * N_COUNT;
        let v16 = ((rem16 * 37_450) >> 16) >> 4;
        let t16 = rem16 - v16 * T_COUNT;
        assert!(l16 == l && v16 == v && t16 == t);
        s += 1;
    }

    // B. Kana `±1` / `±2` algebra across all 128 Hiragana (`3040..307F`) & Katakana (`30A0..30DF`):
    let mut pass = 0u32;
    while pass < 2 {
        let base = if pass == 0 { 0x3040u32 } else { 0x30A0u32 };
        let mut h = 0u32;
        while h < 64 {
            let cp = base + h;
            let has_d = (flags_c(cp) & FLAG_DECOMP) != 0;
            let is_dak = ((KANA_DAKUTEN_64 >> h) & 1) != 0;
            let is_han = ((KANA_HANDAKUTEN_64 >> h) & 1) != 0;
            if is_dak {
                assert!(has_d);
                let w = decomp_mph_const(cp);
                assert!(((w >> 48) & 7) == 6);
                let b = w.to_le_bytes();
                let (d0, n0) = decode_utf8_at_const(&b, 0);
                let (d1, n1) = decode_utf8_at_const(&b, n0);
                assert!(n1 == 6 && d0 == cp - 1 && d1 == 0x3099);
                assert!(compose_c(cp - 1, 0x3099) == cp);
            } else if is_han {
                assert!(has_d);
                let w = decomp_mph_const(cp);
                assert!(((w >> 48) & 7) == 6);
                let b = w.to_le_bytes();
                let (d0, n0) = decode_utf8_at_const(&b, 0);
                let (d1, n1) = decode_utf8_at_const(&b, n0);
                assert!(n1 == 6 && d0 == cp - 2 && d1 == 0x309A);
                assert!(compose_c(cp - 2, 0x309A) == cp);
            } else {
                assert!(!has_d);
            }
            // Inverse check: `cp + 3099` / `cp + 309A` matches shifted bitmasks!
            let c_dak = compose_c(cp, 0x3099);
            let expect_dak = ((KANA_DAKUTEN_64 >> 1) >> h) & 1 != 0;
            if expect_dak {
                assert!(c_dak == cp + 1);
            } else if cp != 0x3046 && cp != 0x30A6 {
                assert!(c_dak == 0);
            }
            let c_han = compose_c(cp, 0x309A);
            let expect_han = ((KANA_HANDAKUTEN_64 >> 2) >> h) & 1 != 0;
            if expect_han {
                assert!(c_han == cp + 2);
            } else {
                assert!(c_han == 0);
            }
            h += 1;
        }
        pass += 1;
    }
    // Verify `U+3099`/`U+309A` are `ccc == 8`, non-decomposing, and the ONLY `ccc != 0` in `3040..30FF`,
    // and prove the AVX2/SWAR calm-tail formulas for `E3 82 80..98 != 94` and `E3 83 A0..BD`.
    let mut cp = 0x3040u32;
    while cp <= 0x30FF {
        let id = prop_id_c(cp);
        let ccc = DATA.0[OFF_META + (id as usize) * 2];
        let flags = DATA.0[OFF_META + (id as usize) * 2 + 1];
        if cp == 0x3099 || cp == 0x309A {
            assert!(ccc == 8 && (flags & (FLAG_DECOMP | FLAG_COMPAT_DECOMP)) == 0);
        } else {
            assert!(ccc == 0);
        }
        let nfkd_calm = ccc == 0 && (flags & (FLAG_DECOMP | FLAG_COMPAT_DECOMP)) == 0;
        if cp >= 0x3080 && cp <= 0x3098 && cp != 0x3094 {
            assert!(nfkd_calm);
        }
        if cp >= 0x30E0 && cp <= 0x30FD && cp != 0x30F4 && !(cp >= 0x30F7 && cp <= 0x30FA) {
            assert!(nfkd_calm);
        }
        cp += 1;
    }
    // Verify `EF B9..BF` (`U+FE40..=U+FFFF`) is 100% NFC-calm and NFD-calm (`ccc == 0, !has_decomp, NFC_QC == Yes`).
    let mut fe = 0xFE40u32;
    while fe <= 0xFFFF {
        let id = prop_id_c(fe);
        let ccc = DATA.0[OFF_META + (id as usize) * 2];
        let flags = DATA.0[OFF_META + (id as usize) * 2 + 1];
        assert!(ccc == 0 && (flags & (3 | FLAG_DECOMP)) == 0);
        fe += 1;
    }

    // C. NFD/NFKD Starter-Boundary Proofs for `HARD_NFD_LEAD_MASK` (all 33 lead bytes), `E1 B8..BF`
    //    (Vietnamese + Greek Ext), `E1 82..83` (Georgian), and `E3` (outside combining marks):
    //    every code point in these ranges has `ccc == 0`, and its canonical/compat decomposition (if any)
    //    starts with `ccc == 0`, so it is ALWAYS a hard left boundary for NFD & NFKD even if it decomposes!
    const fn assert_hard_nfd_boundary_range(lo: u32, hi: u32) {
        let max_cp = ((PROP_BLOCKS as u32) << 6) - 1;
        let end = if hi > max_cp { max_cp } else { hi };
        let mut c = lo;
        while c <= end {
            if c < 0xD800 || c > 0xDFFF {
                assert!(ccc_c(c) == 0);
                let fl = flags_c(c);
                if (fl & FLAG_DECOMP) != 0 && c.wrapping_sub(S_BASE) >= S_COUNT {
                    assert!((decomp_mph_const(c) & MPH_FIRST_CCC_NZ) == 0);
                }
                if (fl & FLAG_COMPAT_DECOMP) != 0 {
                    assert!((compat_mph_const(c) & MPH_FIRST_CCC_NZ) == 0);
                }
            }
            c += 1;
        }
    }
    let mut lb = 0xC2u32;
    while lb <= 0xF4 {
        if ((HARD_NFD_LEAD_MASK >> (lb & 63)) & 1) != 0 {
            let (lo, hi) = if lb < 0xE0 {
                let lo = (lb & 0x1F) << 6;
                (lo, lo + 63)
            } else if lb < 0xF0 {
                let lo = (lb & 0x0F) << 12;
                (lo, lo + 4095)
            } else {
                let lo = (lb & 0x07) << 18;
                let hi = lo + 262_143;
                (lo, if hi > 0x10_FFFF { 0x10_FFFF } else { hi })
            };
            let lo = if lo < 0x80 { 0x80 } else { lo };
            assert_hard_nfd_boundary_range(lo, hi);
        }
        lb += 1;
    }
    assert_hard_nfd_boundary_range(0x10A0, 0x10FF); // Georgian `E1 82..83`
    assert_hard_nfd_boundary_range(0x1E00, 0x1FFF); // Vietnamese + Greek Ext `E1 B8..BF`
    assert_hard_nfd_boundary_range(0x3000, 0x3029); // `E3 80 80..A9`
    assert_hard_nfd_boundary_range(0x3030, 0x3098); // `E3 80 B0..E3 82 98`
    assert_hard_nfd_boundary_range(0x309B, 0x30FF); // `E3 82 9B..E3 83 BF`
    // Verify `3040..307F` & `30A0..30DF` have zero compatibility decompositions (`FLAG_COMPAT_DECOMP == 0`),
    // so unvoiced Hiragana/Katakana in those two 64-entry rows are 100% calm in both NFD & NFKD!
    let mut k_chk = 0u32;
    while k_chk < 64 {
        assert!((flags_c(0x3040 + k_chk) & FLAG_COMPAT_DECOMP) == 0);
        assert!((flags_c(0x30A0 + k_chk) & FLAG_COMPAT_DECOMP) == 0);
        k_chk += 1;
    }
    // Cyrillic `й/Й/ё/Ё` exact decompositions & compositions, plus `D0..D1` NFKC-calmness:
    assert!(compose_c(0x0438, 0x0306) == 0x0439 && compose_c(0x0418, 0x0306) == 0x0419);
    assert!(compose_c(0x0435, 0x0308) == 0x0451 && compose_c(0x0415, 0x0308) == 0x0401);
    let mut cyr = 0x0400u32;
    while cyr <= 0x047F {
        assert!(prop_id_c(cyr) <= MAX_NFKC_CALM_ID);
        cyr += 1;
    }

    // D. Exhaustive Monoid Proofs over `OFF_COMPAT_MPH_VALS` (all 3,917 entries) and `OFF_COMP_HT`:
    //    - Every compat MPH sequence is flattened, has no `QC_NO`, and is canonically ordered.
    //    - `MPH_LEFT_RESET` holds iff `ccc(d_0) == 0 && NFC_QC(d_0) == Yes`.
    //    - `MPH_ALREADY_NFC` holds iff UAX #15 D117 canonical composition performs zero compositions.
    //    - `MPH_FIRST_CCC_NZ`, `MPH_ANY_CCC_NZ`, and `last_ccc` match the UTF-8 sequence exactly.
    //    - No primary composite in `OFF_COMP_HT` has `FLAG_COMPAT_DECOMP`.
    const fn compose_pair_c(a: u32, b: u32) -> u32 {
        let l_idx = a.wrapping_sub(L_BASE);
        if l_idx < L_COUNT {
            let v_idx = b.wrapping_sub(V_BASE);
            if v_idx < V_COUNT {
                return S_BASE + (l_idx * V_COUNT + v_idx) * T_COUNT;
            }
        }
        let s_idx = a.wrapping_sub(S_BASE);
        if s_idx < S_COUNT && s_idx.is_multiple_of(T_COUNT) {
            let t_idx = b.wrapping_sub(T_BASE);
            if t_idx > 0 && t_idx < T_COUNT {
                return a + t_idx;
            }
        }
        compose_c(a, b)
    }
    let mut ci = 0usize;
    while ci < COMP_HT_LEN {
        let entry = read_u64_const(OFF_COMP_HT + ci * 8);
        if entry != 0 {
            let a = (entry >> 42) as u32;
            let b = ((entry >> 21) & 0x1F_FFFF) as u32;
            let composed = (entry & 0x1F_FFFF) as u32;
            let fa = flags_c(a);
            let fb = flags_c(b);
            let fc = flags_c(composed);
            if ((fa | fb) & FLAG_COMPAT_DECOMP) == 0 {
                assert!((fc & FLAG_COMPAT_DECOMP) == 0);
            }
        }
        ci += 1;
    }
    let mut ki = 0usize;
    while ki < COMPAT_MPH_LEN {
        let w = read_u64_const(OFF_COMPAT_MPH_VALS + ki * 8);
        let tag = ((w >> 48) & 7) as usize;
        let inline_bytes = w.to_le_bytes();
        let (start_off, blen, is_inline) = if tag < 7 {
            assert!(tag >= 1 && tag <= 6);
            (0usize, tag, true)
        } else {
            let off = (w & 0xFFFF) as usize;
            let rlen = ((w >> 16) & 0xFF) as usize;
            assert!(rlen >= 7 && off + rlen <= UTF8_OVERFLOW_LEN);
            (OFF_UTF8_OVERFLOW + off, rlen, false)
        };
        let mut p = 0usize;
        let mut prev_ccc = 0u8;
        let mut starter = u32::MAX;
        let mut last_ccc = 0u8;
        let mut final_ccc = 0u8;
        let mut any_ccc_nz = false;
        let mut expect_nfc = true;
        let mut is_first = true;
        while p < blen {
            let (ch, next_p) = if is_inline {
                decode_utf8_at_const(&inline_bytes, p)
            } else {
                let (c, np) = decode_utf8_at_const(&DATA.0, start_off + p);
                (c, np - start_off)
            };
            assert!(ch < (1 << 21));
            assert!(ch.wrapping_sub(S_BASE) >= S_COUNT);
            let id = prop_id_c(ch) as usize;
            let ch_ccc = DATA.0[OFF_META + id * 2];
            let ch_flags = DATA.0[OFF_META + id * 2 + 1];
            assert!((ch_flags & (FLAG_DECOMP | FLAG_COMPAT_DECOMP)) == 0);
            assert!((ch_flags & 3) != QC_NO);
            if is_first {
                let expect_left = ch_ccc == 0 && (ch_flags & 3) == 0;
                assert!(((w & MPH_LEFT_RESET) != 0) == expect_left);
                assert!(((w & MPH_FIRST_CCC_NZ) != 0) == (ch_ccc != 0));
                if expect_left {
                    assert!(ch.wrapping_sub(V_BASE) >= V_COUNT);
                    assert!(ch <= T_BASE || ch >= T_BASE + T_COUNT);
                }
                is_first = false;
            }
            if ch_ccc != 0 {
                any_ccc_nz = true;
                assert!(prev_ccc <= ch_ccc);
            }
            prev_ccc = ch_ccc;
            final_ccc = ch_ccc;
            if starter != u32::MAX {
                let unblocked = last_ccc == 0 || last_ccc < ch_ccc;
                if unblocked && compose_pair_c(starter, ch) != 0 {
                    expect_nfc = false;
                }
            }
            if ch_ccc == 0 {
                starter = ch;
                last_ccc = 0;
            } else {
                last_ccc = ch_ccc;
            }
            p = next_p;
        }
        assert!(p == blen);
        assert!(((w & MPH_ANY_CCC_NZ) != 0) == any_ccc_nz);
        assert!((((w >> 52) & 0xFF) as u8) == final_ccc);
        assert!(((w & MPH_ALREADY_NFC) != 0) == expect_nfc);
        ki += 1;
    }

    // E. Exact 2-Byte Bit-Table Proofs (`U+0080..=U+07FF`, all 1,920 two-byte code points):
    //    Verifies 64-byte alignment and 0 false negatives / 0 false positives for the `vpermt2b`
    //    byte/bit addressing `((b0 & 31) << 3) | ((b1 & 0x38) >> 3)`, `1 << (b1 & 7)`.
    assert!(OFF_NFKC_2B_HOT_BITS.is_multiple_of(64));
    assert!(OFF_NFKD_2B_HOT_BITS.is_multiple_of(64));
    assert!(OFF_NFKD_2B_DECOMP_BITS.is_multiple_of(64));
    let mut z = 0usize;
    while z < 16 {
        assert!(DATA.0[OFF_NFKC_2B_HOT_BITS + z] == 0);
        assert!(DATA.0[OFF_NFKD_2B_HOT_BITS + z] == 0);
        assert!(DATA.0[OFF_NFKD_2B_DECOMP_BITS + z] == 0);
        z += 1;
    }
    let mut cp2 = 0x0080u32;
    while cp2 <= 0x07FF {
        let b0 = 0xC0u32 | (cp2 >> 6);
        let b1 = 0x80u32 | (cp2 & 0x3F);
        let byte_off = (((b0 & 31) << 3) | ((b1 & 0x38) >> 3)) as usize;
        let bit = 1u8 << (b1 & 7);
        let id = prop_id_c(cp2);
        let ccc = DATA.0[OFF_META + (id as usize) * 2];
        let flags = DATA.0[OFF_META + (id as usize) * 2 + 1];
        let kc_hot = id > MAX_NFKC_CALM_ID;
        let kd_decomp = (flags & (FLAG_DECOMP | FLAG_COMPAT_DECOMP)) != 0;
        let kd_hot = ccc != 0 || kd_decomp;
        assert!(((DATA.0[OFF_NFKC_2B_HOT_BITS + byte_off] & bit) != 0) == kc_hot);
        assert!(((DATA.0[OFF_NFKD_2B_HOT_BITS + byte_off] & bit) != 0) == kd_hot);
        assert!(((DATA.0[OFF_NFKD_2B_DECOMP_BITS + byte_off] & bit) != 0) == kd_decomp);
        cp2 += 1;
    }

    // F. Fullwidth ASCII (`U+FF01..=U+FF5E` -> `0x21..=0x7E`, `c |-> c - 0xFEE0`) & Ideographic
    //    Space (`U+3000` -> `0x20`) Affine Sub-Monoid Proof:
    //    Every code point in this 95-element set contracts 3B UTF-8 -> 1B ASCII with
    //    `MPH_LEFT_RESET | MPH_ALREADY_NFC` via `((b1 << 6) | (b2 & 0x3F)).wrapping_add(0x20)`.
    let w3000 = compat_mph_const(0x3000);
    assert!(((w3000 >> 48) & 7) == 1 && (w3000 & 0xFF) == 0x20);
    assert!((w3000 & (MPH_LEFT_RESET | MPH_ALREADY_NFC)) == (MPH_LEFT_RESET | MPH_ALREADY_NFC));
    let mut fw = 0xFF01u32;
    while fw <= 0xFF5E {
        let b1 = (0x80 | ((fw >> 6) & 63)) as u8;
        let b2 = (0x80 | (fw & 63)) as u8;
        assert!((b1 == 0xBC && b2 >= 0x81) || (b1 == 0xBD && b2 <= 0x9E));
        let ascii = ((b1 << 6) | (b2 & 0x3F)).wrapping_add(0x20);
        let expect = (fw - 0xFEE0) as u8;
        assert!(ascii == expect && ascii >= 0x21 && ascii <= 0x7E);
        let w = compat_mph_const(fw);
        assert!(((w >> 48) & 7) == 1 && (w & 0xFF) == (expect as u64));
        assert!((w & (MPH_LEFT_RESET | MPH_ALREADY_NFC)) == (MPH_LEFT_RESET | MPH_ALREADY_NFC));
        fw += 1;
    }
    // Verify CJK Unified Ideographs Extension A (`U+3400..=U+3FFF` = `E3 90..BF`) is 100% calm in all 4 forms.
    let mut cjk_a = 0x3400u32;
    while cjk_a <= 0x3FFF {
        let id = prop_id_c(cjk_a);
        assert!(id <= 1);
        cjk_a += 1;
    }
    // Verify `E2 80 82..BF` (`U+2002..=U+203F`) and `E2 94..9F` (`U+2500..=U+27FF`) are 100% NFD-calm
    // (`ccc == 0 && !FLAG_DECOMP`).
    let mut e2c = 0x2002u32;
    while e2c <= 0x203F {
        assert!(ccc_c(e2c) == 0 && (flags_c(e2c) & FLAG_DECOMP) == 0);
        e2c += 1;
    }
    let mut e2s = 0x2500u32;
    while e2s <= 0x27FF {
        assert!(ccc_c(e2s) == 0 && (flags_c(e2s) & FLAG_DECOMP) == 0);
        e2s += 1;
    }

    // G. Exhaustive 2-mark Vietnamese `compose_viet_2m` proof:
    //    Verifies every one of the 60 two-mark syllables in `U+1EA4..=U+1EF1` roundtrips with
    //    `decomp_mph_const`, and that every `Some((b1, b2))` across all 52 ASCII letters × 8 marks²
    //    matches `compose_c(compose_c(ascii, m1), m2)` (or `compose_c(compose_c(ascii, m2), m1)` for dot-below)!
    let mut vi_cnt = 0usize;
    let mut vcp = 0x1EA0u32;
    while vcp <= 0x1EF9 {
        let w = decomp_mph_const(vcp);
        let vlen = ((w >> 48) & 7) as usize;
        let vb = w.to_le_bytes();
        if vlen == 5 {
            let Some((gb1, gb2)) = compose_viet_2m(vb[0], vb[2], vb[4]) else {
                panic!("missing viet 2m");
            };
            let got = 0x1000u32 | (((gb1 & 63) as u32) << 6) | (gb2 & 63) as u32;
            assert!(got == vcp);
            vi_cnt += 1;
        }
        vcp += 1;
    }
    assert!(vi_cnt == 60);
    let marks8: [u8; 8] = [0x80, 0x81, 0x82, 0x83, 0x86, 0x89, 0x9B, 0xA3];
    let mut ai = 0u8;
    while ai < 52 {
        let ch = if ai < 26 { b'A' + ai } else { b'a' + (ai - 26) };
        let mut i1 = 0usize;
        while i1 < 8 {
            let mut i2 = 0usize;
            while i2 < 8 {
                let m1 = marks8[i1];
                let m2 = marks8[i2];
                if let Some((gb1, gb2)) = compose_viet_2m(ch, m1, m2) {
                    let got = 0x1000u32 | (((gb1 & 63) as u32) << 6) | (gb2 & 63) as u32;
                    let w = decomp_mph_const(got);
                    assert!(((w >> 48) & 7) == 5);
                    let wb = w.to_le_bytes();
                    assert!(wb[0] == ch && wb[1] == 0xCC && wb[2] == m1 && wb[3] == 0xCC && wb[4] == m2);
                }
                i2 += 1;
            }
            i1 += 1;
        }
        ai += 1;
    }
};
