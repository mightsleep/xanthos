//! Compile-time algebraic lookup tables (Kana, Latin-1/Ext-A, ASCII+mark) and exhaustive proofs.

use super::*;

/// Japanese Hiragana (`U+3040..=U+307F`) & Katakana (`U+30A0..=U+30DF`, `+0x60` copy!)
/// dakuten (`±1` + `U+3099`) and handakuten (`±2` + `U+309A`) bitmasks — both directions from 2 `u64`s.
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
const fn build_latin_nfd_tables() -> ([Align64; 3], [Align64; 3], [u32; 192]) {
    const fn decomp_c(cp: u32) -> (usize, usize) {
        let mut h = (cp.wrapping_mul(0x9E37_79B1) >> 20) as usize & (DECOMP_HT_LEN - 1);
        loop {
            let entry = read_u32_const(OFF_DECOMP_HT + h * 4);
            if entry == 0 {
                return (0, 0);
            }
            if (entry >> 14) == cp {
                return ((entry & 0x0FFF) as usize, (((entry >> 12) & 3) + 1) as usize);
            }
            h = (h + 1) & (DECOMP_HT_LEN - 1);
        }
    }
    const fn compat_first_c(cp: u32) -> u32 {
        let mut h = (cp.wrapping_mul(0x9E37_79B1) >> 19) as usize & (COMPAT_HT_LEN - 1);
        loop {
            let entry = read_u32_const(OFF_COMPAT_HT + h * 4);
            if entry == 0 {
                return 0;
            }
            if (entry >> 13) == cp {
                let off = (entry & 0x1FFF) as usize;
                return read_u32_const(OFF_COMPAT_POOL + off * 4) & COMPAT_CP_MASK;
            }
            h = (h + 1) & (COMPAT_HT_LEN - 1);
        }
    }
    let mut bases = [[0u8; 64]; 3];
    let mut marks = [[0u8; 64]; 3];
    let mut packed = [0u32; 192];
    let mut row = 0usize;
    while row < 3 {
        let mut col = 0usize;
        while col < 64 {
            let cp = 0xC0u32 + ((row as u32) << 6) + col as u32;
            let (off, dlen) = decomp_c(cp);
            let cf = compat_first_c(cp);
            if dlen != 0 {
                assert!(dlen == 2 && cf == 0);
                let d0 = read_u32_const(OFF_DECOMP_POOL + off * 4);
                let d1 = read_u32_const(OFF_DECOMP_POOL + (off + 1) * 4);
                assert!(d0 < 0x80 && d1 >= 0x0300 && d1 <= 0x033F);
                let base = d0 as u8;
                let mark = 0x80u8 | (d1 & 0x3F) as u8;
                bases[row][col] = base;
                marks[row][col] = mark;
                packed[(row << 6) | col] = (base as u32) | 0xCC00 | ((mark as u32) << 16);
            } else if cf != 0 {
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
    // Collect per-mark masks of letters `a in 1..=26` that compose into `U+00C0..=U+017F`.
    let mut mark_masks = [0u32; 64];
    let mut mark_cnt = [0u8; 64];
    let mut m = 0usize;
    while m < 64 {
        let mut a = 1u32;
        while a <= 26 {
            let cu = compose_c(0x40 + a, 0x300 + m as u32);
            let cl = compose_c(0x60 + a, 0x300 + m as u32);
            let ok_u = cu >= 0xC0 && cu <= 0x17F;
            let ok_l = cl >= 0xC0 && cl <= 0x17F;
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
                        let ok_u = cu >= 0xC0 && cu <= 0x17F;
                        let ok_l = cl >= 0xC0 && cl <= 0x17F;
                        if ok_u && ok_l {
                            let u0 = (0xC0 | (cu >> 6)) as u8;
                            let u1 = (0x80 | (cu & 63)) as u8;
                            let l0 = (0xC0 | (cl >> 6)) as u8;
                            let l1 = (0x80 | (cl & 63)) as u8;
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
                            let u0 = (0xC0 | (cu >> 6)) as u8;
                            let u1 = (0x80 | (cu & 63)) as u8;
                            ver[s] = (m as u8) | 0x40;
                            o0[s] = u0;
                            o1[s] = u1;
                        } else {
                            let l0 = (0xC0 | (cl >> 6)) as u8;
                            let l1 = (0x80 | (cl & 63)) as u8;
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
                    let got = (((b0 & 0x1F) as u32) << 6) | (b1 & 0x3F) as u32;
                    assert!(got == expect);
                } else {
                    // Only `Y+0308` (`Ÿ`) is excluded from `U+00C0..=U+017F` (handled by scalar fallback).
                    assert!(expect == 0 || expect > 0x17F || (ascii == b'Y' as usize && m == 8));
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

/// `ASCII 40..7F + U+0300..033F` primary composites as a dense `[mark][ascii & 63]` LE UTF-8 table:
/// - `0x0000`: no primary composite
/// - `o0 | (o1 << 8)`: 2-byte UTF-8 primary composite (`U+00C0..=U+07FF`)
/// - `0xFFFF`: 3-byte UTF-8 primary composite (`U+0800..=U+FFFF`, handled by scalar fallback)
///
/// Padded by 1 trailing `u16` so 32-bit AVX-512 `scale = 2` gathers at index `4095` stay in bounds.
pub(crate) static ASCII_MARK_UTF8: [u16; 64 * 64 + 1] = {
    const fn compose_const(a: u32, b: u32) -> u32 {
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
    const fn decomp_c(cp: u32) -> (usize, usize) {
        let mut h = (cp.wrapping_mul(0x9E37_79B1) >> 20) as usize & (DECOMP_HT_LEN - 1);
        loop {
            let entry = read_u32_const(OFF_DECOMP_HT + h * 4);
            if entry == 0 {
                return (0, 0);
            }
            if (entry >> 14) == cp {
                return ((entry & 0x0FFF) as usize, (((entry >> 12) & 3) + 1) as usize);
            }
            h = (h + 1) & (DECOMP_HT_LEN - 1);
        }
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

    // A. Hangul fixed-point bijection proof for all 11,172 syllables (`0..S_COUNT`) —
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
            let (off, dlen) = decomp_c(cp);
            let is_dak = ((KANA_DAKUTEN_64 >> h) & 1) != 0;
            let is_han = ((KANA_HANDAKUTEN_64 >> h) & 1) != 0;
            if is_dak {
                assert!(dlen == 2);
                assert!(read_u32_const(OFF_DECOMP_POOL + off * 4) == cp - 1);
                assert!(read_u32_const(OFF_DECOMP_POOL + (off + 1) * 4) == 0x3099);
                assert!(compose_c(cp - 1, 0x3099) == cp);
            } else if is_han {
                assert!(dlen == 2);
                assert!(read_u32_const(OFF_DECOMP_POOL + off * 4) == cp - 2);
                assert!(read_u32_const(OFF_DECOMP_POOL + (off + 1) * 4) == 0x309A);
                assert!(compose_c(cp - 2, 0x309A) == cp);
            } else {
                assert!(dlen == 0);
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

    // C. NFD/NFKD Starter-Boundary Proofs for `C3..C5`, `D0/D1`, `E3` (outside combining marks), `E4..ED`:
    //    every code point in these ranges has `ccc == 0`, and its canonical/compat decomposition (if any)
    //    starts with `ccc == 0` — so it is ALWAYS a hard left boundary for NFD & NFKD even if it decomposes!
    const fn compat_first_c(cp: u32) -> u32 {
        let mut h = (cp.wrapping_mul(0x9E37_79B1) >> 19) as usize & (COMPAT_HT_LEN - 1);
        loop {
            let entry = read_u32_const(OFF_COMPAT_HT + h * 4);
            if entry == 0 {
                return 0;
            }
            if (entry >> 13) == cp {
                let off = (entry & 0x1FFF) as usize;
                return read_u32_const(OFF_COMPAT_POOL + off * 4) & COMPAT_CP_MASK;
            }
            h = (h + 1) & (COMPAT_HT_LEN - 1);
        }
    }
    const fn assert_hard_nfd_boundary_range(lo: u32, hi: u32) {
        let mut c = lo;
        while c <= hi {
            assert!(ccc_c(c) == 0);
            let (off, dlen) = decomp_c(c);
            if dlen != 0 {
                assert!(ccc_c(read_u32_const(OFF_DECOMP_POOL + off * 4)) == 0);
            }
            let cf = compat_first_c(c);
            if cf != 0 {
                assert!(ccc_c(cf) == 0);
            }
            c += 1;
        }
    }
    assert_hard_nfd_boundary_range(0x00C0, 0x017F); // `C3`, `C4`, `C5`
    assert_hard_nfd_boundary_range(0x0400, 0x047F); // `D0`, `D1`
    assert_hard_nfd_boundary_range(0x3000, 0x3029); // `E3 80 80..A9`
    assert_hard_nfd_boundary_range(0x3030, 0x3098); // `E3 80 B0..E3 82 98`
    assert_hard_nfd_boundary_range(0x309B, 0x30FF); // `E3 82 9B..E3 83 BF`
    // Verify `3040..307F` & `30A0..30DF` have zero compatibility decompositions (`compat_first_c == 0`),
    // so unvoiced Hiragana/Katakana in those two 64-entry rows are 100% calm in both NFD & NFKD!
    let mut k_chk = 0u32;
    while k_chk < 64 {
        assert!(compat_first_c(0x3040 + k_chk) == 0);
        assert!(compat_first_c(0x30A0 + k_chk) == 0);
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

    // D. Exhaustive Monoid Proofs over `OFF_COMPAT_HT` (all 3,917 entries) and `OFF_COMP_HT`:
    //    - Every compat pool sequence is flattened, has no `QC_NO`, and is canonically ordered.
    //    - `COMPAT_LEFT_RESET` holds iff `ccc(d_0) == 0 && NFC_QC(d_0) == Yes` (hard left boundary
    //      for both NFKC and NFKD; cannot reorder left or compose with any preceding starter).
    //    - `COMPAT_ALREADY_NFC` holds iff UAX #15 D117 canonical composition (including Hangul)
    //      performs zero compositions on the sequence (so `NFKC(c) == NFKD(c) == seq`).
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
        let off = OFF_COMP_HT + ci * 8;
        let entry = u64::from_le_bytes([
            DATA.0[off],
            DATA.0[off + 1],
            DATA.0[off + 2],
            DATA.0[off + 3],
            DATA.0[off + 4],
            DATA.0[off + 5],
            DATA.0[off + 6],
            DATA.0[off + 7],
        ]);
        if entry != 0 {
            let a = (entry >> 42) as u32;
            let b = ((entry >> 21) & 0x1F_FFFF) as u32;
            let composed = (entry & 0x1F_FFFF) as u32;
            let fa = DATA.0[OFF_META + (prop_id_c(a) as usize) * 2 + 1];
            let fb = DATA.0[OFF_META + (prop_id_c(b) as usize) * 2 + 1];
            let fc = DATA.0[OFF_META + (prop_id_c(composed) as usize) * 2 + 1];
            if ((fa | fb) & FLAG_COMPAT_DECOMP) == 0 {
                assert!((fc & FLAG_COMPAT_DECOMP) == 0);
            }
        }
        ci += 1;
    }
    let mut ki = 0usize;
    while ki < COMPAT_HT_LEN {
        let entry = read_u32_const(OFF_COMPAT_HT + ki * 4);
        if entry != 0 {
            let off = (entry & 0x1FFF) as usize;
            let word0 = read_u32_const(OFF_COMPAT_POOL + off * 4);
            let len = (word0 >> 24) as usize;
            assert!(len >= 1 && off + len <= COMPAT_POOL_LEN);
            let first = word0 & COMPAT_CP_MASK;
            let first_id = prop_id_c(first) as usize;
            let first_ccc = DATA.0[OFF_META + first_id * 2];
            let first_flags = DATA.0[OFF_META + first_id * 2 + 1];
            let expect_left = first_ccc == 0 && (first_flags & 3) == 0;
            assert!(((word0 & COMPAT_LEFT_RESET) != 0) == expect_left);
            if expect_left {
                assert!(first.wrapping_sub(V_BASE) >= V_COUNT);
                assert!(first <= T_BASE || first >= T_BASE + T_COUNT);
            }
            let mut prev_ccc = 0u8;
            let mut starter = u32::MAX;
            let mut last_ccc = 0u8;
            let mut expect_nfc = true;
            let mut j = 0usize;
            while j < len {
                let ch = if j == 0 {
                    first
                } else {
                    read_u32_const(OFF_COMPAT_POOL + (off + j) * 4)
                };
                assert!(ch < (1 << 21));
                assert!(ch.wrapping_sub(S_BASE) >= S_COUNT);
                let id = prop_id_c(ch) as usize;
                let ch_ccc = DATA.0[OFF_META + id * 2];
                let ch_flags = DATA.0[OFF_META + id * 2 + 1];
                assert!((ch_flags & (FLAG_DECOMP | FLAG_COMPAT_DECOMP)) == 0);
                assert!((ch_flags & 3) != QC_NO);
                if ch_ccc != 0 {
                    assert!(prev_ccc <= ch_ccc);
                }
                prev_ccc = ch_ccc;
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
                j += 1;
            }
            assert!(((word0 & COMPAT_ALREADY_NFC) != 0) == expect_nfc);
        }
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
    //    `COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC` via `((b1 << 6) | (b2 & 0x3F)).wrapping_add(0x20)`.
    const fn compat_word0_c(cp: u32) -> u32 {
        let mut h = (cp.wrapping_mul(0x9E37_79B1) >> 19) as usize & (COMPAT_HT_LEN - 1);
        loop {
            let entry = read_u32_const(OFF_COMPAT_HT + h * 4);
            if entry == 0 {
                return 0;
            }
            if (entry >> 13) == cp {
                let off = (entry & 0x1FFF) as usize;
                return read_u32_const(OFF_COMPAT_POOL + off * 4);
            }
            h = (h + 1) & (COMPAT_HT_LEN - 1);
        }
    }
    let w3000 = compat_word0_c(0x3000);
    assert!((w3000 >> 24) == 1 && (w3000 & COMPAT_CP_MASK) == 0x20);
    assert!((w3000 & (COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC)) == (COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC));
    let mut fw = 0xFF01u32;
    while fw <= 0xFF5E {
        let b1 = (0x80 | ((fw >> 6) & 63)) as u8;
        let b2 = (0x80 | (fw & 63)) as u8;
        assert!((b1 == 0xBC && b2 >= 0x81) || (b1 == 0xBD && b2 <= 0x9E));
        let ascii = ((b1 << 6) | (b2 & 0x3F)).wrapping_add(0x20);
        let expect = (fw - 0xFEE0) as u8;
        assert!(ascii == expect && ascii >= 0x21 && ascii <= 0x7E);
        let w = compat_word0_c(fw);
        assert!((w >> 24) == 1 && (w & COMPAT_CP_MASK) == (expect as u32));
        assert!((w & (COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC)) == (COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC));
        fw += 1;
    }
    // Verify CJK Unified Ideographs Extension A (`U+3400..=U+3FFF` = `E3 90..BF`) is 100% calm in all 4 forms.
    let mut cjk_a = 0x3400u32;
    while cjk_a <= 0x3FFF {
        let id = prop_id_c(cjk_a);
        assert!(id <= 1);
        cjk_a += 1;
    }
};
