//! Unicode 18.0 normalization (UAX #15) with a multi-stage SIMD calm filter and zero-copy fast path.
//!
//! Named after `U+2126` (OHM SIGN `Ω`), which normalizes to `U+03A9` (GREEK CAPITAL LETTER OMEGA).
//!
//! ```
//! use std::borrow::Cow;
//!
//! assert!(matches!(ohm::nfc("Příliš žluťoučký kůň"), Cow::Borrowed(_)));
//! assert_eq!(ohm::nfc("e\u{0301}"), "é");
//! assert_eq!(ohm::nfd("é"), "e\u{0301}");
//! assert_eq!(ohm::nfc("\u{2126}"), "\u{03A9}");
//! assert!(ohm::is_nfc("é"));
//! assert!(!ohm::is_nfc("e\u{0301}"));
//! assert!(ohm::is_nfd("e\u{0301}"));
//! assert!(!ohm::is_nfd("é"));
//! assert_eq!(ohm::nfkc("\u{FB01}x\u{00B2}"), "fix2");
//! assert_eq!(ohm::nfkd("\u{00C9}\u{00B2}"), "E\u{0301}2");
//! assert!(ohm::is_nfkc("fix2"));
//! assert!(!ohm::is_nfkc("\u{FB01}x\u{00B2}"));
//! assert!(ohm::is_nfkd("E\u{0301}2"));
//! assert!(!ohm::is_nfkd("\u{00C9}\u{00B2}"));
//! ```
//!
//! Almost all real-world UTF-8 text is already in NFC. We scan 64 bytes at a time through a
//! three-tier calm filter that proves a chunk has no combining marks (`ccc != 0`) and no
//! `NFC_Quick_Check != Yes` code points:
//!
//! 1. **Pure ASCII** (`high == 0`): 1 vector test per 64 bytes (2× unrolled to 128 B).
//! 2. **Lead-byte filter** (`hot_lead[b0 & 63]`): 45 of 64 UTF-8 lead bytes (Latin-1/Ext-A/B
//!    `C2..CB`, Cyrillic `D0/D1`, CJK `E4..E9`, Hangul `EB..ED`, etc.) have zero dangerous code
//!    points and clear in 3 instructions without touching `v1`/`v2`.
//! 3. **128-slot perfect hash interval filter** (`(lead, mid) -> (owner, lo, len)`): clears
//!    emoji (`F0 9F`), Arabic letters, Japanese kana, Hangul `EA B0..BF`, and non-mark ranges.
//!
//! When a chunk trips the interval filter, an inline zero-copy verifier checks the local cluster
//! in place (using the SIMD hit mask to skip decoding calm successors and `prop_id == 0` inert
//! starters to skip composition lookups); already-NFC scripts with frequent combining marks (Thai,
//! Hindi, Tamil) stay `Cow::Borrowed` with zero allocation. When an actual rewrite is required, a
//! dedicated out-of-line dirty-run normalizer processes dense NFD runs without AVX-512 register
//! thrashing and returns to the SIMD scanner once 24 calm bytes are seen.

#![no_std]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

const BIN_LEN: usize = include_bytes!("tables.bin").len();

#[repr(C, align(64))]
struct Aligned([u8; BIN_LEN]);

static DATA: Aligned = Aligned(*include_bytes!("tables.bin"));

const OFF_HOT_LEAD: usize = 0;
const OFF_G: usize = 64;
const OFF_V: usize = 128;
const OFF_LO: usize = 256;
const OFF_LEN: usize = 384;
const OFF_NFD_HOT_LEAD: usize = 512;
const OFF_NFD_G: usize = 576;
const OFF_NFD_V: usize = 640;
const OFF_NFD_LO: usize = 768;
const OFF_NFD_LEN: usize = 896;
const OFF_NFD_HOT_BITS: usize = 1024;
const OFF_NFD_DECOMP_BITS: usize = 2048;
const OFF_NFKC_HOT_LEAD: usize = 3072;
const OFF_NFKC_G: usize = 3136;
const OFF_NFKC_V: usize = 3200;
const OFF_NFKC_LO: usize = 3328;
const OFF_NFKC_LEN: usize = 3456;
const OFF_NFKC_2B: usize = 3584;
const OFF_NFKC_E2_LO: usize = 3648;
const OFF_NFKC_E2_LEN: usize = 3712;
const OFF_NFKC_F0_LO: usize = 3776;
const OFF_NFKC_F0_LEN: usize = 3840;
const OFF_NFKC_HOT_BITS: usize = 3904;
const OFF_NFKC_2B_HOT_BITS: usize = 4928;
const OFF_NFKD_HOT_LEAD: usize = 5184;
const OFF_NFKD_G: usize = 5248;
const OFF_NFKD_V: usize = 5312;
const OFF_NFKD_LO: usize = 5440;
const OFF_NFKD_LEN: usize = 5568;
const OFF_NFKD_2B: usize = 5696;
const OFF_NFKD_E2_LO: usize = 5760;
const OFF_NFKD_E2_LEN: usize = 5824;
const OFF_NFKD_F0_LO: usize = 5888;
const OFF_NFKD_F0_LEN: usize = 5952;
const OFF_NFKD_HOT_BITS: usize = 6016;
const OFF_NFKD_DECOMP_BITS: usize = 7040;
const OFF_NFKD_2B_HOT_BITS: usize = 8064;
const OFF_NFKD_2B_DECOMP_BITS: usize = 8320;
const OFF_META: usize = 8576;
const OFF_HEADER: usize = 9088;
const OFF_DECOMP_HT: usize = 9104;
const DECOMP_HT_LEN: usize = 4096;
const OFF_COMP_HT: usize = OFF_DECOMP_HT + DECOMP_HT_LEN * 4;
const COMP_HT_LEN: usize = 2048;
const OFF_COMPAT_HT: usize = OFF_COMP_HT + COMP_HT_LEN * 8;
const COMPAT_HT_LEN: usize = 8192;
const OFF_DECOMP_POOL: usize = OFF_COMPAT_HT + COMPAT_HT_LEN * 4;

const PROP_BLOCKS: usize = read_u32_const(OFF_HEADER) as usize;
const N_ROWS: usize = read_u32_const(OFF_HEADER + 4) as usize;
const DECOMP_POOL_LEN: usize = read_u32_const(OFF_HEADER + 8) as usize;
const COMPAT_POOL_LEN: usize = read_u32_const(OFF_HEADER + 12) as usize;
const OFF_COMPAT_POOL: usize = OFF_DECOMP_POOL + DECOMP_POOL_LEN * 4;
const OFF_BLOCK_IDX: usize = OFF_COMPAT_POOL + COMPAT_POOL_LEN * 4;
const OFF_ROWS: usize = OFF_BLOCK_IDX + PROP_BLOCKS * 2;

/// Exact 64-bit mask of NFKC/NFKD-hot code points in `U+2000..=U+203F` (`E2 80 80..BF`).
/// Clears common English curly quotes (`‘ ’ “ ”`) and dashes (`– —`) with zero false positives.
const NFKC_E2_80_BITS: u64 = 0x50D8_8070_0082_07FF;

const _: () = {
    assert!(OFF_ROWS + N_ROWS * 64 == BIN_LEN);

    // Compile-time proof that all Stage-1.5 fast rules agree 100% with `src/nfc.bin`:
    //   - `D8`: active only for `b1 in 0x90..=0x9A` (`lo=0x90, len=10`)
    //   - `D9`: active only for `b1 in 0x8B..=0xB0` (`lo=0x8B, len=37`)
    //   - `E2 80`: active only for `b2 in 0x80..=0x81` (`lo=0x80, len=1`)
    //   - `E3`: active only for `b1 == 0x80` (`lo=0xAA, len=5`) and `b1 == 0x82` (`lo=0x99, len=1`)
    //   - `EA`: inactive for all `b1 >= 0xB0` (Hangul syllables under `EA`)
    //   - `EF`: inactive for all `b1 >= 0xB9`, and for `b1 == 0xB8` active only for `b2 >= 0xA0` (`lo=0xA0, len=15`)
    //   - `F0`: inactive for `b1 == 0x9F` (all emoji)
    const fn slot_of(lead: u8, b1: u8) -> usize {
        let g = DATA.0[OFF_G + (lead & 63) as usize];
        ((if lead >= 0xE0 { g.wrapping_add(b1) } else { g }) & 127) as usize
    }
    const fn slot_active(lead: u8, b1: u8) -> bool {
        let s = slot_of(lead, b1);
        DATA.0[OFF_V + s] == lead
    }

    let s_d8 = slot_of(0xD8, 0);
    assert!(DATA.0[OFF_V + s_d8] == 0xD8 && DATA.0[OFF_LO + s_d8] == 0x90 && DATA.0[OFF_LEN + s_d8] == 10);
    let s_d9 = slot_of(0xD9, 0);
    assert!(DATA.0[OFF_V + s_d9] == 0xD9 && DATA.0[OFF_LO + s_d9] == 0x8B && DATA.0[OFF_LEN + s_d9] == 37);

    let s_e2_80 = slot_of(0xE2, 0x80);
    assert!(DATA.0[OFF_V + s_e2_80] == 0xE2 && DATA.0[OFF_LO + s_e2_80] == 0x80 && DATA.0[OFF_LEN + s_e2_80] == 1);

    assert!(!slot_active(0xF0, 0x9F));

    let mut b1 = 0x80u8;
    while b1 <= 0xBF {
        if b1 == 0x80 {
            let s = slot_of(0xE3, b1);
            assert!(DATA.0[OFF_V + s] == 0xE3 && DATA.0[OFF_LO + s] == 0xAA && DATA.0[OFF_LEN + s] == 5);
        } else if b1 == 0x82 {
            let s = slot_of(0xE3, b1);
            assert!(DATA.0[OFF_V + s] == 0xE3 && DATA.0[OFF_LO + s] == 0x99 && DATA.0[OFF_LEN + s] == 1);
        } else {
            assert!(!slot_active(0xE3, b1));
        }

        if b1 >= 0xB0 {
            assert!(!slot_active(0xEA, b1));
        }
        if b1 >= 0xB9 {
            assert!(!slot_active(0xEF, b1));
        } else if b1 == 0xB8 {
            let s = slot_of(0xEF, b1);
            assert!(DATA.0[OFF_V + s] == 0xEF && DATA.0[OFF_LO + s] == 0xA0 && DATA.0[OFF_LEN + s] == 15);
        }
        b1 += 1;
    }

    // Compile-time proof for Step 3 SIMD isolated-mark filter (`filter_safe_e0_hits`):
    const fn prop_id_const(c: u32) -> u8 {
        let block = (c >> 6) as usize;
        if block >= PROP_BLOCKS {
            return 0;
        }
        let off = OFF_BLOCK_IDX + block * 2;
        let row = u16::from_le_bytes([DATA.0[off], DATA.0[off + 1]]) as usize;
        DATA.0[OFF_ROWS + (row << 6) + (c & 63) as usize]
    }
    const fn meta_const(id: u8) -> (u8, u8) {
        let off = OFF_META + (id as usize) * 2;
        (DATA.0[off], DATA.0[off + 1])
    }
    const fn cp_e0(b1: u8, b2: u8) -> u32 {
        (((b1 & 63) as u32) << 6) | ((b2 & 63) as u32)
    }

    // 1. All 9 Indic viramas `E0 {A5,A7,A9,AB,AD,AF,B1,B3,B5} 8D` have `ccc=9, qc=Yes, !decomp, !compose_first`.
    let mut v1 = 0xA5u8;
    while v1 <= 0xB5 {
        let m = meta_const(prop_id_const(cp_e0(v1, 0x8D)));
        assert!(m.0 == 9 && m.1 == 0);
        v1 += 2;
    }
    // 2. Devanagari `E0 A4 pm1` (except `A9, B1, B4, BC`) are calm & `!has_decomp` (`prop_id <= 1`),
    //    and additionally excluding `A8, B0, B3` (`0928, 0930, 0933`) are completely inert (`prop_id == 0`)!
    let mut pm1 = 0x80u8;
    while pm1 <= 0xBF {
        if pm1 != 0xA9 && pm1 != 0xB1 && pm1 != 0xB4 && pm1 != 0xBC {
            let pid = prop_id_const(cp_e0(0xA4, pm1));
            assert!(pid <= 1);
            if pm1 != 0xA8 && pm1 != 0xB0 && pm1 != 0xB3 {
                assert!(pid == 0);
            }
        }
        // 3. Tamil `E0 AE 95..=BD` are completely inert (`prop_id == 0`).
        if pm1 >= 0x95 && pm1 <= 0xBD {
            assert!(prop_id_const(cp_e0(0xAE, pm1)) == 0);
        }
        pm1 += 1;
    }
    // Devanagari nukta `U+093C` (`E0 A4 BC`) is `ccc=7, QC_MAYBE, !decomp, !compose_first`.
    let m_93c = meta_const(prop_id_const(0x093C));
    assert!(m_93c.0 == 7 && m_93c.1 == QC_MAYBE);
    // Tamil `U+0BBE` (`E0 AE BE`) is `ccc=0, QC_MAYBE, !decomp, !compose_first`.
    let m_bbe = meta_const(prop_id_const(0x0BBE));
    assert!(m_bbe.0 == 0 && m_bbe.1 == QC_MAYBE);

    // 4. Thai `U+0E00..=0x0E7F` (`E0 B8/B9 ..`): zero canon decomp, zero compose_first, all NFC qc=Yes;
    //    only `U+0E33` (`E0 B8 B3`) has `FLAG_COMPAT_DECOMP`;
    //    only `0E38..0E3A` (`ccc <= 103`) and `0E48..0E4B` (`ccc == 107`) have `ccc != 0`.
    let mut c = 0x0E00u32;
    while c <= 0x0E7F {
        let m = meta_const(prop_id_const(c));
        if c == 0x0E33 {
            assert!(m.0 == 0 && m.1 == FLAG_COMPAT_DECOMP);
        } else {
            assert!(m.1 == 0);
        }
        if c >= 0x0E38 && c <= 0x0E3A {
            assert!(m.0 > 0 && m.0 <= 103);
        } else if c >= 0x0E48 && c <= 0x0E4B {
            assert!(m.0 == 107);
        } else {
            assert!(m.0 == 0);
        }
        c += 1;
    }

    // 5. All `0x0300..=0x033F` (`CC 80..BF`) have `ccc > 0`, `!has_decomp`, `!compat_decomp`, and `NFC_QC != No`.
    let mut c3 = 0x0300u32;
    while c3 <= 0x033F {
        let m = meta_const(prop_id_const(c3));
        assert!(m.0 > 0 && (m.1 & (QC_NO | FLAG_DECOMP | FLAG_COMPAT_DECOMP)) == 0);
        c3 += 1;
    }
    // 6. Combining dakuten/handakuten `U+3099`/`U+309A` have `ccc == 8`, `QC_MAYBE`, `!decomp`, `!compat`.
    let m_3099 = meta_const(prop_id_const(0x3099));
    let m_309a = meta_const(prop_id_const(0x309A));
    assert!(m_3099.0 == 8 && m_3099.1 == QC_MAYBE && m_309a.0 == 8 && m_309a.1 == QC_MAYBE);

    // 7. `NFKC_E2_80_BITS` matches `U+2000..=U+203F` for both NFKC and NFKD!
    let mut k = 0u32;
    while k < 64 {
        let m = meta_const(prop_id_const(0x2000 + k));
        let hot_kc = m.0 != 0 || (m.1 & (3 | FLAG_COMPAT_DECOMP)) != 0;
        let hot_kd = m.0 != 0 || (m.1 & (FLAG_DECOMP | FLAG_COMPAT_DECOMP)) != 0;
        let bit = ((NFKC_E2_80_BITS >> k) & 1) != 0;
        assert!(hot_kc == bit && hot_kd == bit);
        k += 1;
    }

    // 8. Compile-time proofs for AVX2 Stage-2 calm rules across NFC, NFKC, NFD, and NFKD:
    const fn is_nfc_calm_c(c: u32) -> bool {
        prop_id_const(c) <= MAX_NFC_CALM_ID
    }
    const fn is_nfkc_calm_c(c: u32) -> bool {
        prop_id_const(c) <= MAX_NFKC_CALM_ID
    }
    const fn is_nfd_calm_c(c: u32) -> bool {
        let id = prop_id_const(c);
        if id <= 7 {
            (id & 2) == 0
        } else {
            let m = meta_const(id);
            m.0 == 0 && (m.1 & FLAG_DECOMP) == 0
        }
    }
    const fn is_nfkd_calm_c(c: u32) -> bool {
        let id = prop_id_const(c);
        if id <= 7 {
            id <= 1
        } else {
            let m = meta_const(id);
            m.0 == 0 && (m.1 & (FLAG_DECOMP | FLAG_COMPAT_DECOMP)) == 0
        }
    }
    const fn cp_2b(b0: u8, b1: u8) -> u32 {
        (((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32)
    }
    const fn cp_3b(b0: u8, b1: u8, b2: u8) -> u32 {
        (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32)
    }

    // 8a. 2-byte calm rules (`C2`, `C4`, `C5`, `D0`, `D1`, `D8`, `D9`):
    let mut b1 = 0x80u8;
    while b1 <= 0xBF {
        // NFKC & NFKD: C2 < A0 || AB || BB; NFKC: C4 < B2; C5 != {80, 89, BF}
        if b1 < 0xA0 || b1 == 0xAB || b1 == 0xBB {
            assert!(is_nfkc_calm_c(cp_2b(0xC2, b1)) && is_nfkd_calm_c(cp_2b(0xC2, b1)));
        }
        if b1 < 0xB2 {
            assert!(is_nfkc_calm_c(cp_2b(0xC4, b1)));
        }
        if b1 != 0x80 && b1 != 0x89 && b1 != 0xBF {
            assert!(is_nfkc_calm_c(cp_2b(0xC5, b1)));
        }
        // NFD & NFKD: D0 >= 9A && != B9; D1 < 90
        if b1 >= 0x9A && b1 != 0xB9 {
            assert!(is_nfd_calm_c(cp_2b(0xD0, b1)) && is_nfkd_calm_c(cp_2b(0xD0, b1)));
        }
        if b1 < 0x90 {
            assert!(is_nfd_calm_c(cp_2b(0xD1, b1)) && is_nfkd_calm_c(cp_2b(0xD1, b1)));
        }
        // Arabic D8/D9: NFC `D9` outside `8B..B0`; NFKC `D9 < 8B` or `A0..AF` (since `0675..0678` = `B5..B8` are compat!).
        if b1.wrapping_sub(0x90) > 10 {
            assert!(is_nfc_calm_c(cp_2b(0xD8, b1)) && is_nfkc_calm_c(cp_2b(0xD8, b1)));
        }
        if b1.wrapping_sub(0x8B) > 37 || (b1 >= 0xA0 && b1 <= 0xAF) {
            assert!(is_nfc_calm_c(cp_2b(0xD9, b1)));
        }
        if b1 < 0x8B || (b1 >= 0xA0 && b1 <= 0xAF) {
            assert!(is_nfkc_calm_c(cp_2b(0xD9, b1)));
        }
        if b1 >= 0xA7 {
            assert!(is_nfd_calm_c(cp_2b(0xD8, b1)) && is_nfkd_calm_c(cp_2b(0xD8, b1)));
        }
        if b1 < 0x8B {
            assert!(is_nfd_calm_c(cp_2b(0xD9, b1)) && is_nfkd_calm_c(cp_2b(0xD9, b1)));
        }
        b1 += 1;
    }

    // 8b. 3-byte calm rules (`E0` Devanagari/Tamil/Thai, `E1 84..87` Hangul Jamo, `E2 80`, `E3`):
    let mut x2 = 0x80u8;
    while x2 <= 0xBF {
        // Devanagari E0 A4 / A5
        if x2 != 0xBC {
            assert!(is_nfc_calm_c(cp_e0(0xA4, x2)) && is_nfkc_calm_c(cp_e0(0xA4, x2)));
            if x2 != 0xA9 && x2 != 0xB1 && x2 != 0xB4 {
                assert!(is_nfd_calm_c(cp_e0(0xA4, x2)) && is_nfkd_calm_c(cp_e0(0xA4, x2)));
            }
        }
        if x2 != 0x8D && x2.wrapping_sub(0x91) > 14 {
            assert!(is_nfc_calm_c(cp_e0(0xA5, x2)) && is_nfkc_calm_c(cp_e0(0xA5, x2)));
            assert!(is_nfd_calm_c(cp_e0(0xA5, x2)) && is_nfkd_calm_c(cp_e0(0xA5, x2)));
        }
        // Tamil E0 AE / AF
        if x2 != 0xBE {
            assert!(is_nfc_calm_c(cp_e0(0xAE, x2)) && is_nfkc_calm_c(cp_e0(0xAE, x2)));
        }
        if x2 != 0x94 {
            assert!(is_nfd_calm_c(cp_e0(0xAE, x2)) && is_nfkd_calm_c(cp_e0(0xAE, x2)));
        }
        if x2 != 0x8D && x2 != 0x97 {
            assert!(is_nfc_calm_c(cp_e0(0xAF, x2)) && is_nfkc_calm_c(cp_e0(0xAF, x2)));
        }
        if x2 < 0x8A || x2 > 0x8D {
            assert!(is_nfd_calm_c(cp_e0(0xAF, x2)) && is_nfkd_calm_c(cp_e0(0xAF, x2)));
        }
        // E2 80 NFKC/NFKD calm subranges (ZWJ 8D, en/em dash 93/94, curly quotes 98..9D, etc.)
        if x2.wrapping_sub(0x8B) <= 5 || x2.wrapping_sub(0x92) <= 4 || x2.wrapping_sub(0x98) <= 11 {
            assert!(is_nfkc_calm_c(cp_3b(0xE2, 0x80, x2)) && is_nfkd_calm_c(cp_3b(0xE2, 0x80, x2)));
        }
        // E3 80 81..A9 (`、。《》「」`), E3 81 (Hiragana), E3 82 outside 99..9F, E3 83 != BF
        if x2.wrapping_sub(0x81) <= 0x28 {
            assert!(is_nfkc_calm_c(cp_3b(0xE3, 0x80, x2)) && is_nfkd_calm_c(cp_3b(0xE3, 0x80, x2)));
        }
        assert!(is_nfkc_calm_c(cp_3b(0xE3, 0x81, x2)));
        if x2.wrapping_sub(0x99) > 6 {
            assert!(is_nfkc_calm_c(cp_3b(0xE3, 0x82, x2)));
        }
        if x2 != 0xBF {
            assert!(is_nfkc_calm_c(cp_3b(0xE3, 0x83, x2)));
        }
        x2 += 1;
    }

    // 8c. Hangul Jamo `U+1100..=U+11FF` (`E1 84..87`) are all NFD-calm & NFKD-calm!
    let mut jamo = 0x1100u32;
    while jamo <= 0x11FF {
        assert!(is_nfd_calm_c(jamo) && is_nfkd_calm_c(jamo));
        jamo += 1;
    }
    // 8d. `E3 90..BF` (CJK Unified Ideographs Ext A, `U+3400..U+4DBF`) are all NFKC-calm & NFKD-calm!
    let mut exta = 0x3400u32;
    while exta <= 0x4DBF {
        assert!(is_nfkc_calm_c(exta) && is_nfkd_calm_c(exta));
        exta += 1;
    }
    // 8e. `F0 9F` (`U+1F000..U+1FFFF`) are all NFD-calm!
    let mut em = 0x1F000u32;
    while em <= 0x1FFFF {
        assert!(is_nfd_calm_c(em));
        em += 1;
    }
    // 8f. `EA B0..BF` (`U+AC00..U+AFFF`, Hangul syllables) are all NFC-calm & NFKC-calm!
    let mut ea_cp = 0xAC00u32;
    while ea_cp <= 0xAFFF {
        assert!(is_nfc_calm_c(ea_cp) && is_nfkc_calm_c(ea_cp));
        ea_cp += 1;
    }
    // 8g. `EF B9..BF` (`U+FE40..=U+FFFF`) are all NFC-calm & NFD-calm!
    let mut ef_cp = 0xFE40u32;
    while ef_cp <= 0xFFFF {
        assert!(is_nfc_calm_c(ef_cp) && is_nfd_calm_c(ef_cp));
        ef_cp += 1;
    }
    // 8h. `E3 80` (`U+3000..=U+303F`) outside `AA..AF` (`U+302A..=U+302F`) are all NFC-calm & NFD-calm!
    let mut e3_80 = 0x3000u32;
    while e3_80 <= 0x303F {
        if e3_80 < 0x302A || e3_80 > 0x302F {
            assert!(is_nfc_calm_c(e3_80) && is_nfd_calm_c(e3_80));
        }
        e3_80 += 1;
    }
    // 8i. Compile-time proof for SWAR `zero_lane` and Stage-1 `hot_stage1_*` across all 256 byte
    // values (packed 8-per-word to also prove zero inter-lane carries/borrows!).
    let mut g = 0usize;
    while g < 32 {
        let mut w = 0u64;
        let mut expected_zero = 0u64;
        let mut k = 0usize;
        while k < 8 {
            let b = (g * 8 + k) as u8;
            w |= (b as u64) << (k * 8);
            if b == 0 {
                expected_zero |= 0x80u64 << (k * 8);
            }
            k += 1;
        }
        assert!(portable::zero_lane(w) == expected_zero);
        if g < 24 {
            // ASCII (`0x00..=0x7F`) and continuation bytes (`0x80..=0xBF`) must never trigger Stage-1!
            assert!(portable::hot_stage1_nfc::<false>(w) == 0);
            assert!(portable::hot_stage1_nfc::<true>(w) == 0);
            assert!(portable::hot_stage1_nfd::<false>(w) == 0);
            assert!(portable::hot_stage1_nfd::<true>(w) == 0);
        } else {
            // Lead bytes (`0xC0..=0xFF`): zero false negatives against `HOT_BITS_*`!
            let h_nfc = portable::hot_stage1_nfc::<false>(w);
            let h_nfkc = portable::hot_stage1_nfc::<true>(w);
            let h_nfd = portable::hot_stage1_nfd::<false>(w);
            let h_nfkd = portable::hot_stage1_nfd::<true>(w);
            let mut j = 0usize;
            while j < 8 {
                let idx = (g - 24) * 8 + j;
                let bit = 0x80u64 << (j * 8);
                if ((HOT_BITS_NFC >> idx) & 1) != 0 {
                    assert!((h_nfc & bit) != 0);
                }
                if ((HOT_BITS_NFKC >> idx) & 1) != 0 {
                    assert!((h_nfkc & bit) != 0);
                }
                if ((HOT_BITS_NFD >> idx) & 1) != 0 {
                    assert!((h_nfd & bit) != 0);
                }
                if ((HOT_BITS_NFKD >> idx) & 1) != 0 {
                    assert!((h_nfkd & bit) != 0);
                }
                j += 1;
            }
        }
        g += 1;
    }
};

const fn hot_bits_const(off: usize) -> u64 {
    let mut bits = 0u64;
    let mut i = 0usize;
    while i < 64 {
        if DATA.0[off + i] != 0 {
            bits |= 1u64 << i;
        }
        i += 1;
    }
    bits
}

const HOT_BITS_NFC: u64 = hot_bits_const(OFF_HOT_LEAD);
const HOT_BITS_NFD: u64 = hot_bits_const(OFF_NFD_HOT_LEAD);
const HOT_BITS_NFKC: u64 = hot_bits_const(OFF_NFKC_HOT_LEAD);
const HOT_BITS_NFKD: u64 = hot_bits_const(OFF_NFKD_HOT_LEAD);

/// Japanese Hiragana (`U+3040..=U+307F`) & Katakana (`U+30A0..=U+30DF`, `+0x60` copy!)
/// dakuten (`±1` + `U+3099`) and handakuten (`±2` + `U+309A`) bitmasks — both directions from 2 `u64`s.
const KANA_DAKUTEN_64: u64 = (1 << 0x0C)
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
const KANA_HANDAKUTEN_64: u64 = (1 << 0x31) | (1 << 0x34) | (1 << 0x37) | (1 << 0x3A) | (1 << 0x3D);

/// Latin-1 (`C3 80..BF`) case-symmetric 32-entry NFD table (`base = BASE[b1 & 31] | (b1 & 0x20)`).
/// `MARK[idx] == 0` means no decomposition; `b1 == 0x9F` (`ß`) is the lone asymmetric exception.
const LATIN1_BASE: [u8; 32] = [
    b'A', b'A', b'A', b'A', b'A', b'A', 0, b'C', b'E', b'E', b'E', b'E', b'I', b'I', b'I', b'I', 0,
    b'N', b'O', b'O', b'O', b'O', b'O', 0, 0, b'U', b'U', b'U', b'U', b'Y', 0, b'Y',
];
const LATIN1_MARK: [u8; 32] = [
    0x80, 0x81, 0x82, 0x83, 0x88, 0x8A, 0x00, 0xA7, 0x80, 0x81, 0x82, 0x88, 0x80, 0x81, 0x82, 0x88,
    0x00, 0x83, 0x80, 0x81, 0x82, 0x83, 0x88, 0x00, 0x00, 0x80, 0x81, 0x82, 0x88, 0x81, 0x00, 0x88,
];

/// Case-symmetric inverse of `LATIN1_BASE`/`LATIN1_MARK`: maps `(ascii, cc_b2)` -> `b1` of `C3 b1`,
/// or `0` if the pair does not compose into `U+00C0..=U+00FF`.
#[inline(always)]
const fn compose_latin1_fast(ascii: u8, cc_b2: u8) -> u8 {
    let lower = ascii | 0x20;
    let case_bit = ascii & 0x20;
    if lower < b'a' || lower > b'z' || (ascii & !0x20) < b'A' || (ascii & !0x20) > b'Z' {
        return 0;
    }
    let off: u8 = match (lower, cc_b2) {
        (b'a', 0x80) => 0x80,
        (b'a', 0x81) => 0x81,
        (b'a', 0x82) => 0x82,
        (b'a', 0x83) => 0x83,
        (b'a', 0x88) => 0x84,
        (b'a', 0x8A) => 0x85,
        (b'c', 0xA7) => 0x87,
        (b'e', 0x80) => 0x88,
        (b'e', 0x81) => 0x89,
        (b'e', 0x82) => 0x8A,
        (b'e', 0x88) => 0x8B,
        (b'i', 0x80) => 0x8C,
        (b'i', 0x81) => 0x8D,
        (b'i', 0x82) => 0x8E,
        (b'i', 0x88) => 0x8F,
        (b'n', 0x83) => 0x91,
        (b'o', 0x80) => 0x92,
        (b'o', 0x81) => 0x93,
        (b'o', 0x82) => 0x94,
        (b'o', 0x83) => 0x95,
        (b'o', 0x88) => 0x96,
        (b'u', 0x80) => 0x99,
        (b'u', 0x81) => 0x9A,
        (b'u', 0x82) => 0x9B,
        (b'u', 0x88) => 0x9C,
        (b'y', 0x81) => 0x9D,
        (b'y', 0x88) if case_bit != 0 => 0x9F,
        _ => return 0,
    };
    off | case_bit
}

// Compile-time proofs for all 4 dirty-path algebraic identities (Hangul, Kana, Latin-1, NFD boundaries):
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
        let mut h =
            ((a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77)) >> 21) as usize & (COMP_HT_LEN - 1);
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

    // A. Hangul reciprocal-multiply bijection proof for all 11,172 syllables (`0..S_COUNT`) —
    //    both `u32` scalar AND `u16` SIMD `vpmulhuw` formulas!
    let mut s = 0u32;
    while s < S_COUNT {
        let l = (s * 28_534) >> 24;
        let rem = s - l * N_COUNT;
        let v = (rem * 9_363) >> 18;
        let t = rem - v * T_COUNT;
        assert!(l == s / N_COUNT && v == (s % N_COUNT) / T_COUNT && t == s % T_COUNT);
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

    // C. Latin-1 (`C3 80..BF`) case-symmetric forward + inverse proofs:
    let mut b1 = 0x80u8;
    while b1 <= 0xBF {
        let cp = 0xC0u32 + (b1 - 0x80) as u32;
        let (off, dlen) = decomp_c(cp);
        let mark = LATIN1_MARK[(b1 & 31) as usize];
        if mark != 0 && b1 != 0x9F {
            let base = (LATIN1_BASE[(b1 & 31) as usize] | (b1 & 0x20)) as u32;
            let comb = 0x0300u32 | (mark & 0x3F) as u32;
            assert!(dlen == 2);
            assert!(read_u32_const(OFF_DECOMP_POOL + off * 4) == base);
            assert!(read_u32_const(OFF_DECOMP_POOL + (off + 1) * 4) == comb);
            assert!(compose_latin1_fast(base as u8, mark) == b1);
        } else {
            assert!(dlen == 0);
        }
        b1 += 1;
    }
    let mut ascii = b'A';
    while ascii <= b'z' {
        let mut mb = 0x80u8;
        while mb <= 0xBF {
            let got = compose_latin1_fast(ascii, mb);
            let expect = compose_c(ascii as u32, 0x0300 | (mb & 0x3F) as u32);
            if got != 0 {
                assert!(expect == 0xC0 + (got - 0x80) as u32);
            } else {
                assert!(expect == 0 || expect > 0xFF);
            }
            mb += 1;
        }
        ascii += 1;
    }

    // D. NFD/NFKD Starter-Boundary Proofs for `C3..C5`, `D0/D1`, `E3` (outside combining marks), `E4..ED`:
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
                return read_u32_const(OFF_COMPAT_POOL + off * 4) & 0x00FF_FFFF;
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
    // Cyrillic `й/Й/ё/Ё` exact decompositions & compositions:
    assert!(compose_c(0x0438, 0x0306) == 0x0439 && compose_c(0x0418, 0x0306) == 0x0419);
    assert!(compose_c(0x0435, 0x0308) == 0x0451 && compose_c(0x0415, 0x0308) == 0x0401);
};

#[cfg(target_arch = "x86_64")]
mod cpu {
    #[allow(dead_code)]
    pub(super) const PORTABLE: u8 = 1;
    pub(super) const AVX2: u8 = 2;
    pub(super) const AVX512: u8 = 3;
    pub(super) const AVX512_VBMI2: u8 = 4;

    #[inline(always)]
    pub(super) fn level() -> u8 {
        #[cfg(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
            target_feature = "avx512vbmi2"
        ))]
        {
            AVX512_VBMI2
        }
        #[cfg(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
            not(target_feature = "avx512vbmi2")
        ))]
        {
            AVX512
        }
        #[cfg(not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi"
        )))]
        {
            use core::sync::atomic::{AtomicU8, Ordering};
            static LEVEL: AtomicU8 = AtomicU8::new(0);
            let cached = LEVEL.load(Ordering::Relaxed);
            if cached != 0 {
                return cached;
            }
            let detected = detect();
            LEVEL.store(detected, Ordering::Relaxed);
            detected
        }
    }

    #[cfg(not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi"
    )))]
    #[cold]
    #[inline(never)]
    fn detect() -> u8 {
        use core::arch::x86_64::{__cpuid, __cpuid_count};
        let max_leaf = __cpuid(0).eax;
        if max_leaf < 7 {
            return PORTABLE;
        }
        let leaf1 = __cpuid(1);
        // OSXSAVE (ECX:27) and AVX (ECX:28) must both be set before calling XGETBV.
        if (leaf1.ecx & ((1 << 27) | (1 << 28))) != ((1 << 27) | (1 << 28)) {
            return PORTABLE;
        }
        // SAFETY: OSXSAVE is set, so `xgetbv(0)` is guaranteed valid.
        let xcr0_lo: u32;
        unsafe {
            core::arch::asm!(
                "xgetbv",
                in("ecx") 0u32,
                out("eax") xcr0_lo,
                out("edx") _,
                options(nomem, nostack, preserves_flags),
            );
        }
        // XCR0 bits 1..=2 (XMM + YMM state enabled by OS).
        if (xcr0_lo & 0x6) != 0x6 {
            return PORTABLE;
        }
        let leaf7 = __cpuid_count(7, 0);
        if (leaf7.ebx & (1 << 5)) == 0 {
            return PORTABLE;
        }
        // AVX-512F (EBX:16), AVX-512BW (EBX:30), AVX-512VL (EBX:31), AVX-512VBMI (ECX:1),
        // AVX-512VBMI2 (ECX:6), and OS XCR0 bits 5..=7 (opmask, ZMM_Hi256, Hi16_ZMM -> 0xE6 total).
        let need_ebx = (1u32 << 16) | (1u32 << 30) | (1u32 << 31);
        let has_avx512 = (xcr0_lo & 0xE6) == 0xE6
            && (leaf7.ebx & need_ebx) == need_ebx
            && (leaf7.ecx & (1 << 1)) != 0;
        if has_avx512 {
            if (leaf7.ecx & (1 << 6)) != 0 {
                AVX512_VBMI2
            } else {
                AVX512
            }
        } else {
            AVX2
        }
    }

    /// GFNI, BMI2 and POPCNT, needed on top of `AVX512_VBMI2` by the fixed-stride Hangul NFD kernel.
    /// Every VBMI2 CPU shipped so far has them, but CPUID (and VMs) do not promise it.
    #[inline(always)]
    pub(super) fn has_gfni_bmi2() -> bool {
        #[cfg(all(target_feature = "gfni", target_feature = "bmi2", target_feature = "popcnt"))]
        {
            true
        }
        #[cfg(not(all(target_feature = "gfni", target_feature = "bmi2", target_feature = "popcnt")))]
        {
            use core::sync::atomic::{AtomicU8, Ordering};
            static HAS: AtomicU8 = AtomicU8::new(0);
            let cached = HAS.load(Ordering::Relaxed);
            if cached != 0 {
                return cached == 2;
            }
            let ok = detect_gfni_bmi2();
            HAS.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
            ok
        }
    }

    #[cfg(not(all(target_feature = "gfni", target_feature = "bmi2", target_feature = "popcnt")))]
    #[cold]
    #[inline(never)]
    fn detect_gfni_bmi2() -> bool {
        use core::arch::x86_64::{__cpuid, __cpuid_count};
        if __cpuid(0).eax < 7 {
            return false;
        }
        // POPCNT (leaf 1 ECX:23), BMI2 (leaf 7 EBX:8), GFNI (leaf 7 ECX:8).
        let leaf1 = __cpuid(1);
        let leaf7 = __cpuid_count(7, 0);
        (leaf1.ecx & (1 << 23)) != 0 && (leaf7.ebx & (1 << 8)) != 0 && (leaf7.ecx & (1 << 8)) != 0
    }
}

const fn read_u32_const(off: usize) -> u32 {
    let b = &DATA.0;
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

// Hangul algorithmic constants (Unicode Standard §3.12).
const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT; // 588
const S_COUNT: u32 = L_COUNT * N_COUNT; // 11172

/// Dispatch level of a dirty run's caller (its `TIER` parameter): picks the Hangul kernels it may use.
const TIER_PORTABLE: u8 = 0;
const TIER_AVX2: u8 = 1;
const TIER_WIDE: u8 = 2;

const QC_MAYBE: u8 = 1;
const QC_NO: u8 = 2;
const FLAG_DECOMP: u8 = 4;
const FLAG_COMPOSE_FIRST: u8 = 8;
const FLAG_COMPAT_DECOMP: u8 = 16;

/// Calm `prop_id` layout:
/// - `0..=3`: NFKC-calm AND NFC-calm (`ccc == 0, NFC_QC == Yes, !compat_decomp`):
///   - bit 0 (`1`): `compose_first`
///   - bit 1 (`2`): `has_canon_decomp`
/// - `4..=7`: NFC-calm ONLY (`ccc == 0, NFC_QC == Yes, compat_decomp -> NFKC_QC == No`):
///   - bit 0 (`1`): `compose_first`
///   - bit 1 (`2`): `has_canon_decomp`
///   - bit 2 (`4`): `has_compat_decomp`
/// - `>= 8`: non-NFC-calm (`ccc != 0 || NFC_QC != Yes`).
const MAX_NFKC_CALM_ID: u8 = 3;
const MAX_NFC_CALM_ID: u8 = 7;

#[inline(always)]
fn read_u16(off: usize) -> u16 {
    // SAFETY: callers only pass valid, in-bounds offsets into `DATA.0`.
    let p = unsafe { DATA.0.as_ptr().add(off) };
    u16::from_le_bytes(unsafe { *(p as *const [u8; 2]) })
}

#[inline(always)]
fn read_u32(off: usize) -> u32 {
    // SAFETY: callers only pass valid, in-bounds offsets into `DATA.0`.
    let p = unsafe { DATA.0.as_ptr().add(off) };
    u32::from_le_bytes(unsafe { *(p as *const [u8; 4]) })
}

#[inline(always)]
fn read_u64(off: usize) -> u64 {
    // SAFETY: callers only pass valid, in-bounds offsets into `DATA.0`.
    let p = unsafe { DATA.0.as_ptr().add(off) };
    u64::from_le_bytes(unsafe { *(p as *const [u8; 8]) })
}

#[inline(always)]
fn prop_id(c: u32) -> u8 {
    let block = (c >> 6) as usize;
    if block >= PROP_BLOCKS {
        return 0;
    }
    let row = read_u16(OFF_BLOCK_IDX + block * 2) as usize;
    // SAFETY: `row < N_ROWS` and `(c & 63) < 64`, checked by const assert on `BIN_LEN`.
    unsafe { *DATA.0.get_unchecked(OFF_ROWS + (row << 6) + (c & 63) as usize) }
}

/// Returns `(ccc, flags)` for a `prop_id`, where `flags & 3` is `NFC_QC` (`0=Y, 1=M, 2=N`),
/// `flags & 4 != 0` indicates a canonical decomposition, and `flags & 8 != 0` indicates a starter
/// that can compose as the first character of a primary composite (including Hangul L / LV).
#[inline(always)]
fn prop_meta(id: u8) -> (u8, u8) {
    let off = OFF_META + (id as usize) * 2;
    // SAFETY: `id <= 255`, `OFF_META + 512 <= BIN_LEN`.
    unsafe { (*DATA.0.get_unchecked(off), *DATA.0.get_unchecked(off + 1)) }
}

/// Looks up the non-Hangul primary composition `(a, b) -> composed`.
#[inline(always)]
fn compose_table(a: u32, b: u32) -> Option<u32> {
    let key = ((a as u64) << 21) | (b as u64);
    let mut h = ((a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77)) >> 21) as usize & (COMP_HT_LEN - 1);
    loop {
        let entry = read_u64(OFF_COMP_HT + h * 8);
        if entry == 0 {
            return None;
        }
        if (entry >> 21) == key {
            return Some((entry & 0x1F_FFFF) as u32);
        }
        h = (h + 1) & (COMP_HT_LEN - 1);
    }
}

/// Full primary composition `(a, b) -> composed`, including algorithmic Hangul.
#[inline(always)]
fn compose_pair(a: u32, b: u32) -> Option<u32> {
    if a >= L_BASE {
        let l_idx = a.wrapping_sub(L_BASE);
        if l_idx < L_COUNT {
            let v_idx = b.wrapping_sub(V_BASE);
            if v_idx < V_COUNT {
                return Some(S_BASE + (l_idx * V_COUNT + v_idx) * T_COUNT);
            }
        }
        let s_idx = a.wrapping_sub(S_BASE);
        if s_idx < S_COUNT && s_idx % T_COUNT == 0 {
            let t_idx = b.wrapping_sub(T_BASE);
            if t_idx > 0 && t_idx < T_COUNT {
                return Some(a + t_idx);
            }
        }
    }
    compose_table(a, b)
}

/// Looks up the flattened non-Hangul canonical decomposition of `cp`.
#[inline(always)]
fn decomp_table(cp: u32) -> Option<(usize, usize)> {
    let mut h = (cp.wrapping_mul(0x9E37_79B1) >> 20) as usize & (DECOMP_HT_LEN - 1);
    loop {
        let entry = read_u32(OFF_DECOMP_HT + h * 4);
        if entry == 0 {
            return None;
        }
        if (entry >> 14) == cp {
            let len = (((entry >> 12) & 3) + 1) as usize;
            let off = (entry & 0x0FFF) as usize;
            return Some((off, len));
        }
        h = (h + 1) & (DECOMP_HT_LEN - 1);
    }
}

/// Looks up the flattened compatibility (NFKD) decomposition of `cp` for code points whose
/// compatibility decomposition differs from their canonical decomposition.
/// Returns `(pool_offset, len, first_cp)`.
#[inline(always)]
fn compat_table(cp: u32) -> Option<(usize, usize, u32)> {
    let mut h = (cp.wrapping_mul(0x9E37_79B1) >> 19) as usize & (COMPAT_HT_LEN - 1);
    loop {
        let entry = read_u32(OFF_COMPAT_HT + h * 4);
        if entry == 0 {
            return None;
        }
        if (entry >> 13) == cp {
            let off = (entry & 0x1FFF) as usize;
            let first = read_u32(OFF_COMPAT_POOL + off * 4);
            let len = (first >> 24) as usize;
            return Some((off, len, first & 0x00FF_FFFF));
        }
        h = (h + 1) & (COMPAT_HT_LEN - 1);
    }
}

/// Decodes one valid UTF-8 code point starting at `bytes[i]`, returning `(cp, next_i)`.
#[inline(always)]
fn decode_utf8(bytes: &[u8], i: usize) -> (u32, usize) {
    // SAFETY: `bytes` is valid UTF-8 and `i < bytes.len()` is a UTF-8 char boundary.
    unsafe {
        let b0 = *bytes.get_unchecked(i);
        if b0 < 0x80 {
            (b0 as u32, i + 1)
        } else if b0 < 0xE0 {
            let b1 = *bytes.get_unchecked(i + 1);
            ((((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32), i + 2)
        } else if b0 < 0xF0 {
            let b1 = *bytes.get_unchecked(i + 1);
            let b2 = *bytes.get_unchecked(i + 2);
            (
                (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32),
                i + 3,
            )
        } else {
            let b1 = *bytes.get_unchecked(i + 1);
            let b2 = *bytes.get_unchecked(i + 2);
            let b3 = *bytes.get_unchecked(i + 3);
            (
                (((b0 & 0x07) as u32) << 18)
                    | (((b1 & 0x3F) as u32) << 12)
                    | (((b2 & 0x3F) as u32) << 6)
                    | ((b3 & 0x3F) as u32),
                i + 4,
            )
        }
    }
}

/// Returns the byte offset of the UTF-8 character immediately preceding `pos` (`pos > 0`).
#[inline(always)]
fn prev_char_boundary(bytes: &[u8], pos: usize) -> usize {
    let mut p = pos - 1;
    // SAFETY: `bytes` is valid UTF-8 and `pos > 0`, so a lead byte exists within 1..=4 bytes.
    unsafe {
        while (*bytes.get_unchecked(p) & 0xC0) == 0x80 {
            p -= 1;
        }
    }
    p
}

/// Inline zero-copy verifier for a non-calm span starting at non-calm code point `c` (at `pos`,
/// ending at `next_pos`, with property id `id > max_calm`).
///
/// Returns `(span_start, span_end, already_normalized)`.
#[inline(always)]
fn verify_span<const COMPAT: bool>(
    bytes: &[u8],
    pos: usize,
    c: u32,
    id: u8,
    next_pos: usize,
) -> (usize, usize, bool) {
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let decomp_mask = if COMPAT { FLAG_DECOMP | FLAG_COMPAT_DECOMP } else { FLAG_DECOMP };

    let mut ok = true;
    let (span_start, mut starter, mut starter_can_compose): (usize, u32, bool) = if pos > 0 {
        let prev = prev_char_boundary(bytes, pos);
        let (sc, _) = decode_utf8(bytes, prev);
        let sid = prop_id(sc);
        // `sc` is calm (`sid <= max_calm`): bit 1 (`2`) = `has_canon_decomp`, bit 0 (`1`) = `compose_first`.
        if (sid & 2) != 0 {
            ok = false;
        }
        (prev, sc, (sid & 1) != 0)
    } else {
        (0, u32::MAX, false)
    };

    let mut prev_ccc = 0u8;
    let mut cur_c = c;
    let mut cur_id = id;
    let mut cur_end = next_pos;

    loop {
        if ok {
            let (ccc, flags) = prop_meta(cur_id);
            let qc = flags & 3;
            if qc == QC_NO || (flags & decomp_mask) != 0 {
                ok = false;
            } else if ccc == 0 {
                // `cur_c` is a starter with `QC == Maybe` and no decomposition.
                if prev_ccc == 0 && starter_can_compose && compose_pair(starter, cur_c).is_some() {
                    ok = false;
                }
                starter = cur_c;
                starter_can_compose = (flags & FLAG_COMPOSE_FIRST) != 0;
                prev_ccc = 0;
            } else {
                // Non-starter (`ccc > 0`).
                if prev_ccc > ccc {
                    ok = false;
                } else {
                    if qc == QC_MAYBE && (prev_ccc == 0 || prev_ccc < ccc) && starter_can_compose {
                        if compose_pair(starter, cur_c).is_some() {
                            ok = false;
                        }
                    }
                    prev_ccc = ccc;
                }
            }
        }

        if cur_end >= bytes.len() {
            return (span_start, cur_end, ok);
        }
        let (nc, nend) = decode_utf8(bytes, cur_end);
        let nid = prop_id(nc);
        if nid <= max_calm {
            // Hard NFC/NFKC boundary: `nc` is calm.
            return (span_start, cur_end, ok);
        }
        cur_c = nc;
        cur_id = nid;
        cur_end = nend;
    }
}

/// Fast-path verifier for an isolated single non-calm char `c` at `pos..next_pos` whose successor
/// at `next_pos` is ALREADY proven calm by the SIMD `hit` mask.
/// Returns `Ok(())` if the span `[prev..next_pos]` is guaranteed already normalized, or
/// `Err((span_start, composed))` where `composed = Some(cp)` means `[prev..next_pos]` normalizes
/// directly to the single code point `cp` without needing full decomposition/sorting.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn verify_isolated<const COMPAT: bool>(
    bytes: &[u8],
    pos: usize,
    c: u32,
    id: u8,
) -> Result<(), (usize, Option<u32>)> {
    let (_, flags) = prop_meta(id);
    let check_mask = if COMPAT {
        3 | FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        3 | FLAG_DECOMP
    };
    let masked = flags & check_mask;
    if masked == 0 {
        if pos == 0 {
            return Ok(());
        }
        let prev = prev_char_boundary(bytes, pos);
        let (sc, _) = decode_utf8(bytes, prev);
        if (prop_id(sc) & 2) == 0 {
            return Ok(());
        }
        return Err((prev, None));
    }
    if masked == QC_MAYBE {
        if pos == 0 {
            return Ok(());
        }
        let prev = prev_char_boundary(bytes, pos);
        let (sc, _) = decode_utf8(bytes, prev);
        let sid = prop_id(sc);
        if (sid & 2) == 0 {
            if (sid & 1) == 0 {
                return Ok(());
            }
            return match compose_pair(sc, c) {
                None => Ok(()),
                Some(comp) => Err((prev, Some(comp))),
            };
        }
        return Err((prev, None));
    }
    Err((if pos > 0 { prev_char_boundary(bytes, pos) } else { 0 }, None))
}

/// Stack-backed uninitialized buffer for normalizing spans without 512-byte stack zeroing.
struct SpanBuf {
    stack: [MaybeUninit<(u32, u8)>; 64],
    heap: Vec<(u32, u8)>,
    len: usize,
}

impl SpanBuf {
    #[inline(always)]
    fn new() -> Self {
        Self {
            stack: [MaybeUninit::uninit(); 64],
            heap: Vec::new(),
            len: 0,
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.len = 0;
        if !self.heap.is_empty() {
            self.heap.clear();
        }
    }

    #[inline(always)]
    fn push(&mut self, item: (u32, u8)) {
        if self.heap.is_empty() {
            if self.len < 64 {
                self.stack[self.len].write(item);
                self.len += 1;
            } else {
                self.heap.reserve(128);
                // SAFETY: all 64 slots in `self.stack` were initialized before reaching `len == 64`.
                for slot in &self.stack {
                    self.heap.push(unsafe { slot.assume_init() });
                }
                self.heap.push(item);
                self.len += 1;
            }
        } else {
            self.heap.push(item);
            self.len += 1;
        }
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [(u32, u8)] {
        if self.heap.is_empty() {
            // SAFETY: `0..self.len` have all been initialized by `push`.
            unsafe { core::slice::from_raw_parts_mut(self.stack.as_mut_ptr() as *mut (u32, u8), self.len) }
        } else {
            &mut self.heap[..self.len]
        }
    }
}

/// Decomposes (canonically if `!COMPAT`, compatibly if `COMPAT`), canonically orders, and
/// canonically composes `&bytes[span_start..span_end]` into `buf`, returning the number of
/// composed scalar values in `buf.as_mut_slice()[..out_len]`.
#[inline(always)]
fn normalize_span_into<const COMPAT: bool>(
    bytes: &[u8],
    span_start: usize,
    span_end: usize,
    buf: &mut SpanBuf,
) -> usize {
    buf.clear();
    // 1. Canonical (NFD) or Compatibility (NFKD) decomposition.
    let mut i = span_start;
    let mut prev_ccc = 0u8;
    let mut needs_sort = false;
    while i < span_end {
        let (c, next_i) = decode_utf8(bytes, i);
        i = next_i;
        let id = prop_id(c);
        let (ccc, flags) = prop_meta(id);
        if COMPAT && (flags & FLAG_COMPAT_DECOMP) != 0 {
            if let Some((off, len, first)) = compat_table(c) {
                let fccc = prop_meta(prop_id(first)).0;
                if fccc != 0 && prev_ccc > fccc {
                    needs_sort = true;
                }
                prev_ccc = fccc;
                buf.push((first, fccc));
                for k in 1..len {
                    let dc = read_u32(OFF_COMPAT_POOL + (off + k) * 4);
                    let dccc = prop_meta(prop_id(dc)).0;
                    if dccc != 0 && prev_ccc > dccc {
                        needs_sort = true;
                    }
                    prev_ccc = dccc;
                    buf.push((dc, dccc));
                }
                continue;
            }
        }
        if (flags & FLAG_DECOMP) != 0 {
            let s_idx = c.wrapping_sub(S_BASE);
            if s_idx < S_COUNT {
                let l = L_BASE + s_idx / N_COUNT;
                let v = V_BASE + (s_idx % N_COUNT) / T_COUNT;
                let t = s_idx % T_COUNT;
                buf.push((l, 0));
                buf.push((v, 0));
                if t != 0 {
                    buf.push((T_BASE + t, 0));
                }
                prev_ccc = 0;
            } else if let Some((off, len)) = decomp_table(c) {
                for k in 0..len {
                    let dc = read_u32(OFF_DECOMP_POOL + (off + k) * 4);
                    let dccc = prop_meta(prop_id(dc)).0;
                    if dccc != 0 && prev_ccc > dccc {
                        needs_sort = true;
                    }
                    prev_ccc = dccc;
                    buf.push((dc, dccc));
                }
            } else {
                if ccc != 0 && prev_ccc > ccc {
                    needs_sort = true;
                }
                prev_ccc = ccc;
                buf.push((c, ccc));
            }
        } else {
            if ccc != 0 && prev_ccc > ccc {
                needs_sort = true;
            }
            prev_ccc = ccc;
            buf.push((c, ccc));
        }
    }

    let slice = buf.as_mut_slice();
    let n = slice.len();

    // 2. Canonical ordering (stable insertion sort over non-starters).
    if needs_sort {
        let mut k = 1;
        while k < n {
            let cur = slice[k];
            if cur.1 != 0 {
                let mut j = k;
                while j > 0 && slice[j - 1].1 > cur.1 {
                    slice[j] = slice[j - 1];
                    j -= 1;
                }
                slice[j] = cur;
            }
            k += 1;
        }
    }

    // 3. Canonical composition (UAX #15 D117).
    let mut starter_idx: Option<usize> = None;
    let mut last_ccc = 0u8;
    let mut out_len = 0usize;
    for k in 0..n {
        let (ch, ccc) = slice[k];
        if let Some(si) = starter_idx {
            let unblocked = last_ccc == 0 || last_ccc < ccc;
            if unblocked {
                if let Some(composed) = compose_pair(slice[si].0, ch) {
                    slice[si] = (composed, 0);
                    continue;
                }
            }
        }
        if ccc == 0 {
            starter_idx = Some(out_len);
            last_ccc = 0;
        } else {
            last_ccc = ccc;
        }
        slice[out_len] = (ch, ccc);
        out_len += 1;
    }

    out_len
}

#[inline(always)]
fn emit_span_with_buf<const COMPAT: bool>(
    text: &str,
    span_start: usize,
    span_end: usize,
    buf: &mut SpanBuf,
    out: &mut Option<String>,
    written: &mut usize,
) -> bool {
    let bytes = text.as_bytes();
    let out_len = normalize_span_into::<COMPAT>(bytes, span_start, span_end, buf);
    let result = &buf.as_mut_slice()[..out_len];

    if out.is_none() {
        let orig = &bytes[span_start..span_end];
        let mut pos = 0usize;
        let mut same = true;
        let mut enc = [0u8; 4];
        for &(cp, _) in result {
            // SAFETY: every `cp` is a valid Unicode scalar value.
            let ch = unsafe { char::from_u32_unchecked(cp) };
            let s = ch.encode_utf8(&mut enc).as_bytes();
            if pos + s.len() > orig.len() || &orig[pos..pos + s.len()] != s {
                same = false;
                break;
            }
            pos += s.len();
        }
        if same && pos == orig.len() {
            return false;
        }
        let mut s = String::with_capacity(text.len() + 16);
        s.push_str(&text[..span_start]);
        for &(cp, _) in result {
            // SAFETY: every `cp` is a valid Unicode scalar value.
            s.push(unsafe { char::from_u32_unchecked(cp) });
        }
        *out = Some(s);
        *written = span_end;
        true
    } else if let Some(s) = out.as_mut() {
        s.push_str(&text[*written..span_start]);
        for &(cp, _) in result {
            // SAFETY: every `cp` is a valid Unicode scalar value.
            s.push(unsafe { char::from_u32_unchecked(cp) });
        }
        *written = span_end;
        true
    } else {
        unreachable!()
    }
}

/// Fast raw-pointer streaming output wrapper over `&mut Vec<u8>` for dirty-run normalizers:
/// eliminates per-character `Vec::extend_from_slice` length/capacity checks and automatically
/// restores `Vec::len` on `Drop`.
struct DstBuf<'a> {
    v: &'a mut Vec<u8>,
    base: *mut u8,
    dst: *mut u8,
    end: *mut u8,
}

impl<'a> DstBuf<'a> {
    #[inline(always)]
    fn new(v: &'a mut Vec<u8>) -> Self {
        let len = v.len();
        let cap = v.capacity();
        let base = v.as_mut_ptr();
        Self {
            v,
            base,
            dst: unsafe { base.add(len) },
            end: unsafe { base.add(cap) },
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, need: usize) {
        let cur_len = self.dst as usize - self.base as usize;
        // SAFETY: `cur_len <= self.v.capacity()` and all bytes in `0..cur_len` are initialized UTF-8.
        unsafe {
            self.v.set_len(cur_len);
        }
        self.v.reserve(need + 64);
        let cap = self.v.capacity();
        let base = self.v.as_mut_ptr();
        self.base = base;
        self.dst = unsafe { base.add(cur_len) };
        self.end = unsafe { base.add(cap) };
    }

    #[inline(always)]
    fn ensure(&mut self, need: usize) {
        if (self.end as usize - self.dst as usize) < need {
            self.grow(need);
        }
    }

    #[inline(always)]
    fn push_slice(&mut self, src: &[u8]) {
        let n = src.len();
        if n == 0 {
            return;
        }
        self.ensure(n + 16);
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), self.dst, n);
            self.dst = self.dst.add(n);
        }
    }

    #[inline(always)]
    fn push_u8(&mut self, b: u8) {
        self.ensure(16);
        unsafe {
            *self.dst = b;
            self.dst = self.dst.add(1);
        }
    }

    #[inline(always)]
    fn push_2(&mut self, b0: u8, b1: u8) {
        self.ensure(16);
        unsafe {
            *self.dst = b0;
            *self.dst.add(1) = b1;
            self.dst = self.dst.add(2);
        }
    }

    #[inline(always)]
    fn push_3(&mut self, b0: u8, b1: u8, b2: u8) {
        self.ensure(16);
        unsafe {
            let word = (b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16);
            (self.dst as *mut u32).write_unaligned(word.to_le());
            self.dst = self.dst.add(3);
        }
    }

    #[inline(always)]
    fn push_4(&mut self, b0: u8, b1: u8, b2: u8, b3: u8) {
        self.ensure(16);
        unsafe {
            let word = (b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16) | ((b3 as u32) << 24);
            (self.dst as *mut u32).write_unaligned(word.to_le());
            self.dst = self.dst.add(4);
        }
    }

    #[inline(always)]
    fn push_utf8_3(&mut self, cp: u32) {
        self.push_3(
            (0xE0 | (cp >> 12)) as u8,
            (0x80 | ((cp >> 6) & 63)) as u8,
            (0x80 | (cp & 63)) as u8,
        );
    }

    #[inline(always)]
    fn push_utf8_cp(&mut self, cp: u32) {
        if cp < 0x80 {
            self.push_u8(cp as u8);
        } else if cp < 0x800 {
            self.push_2((0xC0 | (cp >> 6)) as u8, (0x80 | (cp & 63)) as u8);
        } else if cp < 0x10000 {
            self.push_utf8_3(cp);
        } else {
            self.push_4(
                (0xF0 | (cp >> 18)) as u8,
                (0x80 | ((cp >> 12) & 63)) as u8,
                (0x80 | ((cp >> 6) & 63)) as u8,
                (0x80 | (cp & 63)) as u8,
            );
        }
    }

    /// Branchless Hangul `NFC -> NFD` syllable emission via exact reciprocal multiply + single `u64` store.
    #[inline(always)]
    fn push_hangul_nfd(&mut self, s_idx: u32) {
        self.ensure(16);
        let l = (s_idx * 28_534) >> 24;
        let rem = s_idx - l * N_COUNT;
        let vw = (rem * 9_363) >> 18;
        let t = rem - vw * T_COUNT;
        let gt24 = (t >= 25) as u32;
        let t1 = 0x86 + gt24;
        let t2 = if gt24 == 0 { 0xA7 + t } else { (0x80 - 25) + t };
        let word: u64 = 0x00E1_0085_E100_84E1u64
            | (((0x80 + l) as u64) << 16)
            | (((0xA1 + vw) as u64) << 40)
            | ((t1 as u64) << 56);
        unsafe {
            (self.dst as *mut u64).write_unaligned(word.to_le());
            *self.dst.add(8) = t2 as u8;
            self.dst = self.dst.add(6 + if t != 0 { 3 } else { 0 });
        }
    }
}

impl Drop for DstBuf<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        let cur_len = self.dst as usize - self.base as usize;
        unsafe {
            self.v.set_len(cur_len);
        }
    }
}

/// Cold out-of-line dirty-run normalizer for NFC / NFKC:
/// Uses raw-pointer streaming (`DstBuf`), case-symmetric Latin-1 composition, algebraic Hangul
/// `L+V(+T)` streaming, `±1`/`±2` Kana bitmask composition, Cyrillic `й`/`ё` fast path, and 8 B
/// ASCII SWAR until 128 consecutive calm bytes are encountered.
///
/// `TIER` is the caller's dispatch level (`TIER_PORTABLE`, `TIER_AVX2`, `TIER_WIDE`): a Hangul kernel
/// runs only from entry points of its own level, so each level keeps its own (tested) path on any CPU.
#[cold]
#[inline(never)]
fn normalize_dirty_run<const COMPAT: bool, const TIER: u8>(
    text: &str,
    span_start: usize,
    span_end: usize,
    known_comp: Option<u32>,
    out: &mut Option<String>,
    written: &mut usize,
) -> usize {
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let bad_mask = if COMPAT {
        3 | FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        3 | FLAG_DECOMP
    };
    let bytes = text.as_bytes();
    let mut buf = SpanBuf::new();
    if let Some(comp) = known_comp {
        if out.is_none() {
            let mut s = String::with_capacity(bytes.len() + 32);
            s.push_str(&text[..span_start]);
            *out = Some(s);
            *written = span_start;
        }
        let v: &mut Vec<u8> = unsafe { out.as_mut().unwrap().as_mut_vec() };
        let mut dst = DstBuf::new(v);
        if *written < span_start {
            dst.push_slice(&bytes[*written..span_start]);
        }
        dst.push_utf8_cp(comp);
        *written = span_end;
    } else {
        let changed = emit_span_with_buf::<COMPAT>(text, span_start, span_end, &mut buf, out, written);
        if !changed {
            return span_end;
        }
    }

    let len = bytes.len();
    // SAFETY: we only append valid UTF-8 slices from `bytes` and valid UTF-8 encodings of Unicode
    // scalar values, preserving `String`'s UTF-8 invariant on every path.
    let v: &mut Vec<u8> = unsafe { out.as_mut().unwrap().as_mut_vec() };
    let mut dst = DstBuf::new(v);
    let mut i = span_end;
    let mut calm_since = i;

    while i < len {
        if i - calm_since >= 16 {
            return i;
        }
        let b0 = unsafe { *bytes.get_unchecked(i) };

        // 1. Fast ASCII SWAR + case-symmetric Latin-1 (`ascii + CC xx -> C3 b1`) path.
        if b0 < 0x80 {
            if i + 9 <= len
                && (u64::from_le(unsafe { (bytes.as_ptr().add(i) as *const u64).read_unaligned() })
                    & 0x8080_8080_8080_8080)
                    == 0
                && unsafe { *bytes.get_unchecked(i + 8) } < 0x80
            {
                i += 8;
                continue;
            }
            if i + 2 < len
                && unsafe { *bytes.get_unchecked(i + 1) } == 0xCC
                && (i + 3 >= len || unsafe { *bytes.get_unchecked(i + 3) } < 0x80)
            {
                let b2 = unsafe { *bytes.get_unchecked(i + 2) };
                let lat_b1 = compose_latin1_fast(b0, b2);
                if lat_b1 != 0 {
                    if *written < i {
                        dst.push_slice(&bytes[*written..i]);
                    }
                    dst.push_2(0xC3, lat_b1);
                    *written = i + 3;
                    i += 3;
                    calm_since = i;
                    continue;
                }
                let b = 0x0300u32 | (b2 & 0x3F) as u32;
                if let Some(comp) = compose_table(b0 as u32, b) {
                    if *written < i {
                        dst.push_slice(&bytes[*written..i]);
                    }
                    dst.push_utf8_cp(comp);
                    *written = i + 3;
                    i += 3;
                    calm_since = i;
                    continue;
                }
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }

        // 2. Fast Hangul NFD streaming loop: `L (E1 84 80..92) + V (E1 85 A1..B5) [+ T (E1 86/87)]`.
        //    AVX-512 VBMI2 + GFNI kernel streams fixed 48 B blocks of Hangul, ASCII and calm characters;
        //    the AVX2 kernel streams fixed 56 B blocks of the same;
        //    portable fallback uses branchless `T` decode + single `u32` store.
        if b0 == 0xE1 && i + 6 <= len && unsafe { *bytes.get_unchecked(i + 1) } == 0x84 {
            #[cfg(target_arch = "x86_64")]
            if ((TIER == TIER_WIDE && cpu::level() >= cpu::AVX512_VBMI2 && cpu::has_gfni_bmi2())
                || (TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2))
                && i >= 8
                && i + 64 <= len
                && unsafe { *bytes.get_unchecked(i + 2) } <= 0x92
            {
                if *written < i {
                    dst.push_slice(&bytes[*written..i]);
                    *written = i;
                }
                let before = i;
                if TIER == TIER_WIDE {
                    unsafe { wide::stream_hangul_nfc_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
                } else {
                    unsafe { avx2::stream_hangul_nfc_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
                }
                if i > before {
                    *written = i;
                    calm_since = i;
                    continue;
                }
            }
            let mut flushed = false;
            loop {
                if i < len && unsafe { *bytes.get_unchecked(i) } < 0x80 {
                    // Only consume an inline ASCII separator if the very next byte is another
                    // Hangul `L` jamo (`E1 84`), so `verify_span` can never rewind past `*written`.
                    if flushed
                        && i + 2 < len
                        && unsafe { *bytes.get_unchecked(i + 1) == 0xE1 && *bytes.get_unchecked(i + 2) == 0x84 }
                    {
                        dst.push_u8(unsafe { *bytes.get_unchecked(i) });
                        i += 1;
                        *written = i;
                        continue;
                    }
                    break;
                }
                if i + 6 > len
                    || unsafe { *bytes.get_unchecked(i) != 0xE1 || *bytes.get_unchecked(i + 1) != 0x84 }
                {
                    break;
                }
                let b2 = unsafe { *bytes.get_unchecked(i + 2) };
                if b2 > 0x92
                    || unsafe { *bytes.get_unchecked(i + 3) != 0xE1 || *bytes.get_unchecked(i + 4) != 0x85 }
                {
                    break;
                }
                let v2 = unsafe { *bytes.get_unchecked(i + 5) };
                if v2.wrapping_sub(0xA1) > 20 {
                    break;
                }
                let l_idx = (b2 - 0x80) as u32;
                let v_idx = (v2 - 0xA1) as u32;
                let mut cp = S_BASE + (l_idx * V_COUNT + v_idx) * T_COUNT;
                // Branchless trailing `T` (`E1 86 A8..BF` or `E1 87 80..82`) eliminates the 40/60 mispredict!
                let next = if i + 9 <= len {
                    let t0 = unsafe { *bytes.get_unchecked(i + 6) };
                    let t1 = unsafe { *bytes.get_unchecked(i + 7) };
                    let t2 = unsafe { *bytes.get_unchecked(i + 8) };
                    let is_e1 = t0 == 0xE1;
                    let is_t6 = (is_e1 & (t1 == 0x86) & (t2 >= 0xA8)) as u32;
                    let is_t7 = (is_e1 & (t1 == 0x87) & (t2 <= 0x82)) as u32;
                    let t_idx = is_t6 * t2.wrapping_sub(0xA7) as u32
                        + is_t7 * (t2.wrapping_sub(0x80) as u32 + 25);
                    cp += t_idx;
                    i + 6 + ((is_t6 | is_t7) as usize) * 3
                } else {
                    i + 6
                };
                let boundary = if next + 2 < len {
                    let nb = unsafe { *bytes.get_unchecked(next) };
                    let fast_ok = (nb < 0x80)
                        | ((nb == 0xE1)
                            & (unsafe { *bytes.get_unchecked(next + 1) } == 0x84)
                            & (unsafe { *bytes.get_unchecked(next + 2) } <= 0x92));
                    if fast_ok {
                        true
                    } else {
                        let (nc, _) = decode_utf8(bytes, next);
                        prop_id(nc) <= max_calm
                    }
                } else if next >= len || unsafe { *bytes.get_unchecked(next) } < 0x80 {
                    true
                } else {
                    let (nc, _) = decode_utf8(bytes, next);
                    prop_id(nc) <= max_calm
                };
                if !boundary {
                    break;
                }
                if !flushed {
                    if *written < i {
                        dst.push_slice(&bytes[*written..i]);
                    }
                    flushed = true;
                }
                dst.push_utf8_3(cp);
                i = next;
                *written = i;
                calm_since = i;
            }
            if flushed {
                continue;
            }
        }

        // 3. Fast Japanese Kana `±1`/`±2` bitmask composition (`E3 xx yy` + `E3 82 99/9A`, zero hash lookup!).
        if b0 == 0xE3 && i + 6 <= len && unsafe { *bytes.get_unchecked(i + 3) == 0xE3 && *bytes.get_unchecked(i + 4) == 0x82 } {
            let b5 = unsafe { *bytes.get_unchecked(i + 5) };
            if b5 == 0x99 || b5 == 0x9A {
                let a = 0x3000u32
                    | (((unsafe { *bytes.get_unchecked(i + 1) } & 0x3F) as u32) << 6)
                    | (unsafe { *bytes.get_unchecked(i + 2) } & 0x3F) as u32;
                let h = if a.wrapping_sub(0x3040) < 64 {
                    a - 0x3040
                } else if a.wrapping_sub(0x30A0) < 64 {
                    a - 0x30A0
                } else {
                    64
                };
                let comp = if h < 64 {
                    if b5 == 0x99 && (((KANA_DAKUTEN_64 >> 1) >> h) & 1) != 0 {
                        a + 1
                    } else if b5 == 0x9A && (((KANA_HANDAKUTEN_64 >> 2) >> h) & 1) != 0 {
                        a + 2
                    } else {
                        0
                    }
                } else {
                    0
                };
                if comp != 0 {
                    let next = i + 6;
                    let boundary = if next >= len || unsafe { *bytes.get_unchecked(next) } < 0x80 {
                        true
                    } else if unsafe { *bytes.get_unchecked(next) }.wrapping_sub(0xE4) <= 5 {
                        true
                    } else if !COMPAT && unsafe { *bytes.get_unchecked(next) } == 0xE3 && next + 2 < len {
                        let n1 = unsafe { *bytes.get_unchecked(next + 1) };
                        (n1 != 0x80 && n1 != 0x82)
                            || (n1 == 0x82
                                && unsafe { *bytes.get_unchecked(next + 2) != 0x99 && *bytes.get_unchecked(next + 2) != 0x9A })
                    } else {
                        let (nc, _) = decode_utf8(bytes, next);
                        prop_id(nc) <= max_calm
                    };
                    if boundary {
                        if *written < i {
                            dst.push_slice(&bytes[*written..i]);
                        }
                        dst.push_utf8_3(comp);
                        *written = next;
                        i = next;
                        calm_since = i;
                        continue;
                    }
                } else if prop_id(a) == 1 {
                    // Rare Kana composition (`う+3099 -> ゔ`, `ウ+3099 -> ヴ`, etc.) via `compose_table`.
                    let next = i + 6;
                    let boundary = next >= len
                        || unsafe { *bytes.get_unchecked(next) } < 0x80
                        || unsafe { *bytes.get_unchecked(next) }.wrapping_sub(0xE4) <= 5;
                    if boundary {
                        let b = 0x3099u32 + (b5 - 0x99) as u32;
                        if let Some(c_tbl) = compose_table(a, b) {
                            if *written < i {
                                dst.push_slice(&bytes[*written..i]);
                            }
                            dst.push_utf8_3(c_tbl);
                            *written = next;
                            i = next;
                            calm_since = i;
                            continue;
                        }
                    }
                }
            }
        }

        // 4. Fast Cyrillic `и/И + CC 86 -> й/Й` and `е/Е + CC 88 -> ё/Ё` (zero hash lookup!).
        if b0 == 0xD0 && i + 4 <= len && unsafe { *bytes.get_unchecked(i + 2) } == 0xCC {
            let b1 = unsafe { *bytes.get_unchecked(i + 1) };
            let b3 = unsafe { *bytes.get_unchecked(i + 3) };
            let next = i + 4;
            let next_ok = next >= len
                || unsafe { *bytes.get_unchecked(next) } < 0x80
                || (unsafe { *bytes.get_unchecked(next) } & 0xFE) == 0xD0;
            if next_ok {
                if (b1 & !0x20) == 0x98 && b3 == 0x86 {
                    if *written < i {
                        dst.push_slice(&bytes[*written..i]);
                    }
                    dst.push_2(0xD0, b1 + 1);
                    *written = next;
                    i = next;
                    calm_since = i;
                    continue;
                }
                if (b1 & !0x20) == 0x95 && b3 == 0x88 {
                    if *written < i {
                        dst.push_slice(&bytes[*written..i]);
                    }
                    if b1 == 0x95 {
                        dst.push_2(0xD0, 0x81);
                    } else {
                        dst.push_2(0xD1, 0x91);
                    }
                    *written = next;
                    i = next;
                    calm_since = i;
                    continue;
                }
            }
        }

        let stage2_hit = if COMPAT {
            portable::is_nfkc_stage2_hit(bytes, i, b0)
        } else {
            portable::is_stage2_hit(bytes, i, b0)
        };
        if !stage2_hit {
            i += portable::utf8_char_len(b0);
            continue;
        }

        let (c, next_i) = decode_utf8(bytes, i);
        let id = prop_id(c);
        if id <= max_calm {
            i = next_i;
            continue;
        }

        // Fast 2-char NFD composition: `prev` has `!canon_d + compose_first`,
        // `c` has `qc == Maybe && !decomp`, and `next_i` is calm (or EOF).
        let (_, flags) = prop_meta(id);
        let next_calm = next_i >= len
            || unsafe { *bytes.get_unchecked(next_i) } < 0x80
            || {
                let (nc, _) = decode_utf8(bytes, next_i);
                prop_id(nc) <= max_calm
            };
        if next_calm && (flags & bad_mask) == QC_MAYBE && i > *written {
            let prev = prev_char_boundary(bytes, i);
            let (sc, _) = decode_utf8(bytes, prev);
            let sid = prop_id(sc);
            if (sid & 2) == 0 {
                if (sid & 1) == 0 {
                    i = next_i;
                    continue;
                }
                if let Some(comp) = compose_pair(sc, c) {
                    if *written < prev {
                        dst.push_slice(&bytes[*written..prev]);
                    }
                    dst.push_utf8_cp(comp);
                    *written = next_i;
                    i = next_i;
                    calm_since = i;
                    continue;
                } else {
                    i = next_i;
                    continue;
                }
            }
        }

        let (st, en, already_norm) = verify_span::<COMPAT>(bytes, i, c, id, next_i);
        if !already_norm {
            let out_len = normalize_span_into::<COMPAT>(bytes, st, en, &mut buf);
            let result = &buf.as_mut_slice()[..out_len];
            if *written < st {
                dst.push_slice(&bytes[*written..st]);
            }
            for &(cp, _) in result {
                dst.push_utf8_cp(cp);
            }
            *written = en;
            calm_since = en;
        }
        i = en;
    }

    len
}

/// Cold path for `is_nfc`/`is_nfkc`: returns `true` iff `&bytes[span_start..span_end]` is already normalized.
#[cold]
#[inline(never)]
fn span_is_nfc_exact<const COMPAT: bool>(bytes: &[u8], span_start: usize, span_end: usize) -> bool {
    let mut buf = SpanBuf::new();
    let out_len = normalize_span_into::<COMPAT>(bytes, span_start, span_end, &mut buf);
    let result = &buf.as_mut_slice()[..out_len];
    let orig = &bytes[span_start..span_end];
    let mut pos = 0usize;
    let mut enc = [0u8; 4];
    for &(cp, _) in result {
        // SAFETY: every `cp` is a valid Unicode scalar value.
        let ch = unsafe { char::from_u32_unchecked(cp) };
        let s = ch.encode_utf8(&mut enc).as_bytes();
        if pos + s.len() > orig.len() || &orig[pos..pos + s.len()] != s {
            return false;
        }
        pos += s.len();
    }
    pos == orig.len()
}

/// Returns `true` iff code point with `id` is NFD-calm (`ccc == 0 && !has_decomp`).
/// Every NFD-calm code point is a hard NFD boundary both before AND after itself.
#[inline(always)]
fn is_nfd_calm(id: u8) -> bool {
    if id <= 7 {
        return (id & 2) == 0;
    }
    let (ccc, flags) = prop_meta(id);
    ccc == 0 && (flags & FLAG_DECOMP) == 0
}

/// Returns `true` iff code point with `id` is NFKD-calm (`ccc == 0 && !has_decomp && !has_compat_decomp`).
#[inline(always)]
fn is_nfkd_calm(id: u8) -> bool {
    if id <= 7 {
        return id <= 1;
    }
    let (ccc, flags) = prop_meta(id);
    ccc == 0 && (flags & (FLAG_DECOMP | FLAG_COMPAT_DECOMP)) == 0
}

/// Zero-copy verifier for a non-NFD/NFKD-calm span starting at `pos` (`c` with `id`, ending at `next_pos`).
/// Unlike NFC/NFKC, NFD/NFKD never rewinds: everything before `pos` is calm.
/// Returns `(span_end, already_normalized)`.
#[inline(always)]
fn verify_nfd_span<const COMPAT: bool>(bytes: &[u8], id: u8, next_pos: usize) -> (usize, bool) {
    let decomp_mask = if COMPAT { FLAG_DECOMP | FLAG_COMPAT_DECOMP } else { FLAG_DECOMP };
    let mut ok = true;
    let mut prev_ccc = 0u8;
    let mut cur_id = id;
    let mut cur_end = next_pos;

    loop {
        if ok {
            let (ccc, flags) = prop_meta(cur_id);
            if (flags & decomp_mask) != 0 || prev_ccc > ccc {
                ok = false;
            } else {
                prev_ccc = ccc;
            }
        }
        if cur_end >= bytes.len() {
            return (cur_end, ok);
        }
        let (nc, nend) = decode_utf8(bytes, cur_end);
        let nid = prop_id(nc);
        let calm = if COMPAT { is_nfkd_calm(nid) } else { is_nfd_calm(nid) };
        if calm {
            return (cur_end, ok);
        }
        cur_id = nid;
        cur_end = nend;
    }
}

/// Decomposes and canonically orders `&bytes[span_start..span_end]` into `buf` (NFD/NFKD, no composition).
#[inline(always)]
fn normalize_nfd_span_into<const COMPAT: bool>(
    bytes: &[u8],
    span_start: usize,
    span_end: usize,
    buf: &mut SpanBuf,
) -> usize {
    buf.clear();
    let mut i = span_start;
    let mut prev_ccc = 0u8;
    let mut needs_sort = false;
    while i < span_end {
        let (c, next_i) = decode_utf8(bytes, i);
        i = next_i;
        let id = prop_id(c);
        let (ccc, flags) = prop_meta(id);
        if COMPAT && (flags & FLAG_COMPAT_DECOMP) != 0 {
            if let Some((off, len, first)) = compat_table(c) {
                let fccc = prop_meta(prop_id(first)).0;
                if fccc != 0 && prev_ccc > fccc {
                    needs_sort = true;
                }
                prev_ccc = fccc;
                buf.push((first, fccc));
                for k in 1..len {
                    let dc = read_u32(OFF_COMPAT_POOL + (off + k) * 4);
                    let dccc = prop_meta(prop_id(dc)).0;
                    if dccc != 0 && prev_ccc > dccc {
                        needs_sort = true;
                    }
                    prev_ccc = dccc;
                    buf.push((dc, dccc));
                }
                continue;
            }
        }
        if (flags & FLAG_DECOMP) != 0 {
            let s_idx = c.wrapping_sub(S_BASE);
            if s_idx < S_COUNT {
                let l = L_BASE + s_idx / N_COUNT;
                let v = V_BASE + (s_idx % N_COUNT) / T_COUNT;
                let t = s_idx % T_COUNT;
                buf.push((l, 0));
                buf.push((v, 0));
                if t != 0 {
                    buf.push((T_BASE + t, 0));
                }
                prev_ccc = 0;
            } else if let Some((off, len)) = decomp_table(c) {
                for k in 0..len {
                    let dc = read_u32(OFF_DECOMP_POOL + (off + k) * 4);
                    let dccc = prop_meta(prop_id(dc)).0;
                    if dccc != 0 && prev_ccc > dccc {
                        needs_sort = true;
                    }
                    prev_ccc = dccc;
                    buf.push((dc, dccc));
                }
            } else {
                if ccc != 0 && prev_ccc > ccc {
                    needs_sort = true;
                }
                prev_ccc = ccc;
                buf.push((c, ccc));
            }
        } else {
            if ccc != 0 && prev_ccc > ccc {
                needs_sort = true;
            }
            prev_ccc = ccc;
            buf.push((c, ccc));
        }
    }

    let slice = buf.as_mut_slice();
    let n = slice.len();
    if needs_sort {
        let mut k = 1;
        while k < n {
            let cur = slice[k];
            if cur.1 != 0 {
                let mut j = k;
                while j > 0 && slice[j - 1].1 > cur.1 {
                    slice[j] = slice[j - 1];
                    j -= 1;
                }
                slice[j] = cur;
            }
            k += 1;
        }
    }
    n
}

#[inline(always)]
fn push_decomp_cp_dst<const COMPAT: bool>(dst: &mut DstBuf<'_>, c: u32) {
    if c.wrapping_sub(0xC0) < 64 {
        let b1 = 0x80 + (c - 0xC0) as u8;
        let idx = (b1 & 31) as usize;
        let mark = LATIN1_MARK[idx];
        if mark != 0 && b1 != 0x9F {
            dst.push_3(LATIN1_BASE[idx] | (b1 & 0x20), 0xCC, mark);
            return;
        }
    }
    let s_idx = c.wrapping_sub(S_BASE);
    if s_idx < S_COUNT {
        dst.push_hangul_nfd(s_idx);
        return;
    }
    if c.wrapping_sub(0x3040) < 0xA0 {
        let h = if c < 0x3080 {
            c - 0x3040
        } else if c >= 0x30A0 {
            c - 0x30A0
        } else {
            64
        };
        if h < 64 {
            if ((KANA_DAKUTEN_64 >> h) & 1) != 0 {
                dst.push_utf8_3(c - 1);
                dst.push_3(0xE3, 0x82, 0x99);
                return;
            }
            if ((KANA_HANDAKUTEN_64 >> h) & 1) != 0 {
                dst.push_utf8_3(c - 2);
                dst.push_3(0xE3, 0x82, 0x9A);
                return;
            }
        }
    }
    if COMPAT {
        if let Some((off, len, first)) = compat_table(c) {
            dst.push_utf8_cp(first);
            for k in 1..len {
                dst.push_utf8_cp(read_u32(OFF_COMPAT_POOL + (off + k) * 4));
            }
            return;
        }
    }
    if let Some((off, len)) = decomp_table(c) {
        for k in 0..len {
            dst.push_utf8_cp(read_u32(OFF_DECOMP_POOL + (off + k) * 4));
        }
    } else {
        dst.push_utf8_cp(c);
    }
}

/// Fast compile-time-proven hard left boundary check for NFD & NFKD:
/// returns `true` if `bytes[next]` (or EOF) is guaranteed to have `ccc == 0` AND its decomposition
/// (if any, canonical or compatibility) starts with `ccc == 0`.
#[inline(always)]
fn is_hard_nfd_boundary(bytes: &[u8], next: usize) -> bool {
    let len = bytes.len();
    if next >= len {
        return true;
    }
    let nb = unsafe { *bytes.get_unchecked(next) };
    if nb < 0x80 {
        return true;
    }
    if nb.wrapping_sub(0xC3) <= 2
        || (nb & 0xFE) == 0xD0
        || nb.wrapping_sub(0xE4) <= 5
        || nb == 0xEB
        || nb == 0xEC
    {
        return true;
    }
    if nb == 0xE3 && next + 2 < len {
        let n1 = unsafe { *bytes.get_unchecked(next + 1) };
        let n2 = unsafe { *bytes.get_unchecked(next + 2) };
        return !(n1 == 0x80 && n2.wrapping_sub(0xAA) <= 5)
            && !(n1 == 0x82 && (n2 == 0x99 || n2 == 0x9A));
    }
    false
}

/// Cold out-of-line dirty-run normalizer for NFD / NFKD:
/// Uses raw-pointer streaming (`DstBuf`), 8 B ASCII SWAR, case-symmetric 32-entry Latin-1 LUT,
/// branchless reciprocal-multiply Hangul streaming, `±1`/`±2` Kana bitmask algebra, Cyrillic `й`/`ё`
/// fast path, and the NFD starter-boundary theorem until 128 consecutive calm bytes are seen.
///
/// `TIER` is the caller's dispatch level (`TIER_PORTABLE`, `TIER_AVX2`, `TIER_WIDE`): a Hangul kernel
/// runs only from entry points of its own level, so each level keeps its own (tested) path on any CPU.
#[cold]
#[inline(never)]
fn normalize_nfd_dirty_run<const COMPAT: bool, const TIER: u8>(
    text: &str,
    span_start: usize,
    span_end: usize,
    out: &mut Option<String>,
    written: &mut usize,
) -> usize {
    let decomp_mask = if COMPAT { FLAG_DECOMP | FLAG_COMPAT_DECOMP } else { FLAG_DECOMP };
    let bytes = text.as_bytes();
    let len = bytes.len();
    let (c0, next0) = decode_utf8(bytes, span_start);
    if out.is_none() {
        let extra = if c0.wrapping_sub(S_BASE) < S_COUNT {
            len + 64 // Hangul NFC -> NFD expands 3B -> 6..9B (~2.1x)
        } else {
            len / 4 + 32
        };
        let mut s = String::with_capacity(len + extra);
        s.push_str(&text[..span_start]);
        *out = Some(s);
        *written = span_start;
    }
    // SAFETY: we only append valid UTF-8 slices and valid UTF-8 encodings of Unicode scalar values.
    let v: &mut Vec<u8> = unsafe { out.as_mut().unwrap().as_mut_vec() };
    let mut dst = DstBuf::new(v);
    let mut buf = SpanBuf::new();

    // Emit initial dirty span `[span_start..span_end]`.
    if *written < span_start {
        dst.push_slice(&bytes[*written..span_start]);
    }
    if next0 == span_end {
        push_decomp_cp_dst::<COMPAT>(&mut dst, c0);
    } else {
        let out_len = normalize_nfd_span_into::<COMPAT>(bytes, span_start, span_end, &mut buf);
        for &(cp, _) in &buf.as_mut_slice()[..out_len] {
            dst.push_utf8_cp(cp);
        }
    }
    *written = span_end;

    let mut i = span_end;
    let mut calm_since = i;
    while i < len {
        if i - calm_since >= 16 {
            return i;
        }
        let b0 = unsafe { *bytes.get_unchecked(i) };

        // 1. Fast 8 B ASCII SWAR skip.
        if b0 < 0x80 {
            if i + 8 <= len
                && (u64::from_le(unsafe { (bytes.as_ptr().add(i) as *const u64).read_unaligned() })
                    & 0x8080_8080_8080_8080)
                    == 0
            {
                i += 8;
                continue;
            }
            i += 1;
            continue;
        }

        // 2. Fast Latin-1 `C3 80..BF` case-symmetric 32-entry LUT (zero hash lookup, single `u32` store!).
        if b0 == 0xC3 {
            let b1 = unsafe { *bytes.get_unchecked(i + 1) };
            let idx = (b1 & 31) as usize;
            let mark = LATIN1_MARK[idx];
            if mark == 0 || b1 == 0x9F {
                i += 2;
                continue;
            }
            if is_hard_nfd_boundary(bytes, i + 2) {
                let base = LATIN1_BASE[idx] | (b1 & 0x20);
                if *written < i {
                    dst.push_slice(&bytes[*written..i]);
                }
                dst.push_3(base, 0xCC, mark);
                *written = i + 2;
                i += 2;
                calm_since = i;
                continue;
            }
        }

        // 3. Fast Hangul NFC -> NFD/NFKD streaming loop (`EA B0..ED 9E`):
        //    AVX-512 VBMI2 + GFNI kernel streams fixed 60 B blocks of Hangul, ASCII and calm characters;
        //    the AVX2 kernel streams 16 B blocks of Hangul and ASCII;
        //    portable fallback uses branchless reciprocal multiply + single `u64` store.
        if b0.wrapping_sub(0xEA) <= 3 && i + 3 <= len {
            #[cfg(target_arch = "x86_64")]
            if (TIER == TIER_WIDE && cpu::level() >= cpu::AVX512_VBMI2 && cpu::has_gfni_bmi2() && i >= 2 && i + 64 <= len)
                || (TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2 && i + 18 <= len)
            {
                let hb1 = unsafe { *bytes.get_unchecked(i + 1) };
                let hb2 = unsafe { *bytes.get_unchecked(i + 2) };
                let cp = (((b0 & 0x0F) as u32) << 12) | (((hb1 & 0x3F) as u32) << 6) | ((hb2 & 0x3F) as u32);
                if cp.wrapping_sub(S_BASE) < S_COUNT {
                    if *written < i {
                        dst.push_slice(&bytes[*written..i]);
                    }
                    let before = i;
                    if TIER == TIER_WIDE {
                        unsafe { wide::stream_hangul_nfd_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
                    } else {
                        unsafe { avx2::stream_hangul_nfd_avx2(bytes, &mut i, &mut dst) };
                    }
                    if i > before {
                        *written = i;
                        calm_since = i;
                        continue;
                    }
                }
            }
            let mut flushed = false;
            loop {
                if i < len && unsafe { *bytes.get_unchecked(i) } < 0x80 {
                    if flushed
                        && i + 1 < len
                        && unsafe { *bytes.get_unchecked(i + 1) }.wrapping_sub(0xEA) <= 3
                    {
                        dst.push_u8(unsafe { *bytes.get_unchecked(i) });
                        i += 1;
                        *written = i;
                        continue;
                    }
                    break;
                }
                if i + 3 > len {
                    break;
                }
                let hb0 = unsafe { *bytes.get_unchecked(i) };
                if hb0.wrapping_sub(0xEA) > 3 {
                    break;
                }
                let hb1 = unsafe { *bytes.get_unchecked(i + 1) };
                let hb2 = unsafe { *bytes.get_unchecked(i + 2) };
                let cp = (((hb0 & 0x0F) as u32) << 12) | (((hb1 & 0x3F) as u32) << 6) | ((hb2 & 0x3F) as u32);
                let s_idx = cp.wrapping_sub(S_BASE);
                if s_idx >= S_COUNT {
                    break;
                }
                if !flushed {
                    if *written < i {
                        dst.push_slice(&bytes[*written..i]);
                    }
                    flushed = true;
                }
                dst.push_hangul_nfd(s_idx);
                i += 3;
                *written = i;
                calm_since = i;
            }
            if flushed {
                continue;
            }
        }

        // 4. Fast Japanese Kana `±1`/`±2` bitmask algebra (`3040..307F` & `30A0..30DF`, zero hash lookup!).
        if b0 == 0xE3 {
            let b1 = unsafe { *bytes.get_unchecked(i + 1) };
            let b2 = unsafe { *bytes.get_unchecked(i + 2) };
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
                    if is_hard_nfd_boundary(bytes, i + 3) {
                        if *written < i {
                            dst.push_slice(&bytes[*written..i]);
                        }
                        dst.push_utf8_3(cp - 1);
                        dst.push_3(0xE3, 0x82, 0x99);
                        *written = i + 3;
                        i += 3;
                        calm_since = i;
                        continue;
                    }
                } else if ((KANA_HANDAKUTEN_64 >> h) & 1) != 0 {
                    if is_hard_nfd_boundary(bytes, i + 3) {
                        if *written < i {
                            dst.push_slice(&bytes[*written..i]);
                        }
                        dst.push_utf8_3(cp - 2);
                        dst.push_3(0xE3, 0x82, 0x9A);
                        *written = i + 3;
                        i += 3;
                        calm_since = i;
                        continue;
                    }
                } else {
                    // Proven calm unvoiced Hiragana/Katakana in both NFD & NFKD!
                    i += 3;
                    continue;
                }
            }
        }

        // 5. Fast CJK `E4..E9` (100% calm in both NFD & NFKD).
        if b0.wrapping_sub(0xE4) <= 5 {
            i += 3;
            continue;
        }

        // 6. Fast Cyrillic `D0/D1` (`й`/`Й`/`ё`/`Ё` + calm letters).
        if b0 == 0xD0 {
            let b1 = unsafe { *bytes.get_unchecked(i + 1) };
            if b1 >= 0x9A && b1 != 0xB9 {
                i += 2;
                continue;
            }
            if (b1 == 0xB9 || b1 == 0x99) && is_hard_nfd_boundary(bytes, i + 2) {
                if *written < i {
                    dst.push_slice(&bytes[*written..i]);
                }
                dst.push_4(0xD0, b1 - 1, 0xCC, 0x86);
                *written = i + 2;
                i += 2;
                calm_since = i;
                continue;
            }
            if b1 == 0x81 && is_hard_nfd_boundary(bytes, i + 2) {
                if *written < i {
                    dst.push_slice(&bytes[*written..i]);
                }
                dst.push_4(0xD0, 0x95, 0xCC, 0x88);
                *written = i + 2;
                i += 2;
                calm_since = i;
                continue;
            }
        } else if b0 == 0xD1 {
            let b1 = unsafe { *bytes.get_unchecked(i + 1) };
            if b1 < 0x90 {
                i += 2;
                continue;
            }
            if b1 == 0x91 && is_hard_nfd_boundary(bytes, i + 2) {
                if *written < i {
                    dst.push_slice(&bytes[*written..i]);
                }
                dst.push_4(0xD0, 0xB5, 0xCC, 0x88);
                *written = i + 2;
                i += 2;
                calm_since = i;
                continue;
            }
        }

        let stage2_hit = if COMPAT {
            portable::is_nfkd_stage2_hit(bytes, i, b0)
        } else {
            portable::is_nfd_stage2_hit(bytes, i, b0)
        };
        if !stage2_hit {
            i += portable::utf8_char_len(b0);
            continue;
        }

        let (c, next_i) = decode_utf8(bytes, i);
        let id = prop_id(c);
        let calm = if COMPAT { is_nfkd_calm(id) } else { is_nfd_calm(id) };
        if calm {
            i = next_i;
            continue;
        }

        // Fast isolated single-char decomposition (`č`, `ř`, `أ`, `Ω`, `ﬁ`, `²`):
        let (_, flags) = prop_meta(id);
        let next_boundary = is_hard_nfd_boundary(bytes, next_i) || {
            let (nc, _) = decode_utf8(bytes, next_i);
            let nid = prop_id(nc);
            if COMPAT { is_nfkd_calm(nid) } else { is_nfd_calm(nid) }
        };
        if next_boundary {
            if (flags & decomp_mask) != 0 {
                if *written < i {
                    dst.push_slice(&bytes[*written..i]);
                }
                push_decomp_cp_dst::<COMPAT>(&mut dst, c);
                *written = next_i;
                calm_since = next_i;
            }
            i = next_i;
            continue;
        }

        let (en, already_norm) = verify_nfd_span::<COMPAT>(bytes, id, next_i);
        if !already_norm {
            let out_len = normalize_nfd_span_into::<COMPAT>(bytes, i, en, &mut buf);
            if *written < i {
                dst.push_slice(&bytes[*written..i]);
            }
            for &(cp, _) in &buf.as_mut_slice()[..out_len] {
                dst.push_utf8_cp(cp);
            }
            *written = en;
            calm_since = en;
        }
        i = en;
    }

    len
}

/// Scalar/SWAR portable engine: handles non-SIMD targets, short strings (`< 34`/`< 66` B),
/// and SIMD tails using pure portable 64-bit SWAR (zero SIMD intrinsics, zero extra tables).
mod portable {
    use super::*;

    const H: u64 = 0x8080_8080_8080_8080;
    const L: u64 = 0x0101_0101_0101_0101;
    const V6: u64 = 0x3F3F_3F3F_3F3F_3F3F;

    #[inline(always)]
    unsafe fn read_u64_le(bytes: &[u8], i: usize) -> u64 {
        u64::from_le(unsafe { (bytes.as_ptr().add(i) as *const u64).read_unaligned() })
    }

    /// Maskless SWAR zero-lane test: bit 7 is 1 iff byte lane == 0 (for all `0..=255`).
    #[inline(always)]
    pub(super) const fn zero_lane(x: u64) -> u64 {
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
    pub(super) const fn hot_stage1_nfc<const COMPAT: bool>(w: u64) -> u64 {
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
    pub(super) const fn hot_stage1_nfd<const COMPAT: bool>(w: u64) -> u64 {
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
    pub(super) fn utf8_char_len(b0: u8) -> usize {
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
    pub(super) fn is_stage2_hit(bytes: &[u8], i: usize, b0: u8) -> bool {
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
    pub(super) fn is_nfkc_stage2_hit(bytes: &[u8], i: usize, b0: u8) -> bool {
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
        let is_single_safe = (b2 == 0x8D && (b1 == 0xA5 || b1 == 0xAF))
            || (b1 == 0xB9 && b2.wrapping_sub(0x88) <= 3);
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
            let e3_hot = (eq_6(v1, 0x00) & in_7(v2, 0x2A, 0x30))
                | (eq_6(v1, 0x02) & in_7(v2, 0x19, 0x1B));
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
            is_e0
                & ((eq_6(v1, 0x24) & ne_6(v2, 0x3C))
                    | (eq_6(v1, 0x25) & ne_6(v2, 0x0D) & !in_7(v2, 0x11, 0x20)))
        } else if SUB == 0xAE {
            is_e0
                & ((eq_6(v1, 0x2E) & ne_6(v2, 0x3E))
                    | (eq_6(v1, 0x2F) & ne_6(v2, 0x0D) & ne_6(v2, 0x17)))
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

    pub(super) fn nfc_from<const COMPAT: bool>(
        text: &str,
        mut i: usize,
        out: &mut Option<String>,
        written: &mut usize,
    ) {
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

    pub(super) fn is_nfc_from<const COMPAT: bool>(text: &str, mut i: usize) -> bool {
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
    pub(super) fn is_nfd_stage2_hit(bytes: &[u8], i: usize, b0: u8) -> bool {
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
    pub(super) fn is_nfkd_stage2_hit(bytes: &[u8], i: usize, b0: u8) -> bool {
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
            is_e0
                & ((eq_6(v1, 0x24) & a4_ok)
                    | (eq_6(v1, 0x25) & ne_6(v2, 0x0D) & !in_7(v2, 0x11, 0x20)))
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
                        if unsafe { *bytes.get_unchecked(pos) } == 0xCC
                            && is_next_nfd_calm::<COMPAT>(bytes, pos + 2)
                        {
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
                    *DATA.0.get_unchecked((if COMPAT { OFF_NFKD_G } else { OFF_NFD_G }) + 0x23)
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
                        if b1 == 0x82
                            && (b2 == 0x99 || b2 == 0x9A)
                            && is_next_nfd_calm::<COMPAT>(bytes, i + 3)
                        {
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

    pub(super) fn nfd_from<const COMPAT: bool>(
        text: &str,
        mut i: usize,
        out: &mut Option<String>,
        written: &mut usize,
    ) {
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

    pub(super) fn is_nfd_from<const COMPAT: bool>(text: &str, mut i: usize) -> bool {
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

    pub(super) fn nfc_into<const COMPAT: bool>(text: &str, dst: &mut String) {
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        let mut written = 0usize;
        nfc_from::<COMPAT>(text, 0, &mut out, &mut written);
        let mut s = out.unwrap();
        s.push_str(&text[written..]);
        *dst = s;
    }

    pub(super) fn nfd_into<const COMPAT: bool>(text: &str, dst: &mut String) {
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        let mut written = 0usize;
        nfd_from::<COMPAT>(text, 0, &mut out, &mut written);
        let mut s = out.unwrap();
        s.push_str(&text[written..]);
        *dst = s;
    }

    pub(super) fn nfc(text: &str) -> Cow<'_, str> {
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

    pub(super) fn is_nfc(text: &str) -> bool {
        is_nfc_from::<false>(text, 0)
    }

    pub(super) fn nfd(text: &str) -> Cow<'_, str> {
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

    pub(super) fn is_nfd(text: &str) -> bool {
        is_nfd_from::<false>(text, 0)
    }

    pub(super) fn nfkc(text: &str) -> Cow<'_, str> {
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

    pub(super) fn is_nfkc(text: &str) -> bool {
        is_nfc_from::<true>(text, 0)
    }

    pub(super) fn nfkd(text: &str) -> Cow<'_, str> {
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

    pub(super) fn is_nfkd(text: &str) -> bool {
        is_nfd_from::<true>(text, 0)
    }
}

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
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hangul_nfc_exit_retract(bytes: &[u8], start_i: usize, mut i: usize, mut d: *mut u8) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    if i > start_i && i < len {
        let is_l_at = |p: usize| -> bool {
            p + 3 <= len
                && unsafe {
                    *ptr.add(p) == 0xE1 && *ptr.add(p + 1) == 0x84 && *ptr.add(p + 2) <= 0x92
                }
        };
        let is_v_at = |p: usize| -> bool {
            p + 3 <= len
                && unsafe {
                    *ptr.add(p) == 0xE1
                        && *ptr.add(p + 1) == 0x85
                        && (*ptr.add(p + 2)).wrapping_sub(0xA1) <= 20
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

#[cfg(target_arch = "x86_64")]
mod wide {
    use core::arch::x86_64::*;
    use super::*;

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
            a[j as usize] = if j >= k { j - k } else { 0 };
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
            let copy = if k < 64 {
                true
            } else {
                ((hot >> (k - 64)) & 1) == 0
            };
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
                    assert!(
                        l == s / N_COUNT && v == (s % N_COUNT) / T_COUNT && t4 == 4 * (s % T_COUNT)
                    );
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
    pub(super) fn stream_hangul_nfd_avx512<const COMPAT: bool>(
        bytes: &[u8],
        idx: &mut usize,
        dst: &mut DstBuf<'_>,
    ) {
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
            let copyable =
                _mm512_test_epi8_mask(_mm512_permutex2var_epi8(copy_lo, b0, copy_hi), c_80) & !ascii;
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
                    | _pdep_u64((k12 >> sh) & 0xF_FFFF, HANGUL_NFD_PDEP) * 6;
                // SAFETY: tables are 64 B; `d` has >= 192 B of capacity, each store writes 64 B and
                // advances by at most 60.
                unsafe {
                    let mut o = _mm512_permutex2var_epi8(
                        p0,
                        _mm512_loadu_si512(HANGUL_NFD_IDX01[seg].as_ptr().cast()),
                        p1,
                    );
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
    pub(super) fn stream_hangul_nfc_avx512<const COMPAT: bool>(
        bytes: &[u8],
        idx: &mut usize,
        dst: &mut DstBuf<'_>,
    ) {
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

            let copyable =
                _mm512_test_epi8_mask(_mm512_permutex2var_epi8(copy_lo, b0, copy_hi), c_80) & !ascii;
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

    /// Branchless Stage-2 128-slot `(lead, mid)` interval check for a single 64-byte chunk.
    /// Returns `(hit_mask, v1, v2)` so the E0 mark filter can reuse `v1, v2` without reloading them.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn stage2_64(
        v0: __m512i,
        p: *const u8,
        e0: __m512i,
        g_vec: __m512i,
        v_lo: __m512i,
        v_hi: __m512i,
        lo_lo: __m512i,
        lo_hi: __m512i,
        len_lo: __m512i,
        len_hi: __m512i,
    ) -> (u64, __m512i, __m512i) {
        // SAFETY: caller guarantees `p + 66 <= bytes.as_ptr() + bytes.len()`.
        let v1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
        let v2 = unsafe { _mm512_loadu_si512(p.add(2).cast()) };
        let long = _mm512_cmpge_epu8_mask(v0, e0);
        let off = _mm512_permutexvar_epi8(v0, g_vec);
        let slot = _mm512_mask_add_epi8(off, long, off, v1);
        let owner = _mm512_permutex2var_epi8(v_lo, slot, v_hi);
        let lo = _mm512_permutex2var_epi8(lo_lo, slot, lo_hi);
        let len = _mm512_permutex2var_epi8(len_lo, slot, len_hi);
        let matched = _mm512_cmpeq_epi8_mask(owner, v0);
        let next = _mm512_mask_mov_epi8(v1, long, v2);
        let diff = _mm512_sub_epi8(next, lo);
        (_mm512_mask_cmple_epu8_mask(matched, diff, len), v1, v2)
    }

    /// SIMD fast-clear for already-NFC `E0` marks (Devanagari virama `094D` & nukta `093C`, Tamil
    /// `0BCD` & `0BBE`, and isolated + 2-mark Thai clusters `0E38..0E3A` + `0E48..0E4B`).
    ///
    /// Reuses already-loaded `(v0, v1, v2)` from `stage2_64` and returns as soon as all `E0` hits
    /// are cleared so each script only runs its own check.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn filter_safe_e0_hits(
        ptr: *const u8,
        base: usize,
        v0: __m512i,
        v1: __m512i,
        v2: __m512i,
        hit: u64,
        prev_raw: u64,
        next_raw: u64,
    ) -> u64 {
        if base < 3 {
            return hit;
        }
        let b = |x: u8| _mm512_set1_epi8(x as i8);
        let e0_hit = _mm512_mask_cmpeq_epi8_mask(hit, v0, b(0xE0));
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
        let ta_mark = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(iso, v1, b(0xAF)), v2, b(0x8D))
            | _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(iso, v1, b(0xAE)), v2, b(0xBE));
        if ta_mark != 0 {
            let prev_ta_ae = _mm512_mask_cmpeq_epi8_mask(prev_e0 & ta_mark, pm2, b(0xAE));
            let prev_ta_inert = prev_ascii
                | _mm512_mask_cmple_epu8_mask(prev_ta_ae, _mm512_sub_epi8(pm1, b(0x95)), b(0xBD - 0x95));
            rem_e0 &= !(ta_mark & prev_ta_inert);
            if rem_e0 == 0 {
                return hit & !e0_hit;
            }
        }

        // 2. Devanagari virama `094D` (`E0 A5 8D`) & nukta `093C` (`E0 A4 BC`) after safe `E0 A4` or ASCII.
        let hi_virama = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(iso & rem_e0, v1, b(0xA5)), v2, b(0x8D));
        let hi_nukta = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(iso & rem_e0, v1, b(0xA4)), v2, b(0xBC));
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
            _mm512_mask_cmpeq_epi8_mask(rem_e0, v1, b(0xB8)),
            _mm512_sub_epi8(v2, b(0xB8)),
            b(2),
        );
        let th_hi = _mm512_mask_cmple_epu8_mask(
            _mm512_mask_cmpeq_epi8_mask(rem_e0, v1, b(0xB9)),
            _mm512_sub_epi8(v2, b(0x88)),
            b(3),
        );
        if (th_lo | th_hi) != 0 {
            let prev_th = prev_ascii
                | _mm512_mask_cmpeq_epi8_mask(prev_e0, _mm512_and_si512(pm2, b(0xFE)), b(0xB8));
            let mut ok_th = (th_lo | th_hi) & iso & prev_th;
            let pair = th_lo & start_ok & prev_th & (th_hi >> 3) & !(hit >> 6) & 0x03FF_FFFF_FFFF_FFFFu64;
            ok_th |= pair | (pair << 3);
            rem_e0 &= !ok_th;
        }

        (hit & !e0_hit) | rem_e0
    }

    /// Scans forward from `*base` through calm 64-byte chunks, keeping all 8 table vectors in ZMM
    /// registers:
    /// - 128 B/iter pure ASCII loop (`ascii`, `en`)
    /// - 128 B/iter Stage-1 calm-lead loop (`latin1`, `ru`, `zh`, Hangul `EB..ED`)
    /// - 128 B/iter branchless Stage-2 loop (`ja`, `ar`, `ko`, `emoji`, `hi`, `th`, `ta`),
    ///   filtering safe `E0` marks in place without spilling or reloading table registers.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn find_next_hit(bytes: &[u8], base: &mut usize, limit: usize) -> u64 {
        // SAFETY: `DATA` is 64-byte aligned and offsets are within `BIN_LEN`.
        let (hot_vec, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi) = unsafe {
            let p = DATA.0.as_ptr();
            (
                _mm512_load_si512(p.add(OFF_HOT_LEAD).cast()),
                _mm512_load_si512(p.add(OFF_G).cast()),
                _mm512_load_si512(p.add(OFF_V).cast()),
                _mm512_load_si512(p.add(OFF_V + 64).cast()),
                _mm512_load_si512(p.add(OFF_LO).cast()),
                _mm512_load_si512(p.add(OFF_LO + 64).cast()),
                _mm512_load_si512(p.add(OFF_LEN).cast()),
                _mm512_load_si512(p.add(OFF_LEN + 64).cast()),
            )
        };
        let c0 = _mm512_set1_epi8(0xC0u8 as i8);
        let e0 = _mm512_set1_epi8(0xE0u8 as i8);
        let ptr = bytes.as_ptr();
        let mut b = *base;
        let mut prev_raw = !0u64;

        while b <= limit {
            if b + 64 <= limit {
                // 1. Sticky 128 B/iter pure ASCII loop.
                let mut v0 = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                let mut v1 = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                if _mm512_movepi8_mask(_mm512_or_si512(v0, v1)) == 0 {
                    prev_raw = 0;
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

                // 2. Reuse already-loaded `(v0, v1)` for Stage 1 (no reload!).
                let l0 = _mm512_cmpge_epu8_mask(v0, c0);
                let l1 = _mm512_cmpge_epu8_mask(v1, c0);
                let h0 = _mm512_maskz_permutexvar_epi8(l0, v0, hot_vec);
                let h1 = _mm512_maskz_permutexvar_epi8(l1, v1, hot_vec);
                if _mm512_movepi8_mask(_mm512_or_si512(h0, h1)) == 0 {
                    prev_raw = 0;
                    b += 128;
                    // Sticky 128 B/iter Stage-1 calm-lead loop (`latin1`, `ru`, `zh`).
                    while b + 64 <= limit {
                        let a = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                        let c = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                        let la = _mm512_cmpge_epu8_mask(a, c0);
                        let lc = _mm512_cmpge_epu8_mask(c, c0);
                        let ha = _mm512_maskz_permutexvar_epi8(la, a, hot_vec);
                        let hc = _mm512_maskz_permutexvar_epi8(lc, c, hot_vec);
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

                // 3. Hot lead present in `(v0, v1)`: run branchless Stage 2 directly on `(v0, v1)`.
                let m0 = _mm512_movepi8_mask(h0);
                let m1 = _mm512_movepi8_mask(h1);
                let (raw0, v0_1, v0_2) = if m0 != 0 {
                    stage2_64(v0, unsafe { ptr.add(b) }, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi)
                } else {
                    (0, v0, v0)
                };
                let (raw1, v1_1, v1_2) = if m1 != 0 {
                    stage2_64(v1, unsafe { ptr.add(b + 64) }, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi)
                } else {
                    (0, v1, v1)
                };
                if raw0 != 0 {
                    let f0 = filter_safe_e0_hits(ptr, b, v0, v0_1, v0_2, raw0, prev_raw, raw1);
                    if f0 != 0 {
                        *base = b;
                        return f0;
                    }
                }
                if raw1 != 0 {
                    let f1 = filter_safe_e0_hits(ptr, b + 64, v1, v1_1, v1_2, raw1, raw0, !0u64);
                    if f1 != 0 {
                        if (f1 & 0x1FFF_FFFF_FFFF_FFFFu64) == 0 && b + 128 <= limit {
                            prev_raw = raw0;
                            b += 64;
                        } else {
                            *base = b + 64;
                            return f1;
                        }
                    } else {
                        prev_raw = raw1;
                        b += 128;
                    }
                } else {
                    prev_raw = 0;
                    b += 128;
                }

                // Stay in the 128 B/iter branchless Stage-2 loop whenever both chunks were hot (or
                // an E0 script chunk cleared via `filter_safe_e0_hits`).
                if (m0 != 0 && m1 != 0) || (raw0 | raw1) != 0 {
                    while b + 64 <= limit {
                        let p0 = unsafe { ptr.add(b) };
                        let p1 = unsafe { ptr.add(b + 64) };
                        let a = unsafe { _mm512_loadu_si512(p0.cast()) };
                        let c = unsafe { _mm512_loadu_si512(p1.cast()) };
                        let (x0, a1, a2) = stage2_64(a, p0, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi);
                        let (x1, c1, c2) = stage2_64(c, p1, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi);
                        if (x0 | x1) == 0 {
                            prev_raw = 0;
                            b += 128;
                            if _mm512_movepi8_mask(_mm512_or_si512(a, c)) == 0 {
                                break;
                            }
                            continue;
                        }
                        if x0 != 0 {
                            let f0 = filter_safe_e0_hits(ptr, b, a, a1, a2, x0, prev_raw, x1);
                            if f0 != 0 {
                                *base = b;
                                return f0;
                            }
                        }
                        if x1 != 0 {
                            let f1 = filter_safe_e0_hits(ptr, b + 64, c, c1, c2, x1, x0, !0u64);
                            if f1 != 0 {
                                if (f1 & 0x1FFF_FFFF_FFFF_FFFFu64) == 0 && b + 128 <= limit {
                                    prev_raw = x0;
                                    b += 64;
                                    continue;
                                }
                                *base = b + 64;
                                return f1;
                            }
                        }
                        prev_raw = x1;
                        b += 128;
                    }
                }
                continue;
            }

            // Final single 64-byte chunk (`b <= limit < b + 64`).
            let p = unsafe { ptr.add(b) };
            let v0 = unsafe { _mm512_loadu_si512(p.cast()) };
            let (hit, v1, v2) = stage2_64(v0, p, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi);
            if hit != 0 {
                let f = filter_safe_e0_hits(ptr, b, v0, v1, v2, hit, prev_raw, !0u64);
                if f != 0 {
                    *base = b;
                    return f;
                }
            }
            prev_raw = hit;
            b += 64;
        }

        *base = b;
        0
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn nfc_opt(text: &str, out: &mut Option<String>) {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut written = 0usize;

        if len < 66 {
            portable::nfc_from::<false>(text, 0, out, &mut written);
            if let Some(s) = out.as_mut() {
                s.push_str(&text[written..]);
            }
            return;
        }

        let limit = len - 66;
        let mut base = 0usize;

        'chunks: loop {
            let mut hit = find_next_hit(bytes, &mut base, limit);
            if hit == 0 {
                break;
            }

            while hit != 0 {
                let tz = hit.trailing_zeros() as usize;
                let pos = base + tz;
                // Inline algebraic fast path once output buffer exists: avoid leaving AVX-512 for
                // isolated Latin-1 (`ascii + CC xx`), Cyrillic (`и/е + CC 86/88`), and Kana (`E3 + E3 82 99/9A`)!
                if let Some(s) = out.as_mut() {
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
                                && (*bytes.get_unchecked(pos + 2) == 0x99
                                    || *bytes.get_unchecked(pos + 2) == 0x9A)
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
                if id <= MAX_NFC_CALM_ID {
                    hit &= hit - 1;
                    continue;
                }
                let next_rel = next_pos - base;
                if next_rel < 64 && ((hit >> next_rel) & 1) == 0 {
                    match verify_isolated::<false>(bytes, pos, c, id) {
                        Ok(()) => {
                            hit &= hit - 1;
                            continue;
                        }
                        Err((span_start, Some(comp))) if out.is_some() && comp.wrapping_sub(S_BASE) >= S_COUNT => {
                            let v = unsafe { out.as_mut().unwrap().as_mut_vec() };
                            if written < span_start {
                                v.extend_from_slice(&bytes[written..span_start]);
                            }
                            let mut enc = [0u8; 4];
                            v.extend_from_slice(
                                unsafe { char::from_u32_unchecked(comp) }.encode_utf8(&mut enc).as_bytes(),
                            );
                            written = next_pos;
                            hit &= hit - 1;
                            continue;
                        }
                        Err((span_start, known_comp)) => {
                            let new_pos =
                                normalize_dirty_run::<false, TIER_WIDE>(text, span_start, next_pos, known_comp, out, &mut written);
                            if new_pos >= base + 64 {
                                base = new_pos;
                                continue 'chunks;
                            }
                            hit &= !0u64 << (new_pos - base);
                            continue;
                        }
                    }
                }
                let (span_start, span_end, already_nfc) = verify_span::<false>(bytes, pos, c, id, next_pos);
                let new_pos = if !already_nfc {
                    normalize_dirty_run::<false, TIER_WIDE>(text, span_start, span_end, None, out, &mut written)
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
            portable::nfc_from::<false>(text, base, out, &mut written);
        }

        if let Some(s) = out.as_mut() {
            s.push_str(&text[written..]);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn nfc(text: &str) -> Cow<'_, str> {
        let mut out: Option<String> = None;
        nfc_opt(text, &mut out);
        match out {
            None => Cow::Borrowed(text),
            Some(s) => Cow::Owned(s),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn nfc_into(text: &str, dst: &mut String) {
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        nfc_opt(text, &mut out);
        *dst = out.unwrap();
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn is_nfc(text: &str) -> bool {
        let bytes = text.as_bytes();
        let len = bytes.len();
        if len < 66 {
            return portable::is_nfc_from::<false>(text, 0);
        }

        let limit = len - 66;
        let mut base = 0usize;

        'chunks: loop {
            let mut hit = find_next_hit(bytes, &mut base, limit);
            if hit == 0 {
                break;
            }

            while hit != 0 {
                let tz = hit.trailing_zeros() as usize;
                let pos = base + tz;
                let (c, next_pos) = decode_utf8(bytes, pos);
                let id = prop_id(c);
                if id <= MAX_NFC_CALM_ID {
                    hit &= hit - 1;
                    continue;
                }
                let next_rel = next_pos - base;
                if next_rel < 64 && ((hit >> next_rel) & 1) == 0 {
                    match verify_isolated::<false>(bytes, pos, c, id) {
                        Ok(()) => {
                            hit &= hit - 1;
                            continue;
                        }
                        Err((span_start, known_comp)) => {
                            if known_comp.is_some() || !span_is_nfc_exact::<false>(bytes, span_start, next_pos) {
                                return false;
                            }
                            hit &= hit - 1;
                            continue;
                        }
                    }
                }
                let (span_start, span_end, already_nfc) = verify_span::<false>(bytes, pos, c, id, next_pos);
                if !already_nfc && !span_is_nfc_exact::<false>(bytes, span_start, span_end) {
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
            return portable::is_nfc_from::<false>(text, base);
        }
        true
    }

    /// Stage-2 NFD check for a single 64-byte chunk: 128-slot table + Hangul range.
    /// Splits `long == 0` (2-byte scripts like `ar`, `ru`, `latin1` skip `v2`, `mask_add`,
    /// `mask_mov`, and Hangul checks) from `long != 0`.
    /// Returns `(raw_hit, table_hit, long, v1, v2)`.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn stage2_nfd_64(
        v0: __m512i,
        p: *const u8,
        e0: __m512i,
        g_vec: __m512i,
        v_lo: __m512i,
        v_hi: __m512i,
        lo_lo: __m512i,
        lo_hi: __m512i,
        len_lo: __m512i,
        len_hi: __m512i,
    ) -> (u64, u64, u64, __m512i, __m512i) {
        let b = |x: u8| _mm512_set1_epi8(x as i8);
        // SAFETY: caller guarantees `p + 66 <= bytes.as_ptr() + bytes.len()`.
        let v1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
        let long = _mm512_cmpge_epu8_mask(v0, e0);
        let off = _mm512_permutexvar_epi8(v0, g_vec);
        if long == 0 {
            let owner = _mm512_permutex2var_epi8(v_lo, off, v_hi);
            let lo = _mm512_permutex2var_epi8(lo_lo, off, lo_hi);
            let len = _mm512_permutex2var_epi8(len_lo, off, len_hi);
            let matched = _mm512_cmpeq_epi8_mask(owner, v0);
            let table_hit = _mm512_mask_cmple_epu8_mask(matched, _mm512_sub_epi8(v1, lo), len);
            return (table_hit, table_hit, 0, v1, v0);
        }
        let v2 = unsafe { _mm512_loadu_si512(p.add(2).cast()) };
        let slot = _mm512_mask_add_epi8(off, long, off, v1);
        let owner = _mm512_permutex2var_epi8(v_lo, slot, v_hi);
        let lo = _mm512_permutex2var_epi8(lo_lo, slot, lo_hi);
        let len = _mm512_permutex2var_epi8(len_lo, slot, len_hi);
        let matched = _mm512_cmpeq_epi8_mask(owner, v0);
        let next = _mm512_mask_mov_epi8(v1, long, v2);
        let diff = _mm512_sub_epi8(next, lo);
        let table_hit = _mm512_mask_cmple_epu8_mask(matched, diff, len);
        let hangul = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v0, b(0xEB)), b(1))
            | _mm512_mask_cmpge_epu8_mask(_mm512_cmpeq_epi8_mask(v0, b(0xEA)), v1, b(0xB0))
            | _mm512_mask_cmple_epu8_mask(_mm512_cmpeq_epi8_mask(v0, b(0xED)), v1, b(0x9E));
        (table_hit | hangul, table_hit, long, v1, v2)
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn test_u64_bits(lane_mask: u64, byte_idx: __m512i, bit_mask: __m512i, bits: u64) -> u64 {
        let tbl = _mm512_set1_epi64(bits as i64);
        let byte_val = _mm512_permutexvar_epi8(byte_idx, tbl);
        _mm512_mask_test_epi8_mask(lane_mask, byte_val, bit_mask)
    }

    /// Exact SIMD NFD hit refiner & isolated-mark filter:
    /// 1. Uses per-slot exact 64-bit `nfd_hot_bits` (up to 3 distinct slots per 64B chunk) to
    ///    eliminate 100% of BMP interval false positives (`ru`, `ja`, `hi`, `ta`, `ar`).
    /// 2. Uses exact per-slot `nfd_decomp_bits` to identify pure `!has_decomp` marks (`ccc > 0`)
    ///    across EVERY script, clearing isolated marks (using `pm1 < 0x80` so ASCII breaks
    ///    2-byte mark adjacency in `latin1` NFD) and 2-mark Thai clusters `(0E38..0E3A)+(0E48..0E4B)`.
    ///
    /// Returns `(remaining_hit_for_scalar, exact_real_hit_for_prev_raw)`.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn filter_safe_nfd_hits(
        ptr: *const u8,
        base: usize,
        v0: __m512i,
        v1: __m512i,
        v2: __m512i,
        g_vec: __m512i,
        long: u64,
        raw_hit: u64,
        table_hit: u64,
        prev_real: u64,
        next_raw: u64,
    ) -> (u64, u64) {
        if table_hit == 0 {
            return (raw_hit, raw_hit);
        }
        let b = |x: u8| _mm512_set1_epi8(x as i8);
        let bit_lut = _mm512_setr_epi64(
            0x8040_2010_0804_0201u64 as i64,
            0,
            0x8040_2010_0804_0201u64 as i64,
            0,
            0x8040_2010_0804_0201u64 as i64,
            0,
            0x8040_2010_0804_0201u64 as i64,
            0,
        );
        let off = _mm512_permutexvar_epi8(v0, g_vec);
        let (slot7, next) = if long == 0 {
            (_mm512_and_si512(off, b(0x7F)), v1)
        } else {
            (
                _mm512_and_si512(_mm512_mask_add_epi8(off, long, off, v1), b(0x7F)),
                _mm512_mask_mov_epi8(v1, long, v2),
            )
        };
        let byte_idx = _mm512_and_si512(_mm512_srli_epi16(next, 3), b(7));
        let bit_mask = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(next, b(7)));

        // Refine up to 3 distinct active slots in `table_hit` against exact 64-bit hot/decomp masks.
        let mut real_hit = raw_hit;
        let mut pure_mark = 0u64;
        let mut rem_t = table_hit;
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

        if real_hit == 0 {
            return (0, 0);
        }
        if pure_mark == 0 {
            return (real_hit, real_hit);
        }

        let mut prev_adj = (real_hit << 2)
            | (real_hit << 3)
            | (real_hit << 4)
            | (prev_real >> 62)
            | (prev_real >> 61)
            | (prev_real >> 60);
        if base >= 1 {
            // If `bytes[base + i - 1] < 0x80`, the preceding char is 1-byte ASCII (NFD-calm!),
            // so `i` cannot be adjacent to a preceding hit (critical for `a + 030C + i + 0301`).
            let pm1 = unsafe { _mm512_loadu_si512(ptr.add(base - 1).cast()) };
            let prev_ascii = _mm512_mask_cmplt_epu8_mask(pure_mark, pm1, b(0x80));
            prev_adj &= !prev_ascii;
        }
        let next_adj_3 = (real_hit >> 3) | (next_raw << 61);
        let next_adj_2 = (real_hit >> 2) | (next_raw << 62);
        let next_adj = (next_adj_3 & long) | (next_adj_2 & !long);
        let start_ok = pure_mark & !prev_adj;
        let mut safe = start_ok & !next_adj;

        // 2-mark Thai clusters `(0E38..0E3A)` at `i` + `(0E48..0E4B)` at `i + 3` + calm at `i + 6`.
        let rem_pure = pure_mark & !safe;
        if rem_pure != 0 && (rem_pure & long) != 0 {
            let e0_rem = _mm512_mask_cmpeq_epi8_mask(rem_pure, v0, b(0xE0));
            if e0_rem != 0 {
                let th_lo = _mm512_mask_cmple_epu8_mask(
                    _mm512_mask_cmpeq_epi8_mask(e0_rem, v1, b(0xB8)),
                    _mm512_sub_epi8(v2, b(0xB8)),
                    b(2),
                );
                let th_hi = _mm512_mask_cmple_epu8_mask(
                    _mm512_mask_cmpeq_epi8_mask(e0_rem, v1, b(0xB9)),
                    _mm512_sub_epi8(v2, b(0x88)),
                    b(3),
                );
                let pair = th_lo & start_ok & (th_hi >> 3) & !(real_hit >> 6) & 0x03FF_FFFF_FFFF_FFFFu64;
                safe |= pair | (pair << 3);
            }
        }

        (real_hit & !safe, real_hit)
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn find_next_nfd_hit(bytes: &[u8], base: &mut usize, limit: usize) -> u64 {
        // SAFETY: `DATA` is 64-byte aligned and offsets are within `BIN_LEN`.
        let (hot_vec, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi) = unsafe {
            let p = DATA.0.as_ptr();
            (
                _mm512_load_si512(p.add(OFF_NFD_HOT_LEAD).cast()),
                _mm512_load_si512(p.add(OFF_NFD_G).cast()),
                _mm512_load_si512(p.add(OFF_NFD_V).cast()),
                _mm512_load_si512(p.add(OFF_NFD_V + 64).cast()),
                _mm512_load_si512(p.add(OFF_NFD_LO).cast()),
                _mm512_load_si512(p.add(OFF_NFD_LO + 64).cast()),
                _mm512_load_si512(p.add(OFF_NFD_LEN).cast()),
                _mm512_load_si512(p.add(OFF_NFD_LEN + 64).cast()),
            )
        };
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

                // 2. Stage-1 calm-lead filter (clears CJK E4..E9, C2, CB, D4/D5, etc.).
                let l0 = _mm512_cmpge_epu8_mask(v0, c0);
                let l1 = _mm512_cmpge_epu8_mask(v1, c0);
                let h0 = _mm512_maskz_permutexvar_epi8(l0, v0, hot_vec);
                let h1 = _mm512_maskz_permutexvar_epi8(l1, v1, hot_vec);
                if _mm512_movepi8_mask(_mm512_or_si512(h0, h1)) == 0 {
                    prev_real = 0;
                    b += 128;
                    while b + 64 <= limit {
                        let a = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                        let c = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                        let la = _mm512_cmpge_epu8_mask(a, c0);
                        let lc = _mm512_cmpge_epu8_mask(c, c0);
                        let ha = _mm512_maskz_permutexvar_epi8(la, a, hot_vec);
                        let hc = _mm512_maskz_permutexvar_epi8(lc, c, hot_vec);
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

                // 2b. Sticky 128 B/iter Hangul Jamo loop (`E1 84..87` + `E4..E9` + ASCII) for `ko` Already-NFD!
                let m0 = _mm512_movepi8_mask(h0);
                let m1 = _mm512_movepi8_mask(h1);
                if _mm512_mask_cmpneq_epi8_mask(m0, v0, _mm512_set1_epi8(0xE1u8 as i8)) == 0
                    && _mm512_mask_cmpneq_epi8_mask(m1, v1, _mm512_set1_epi8(0xE1u8 as i8)) == 0
                {
                    let e1 = _mm512_set1_epi8(0xE1u8 as i8);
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
                            let ha = _mm512_movepi8_mask(_mm512_maskz_permutexvar_epi8(la, a, hot_vec));
                            let hc = _mm512_movepi8_mask(_mm512_maskz_permutexvar_epi8(lc, c, hot_vec));
                            if (_mm512_mask_cmpneq_epi8_mask(ha, a, e1)
                                | _mm512_mask_cmpneq_epi8_mask(hc, c, e1))
                                != 0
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

                // 3. Stage 2 directly on `(v0, v1)`.
                let (raw0, th0, lg0, v0_1, v0_2) = if m0 != 0 {
                    stage2_nfd_64(v0, unsafe { ptr.add(b) }, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi)
                } else {
                    (0, 0, 0, v0, v0)
                };
                let (raw1, th1, lg1, v1_1, v1_2) = if m1 != 0 {
                    stage2_nfd_64(v1, unsafe { ptr.add(b + 64) }, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi)
                } else {
                    (0, 0, 0, v1, v1)
                };
                let real0 = if raw0 != 0 {
                    let (f0, r0) = filter_safe_nfd_hits(ptr, b, v0, v0_1, v0_2, g_vec, lg0, raw0, th0, prev_real, raw1);
                    if f0 != 0 {
                        *base = b;
                        return f0;
                    }
                    r0
                } else {
                    0
                };
                if raw1 != 0 {
                    let (f1, r1) =
                        filter_safe_nfd_hits(ptr, b + 64, v1, v1_1, v1_2, g_vec, lg1, raw1, th1, real0, !0u64);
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

                if (m0 != 0 && m1 != 0) || (raw0 | raw1) != 0 {
                    while b + 64 <= limit {
                        let p0 = unsafe { ptr.add(b) };
                        let p1 = unsafe { ptr.add(b + 64) };
                        let a = unsafe { _mm512_loadu_si512(p0.cast()) };
                        let c = unsafe { _mm512_loadu_si512(p1.cast()) };
                        let (x0, xt0, xl0, a1, a2) =
                            stage2_nfd_64(a, p0, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi);
                        let (x1, xt1, xl1, c1, c2) =
                            stage2_nfd_64(c, p1, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi);
                        if (x0 | x1) == 0 {
                            prev_real = 0;
                            b += 128;
                            if _mm512_movepi8_mask(_mm512_or_si512(a, c)) == 0 {
                                break;
                            }
                            continue;
                        }
                        let r0 = if x0 != 0 {
                            let (f0, r0) = filter_safe_nfd_hits(ptr, b, a, a1, a2, g_vec, xl0, x0, xt0, prev_real, x1);
                            if f0 != 0 {
                                *base = b;
                                return f0;
                            }
                            r0
                        } else {
                            0
                        };
                        if x1 != 0 {
                            let (f1, r1) =
                                filter_safe_nfd_hits(ptr, b + 64, c, c1, c2, g_vec, xl1, x1, xt1, r0, !0u64);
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

            let p = unsafe { ptr.add(b) };
            let v0 = unsafe { _mm512_loadu_si512(p.cast()) };
            let (hit, th, lg, v1, v2) = stage2_nfd_64(v0, p, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi);
            if hit != 0 {
                let (f, r) = filter_safe_nfd_hits(ptr, b, v0, v1, v2, g_vec, lg, hit, th, prev_real, !0u64);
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
    pub(super) fn nfd_opt(text: &str, out: &mut Option<String>) {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut written = 0usize;

        if len < 66 {
            portable::nfd_from::<false>(text, 0, out, &mut written);
            if let Some(s) = out.as_mut() {
                s.push_str(&text[written..]);
            }
            return;
        }

        let limit = len - 66;
        let mut base = 0usize;

        'chunks: loop {
            let mut hit = find_next_nfd_hit(bytes, &mut base, limit);
            if hit == 0 {
                break;
            }

            while hit != 0 {
                let tz = hit.trailing_zeros() as usize;
                let pos = base + tz;
                // Inline algebraic fast path once output buffer exists: stay inside AVX-512 for
                // Latin-1 (`C3 80..BF`), Kana (`E3` `±1`/`±2`), and Cyrillic (`й`/`Й`/`ё`/`Ё`)!
                if let Some(s) = out.as_mut() {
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
                    if b0 == 0xD1 && unsafe { *bytes.get_unchecked(pos + 1) } == 0x91 && is_hard_nfd_boundary(bytes, pos + 2) {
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
                if is_nfd_calm(id) {
                    hit &= hit - 1;
                    continue;
                }
                let next_rel = next_pos - base;
                if next_rel < 64 && ((hit >> next_rel) & 1) == 0 {
                    // Isolated NFD-hot char (`next_pos` is proven NFD-calm by `hit`!).
                    let (_, flags) = prop_meta(id);
                    if (flags & FLAG_DECOMP) == 0 {
                        // Isolated non-decomp mark (`ccc > 0`): already NFD!
                        hit &= hit - 1;
                        continue;
                    }
                    if c.wrapping_sub(S_BASE) >= S_COUNT {
                        if let Some(s) = out.as_mut() {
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
                    }
                    let new_pos = normalize_nfd_dirty_run::<false, TIER_WIDE>(text, pos, next_pos, out, &mut written);
                    if new_pos >= base + 64 {
                        base = new_pos;
                        continue 'chunks;
                    }
                    hit &= !0u64 << (new_pos - base);
                    continue;
                }
                let (span_end, already_nfd) = verify_nfd_span::<false>(bytes, id, next_pos);
                let new_pos = if !already_nfd {
                    normalize_nfd_dirty_run::<false, TIER_WIDE>(text, pos, span_end, out, &mut written)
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
            portable::nfd_from::<false>(text, base, out, &mut written);
        }

        if let Some(s) = out.as_mut() {
            s.push_str(&text[written..]);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn nfd(text: &str) -> Cow<'_, str> {
        let mut out: Option<String> = None;
        nfd_opt(text, &mut out);
        match out {
            None => Cow::Borrowed(text),
            Some(s) => Cow::Owned(s),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn nfd_into(text: &str, dst: &mut String) {
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        nfd_opt(text, &mut out);
        *dst = out.unwrap();
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn is_nfd(text: &str) -> bool {
        let bytes = text.as_bytes();
        let len = bytes.len();
        if len < 66 {
            return portable::is_nfd_from::<false>(text, 0);
        }

        let limit = len - 66;
        let mut base = 0usize;

        'chunks: loop {
            let mut hit = find_next_nfd_hit(bytes, &mut base, limit);
            if hit == 0 {
                break;
            }

            while hit != 0 {
                let tz = hit.trailing_zeros() as usize;
                let pos = base + tz;
                let (c, next_pos) = decode_utf8(bytes, pos);
                let id = prop_id(c);
                if is_nfd_calm(id) {
                    hit &= hit - 1;
                    continue;
                }
                let next_rel = next_pos - base;
                if next_rel < 64 && ((hit >> next_rel) & 1) == 0 {
                    let (_, flags) = prop_meta(id);
                    if (flags & FLAG_DECOMP) != 0 {
                        return false;
                    }
                    hit &= hit - 1;
                    continue;
                }
                let (span_end, already_nfd) = verify_nfd_span::<false>(bytes, id, next_pos);
                if !already_nfd {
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
            return portable::is_nfd_from::<false>(text, base);
        }
        true
    }

    /// Stage-2 NFKC check for a single 64-byte chunk:
    /// Splits 2-byte (`C0..DF`) from 3/4-byte (`E0..F4`) so 2-byte scripts (`ar`, `latin1`, `ru`)
    /// skip `v2` and the 128-slot table completely, while `emoji`/`en` skip the 128-slot table.
    /// Returns `(raw_hit, table_hit, two_b_hit, long, v1, v2)`.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn stage2_nfkc_64(
        v0: __m512i,
        p: *const u8,
        c0: __m512i,
        e0: __m512i,
        g_vec: __m512i,
        v_lo: __m512i,
        v_hi: __m512i,
        lo_lo: __m512i,
        lo_hi: __m512i,
        len_lo: __m512i,
        len_hi: __m512i,
    ) -> (u64, u64, u64, u64, __m512i, __m512i) {
        let b = |x: u8| _mm512_set1_epi8(x as i8);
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
                let off = _mm512_permutexvar_epi8(v0, g_vec);
                let slot = _mm512_add_epi8(off, v1);
                let owner = _mm512_permutex2var_epi8(v_lo, slot, v_hi);
                let lo = _mm512_permutex2var_epi8(lo_lo, slot, lo_hi);
                let len = _mm512_permutex2var_epi8(len_lo, slot, len_hi);
                let matched = _mm512_cmpeq_epi8_mask(owner, v0);
                table_hit = _mm512_mask_cmple_epu8_mask(matched, _mm512_sub_epi8(v2, lo), len);
                if table_hit != 0 {
                    // Strip Thai calm vowels `E0 B8 B4..B7` (`ิ ี ึ ื`) and CJK punctuation `E3 80 81..A9`
                    // (`、` `。` `「` `」`) in SIMD so they never fall into scalar `nfkc_hot_bits`!
                    let e0_b8 = _mm512_mask_cmpeq_epi8_mask(
                        _mm512_mask_cmpeq_epi8_mask(table_hit, v0, b(0xE0)),
                        v1,
                        b(0xB8),
                    );
                    if e0_b8 != 0 {
                        table_hit &= !_mm512_mask_cmple_epu8_mask(e0_b8, _mm512_sub_epi8(v2, b(0xB4)), b(3));
                    }
                    let e3_80 = _mm512_mask_cmpeq_epi8_mask(
                        _mm512_mask_cmpeq_epi8_mask(table_hit, v0, b(0xE3)),
                        v1,
                        b(0x80),
                    );
                    if e3_80 != 0 {
                        table_hit &= !_mm512_mask_cmple_epu8_mask(e3_80, _mm512_sub_epi8(v2, b(0x81)), b(0x28));
                    }
                }
            }
            if special != 0 {
                if m_e2 != 0 {
                    let e2_80 = _mm512_mask_cmpeq_epi8_mask(m_e2, v1, b(0x80));
                    if e2_80 != 0 {
                        let bit_lut = _mm512_setr_epi64(
                            0x8040_2010_0804_0201u64 as i64,
                            0,
                            0x8040_2010_0804_0201u64 as i64,
                            0,
                            0x8040_2010_0804_0201u64 as i64,
                            0,
                            0x8040_2010_0804_0201u64 as i64,
                            0,
                        );
                        let byte_idx = _mm512_and_si512(_mm512_srli_epi16(v2, 3), b(7));
                        let bit_mask = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(v2, b(7)));
                        extra |= test_u64_bits(e2_80, byte_idx, bit_mask, NFKC_E2_80_BITS);
                    }
                    let e2_other = m_e2 ^ e2_80;
                    if e2_other != 0 {
                        let e2_lo = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(OFF_NFKC_E2_LO).cast()) };
                        let e2_len = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(OFF_NFKC_E2_LEN).cast()) };
                        extra |= _mm512_mask_cmple_epu8_mask(
                            e2_other,
                            _mm512_sub_epi8(v2, _mm512_permutexvar_epi8(v1, e2_lo)),
                            _mm512_permutexvar_epi8(v1, e2_len),
                        );
                    }
                }
                if m_ef != 0 {
                    let ge_a4 = _mm512_mask_cmpge_epu8_mask(m_ef, v1, b(0xA4));
                    let vs =
                        _mm512_mask_cmplt_epu8_mask(_mm512_mask_cmpeq_epi8_mask(ge_a4, v1, b(0xB8)), v2, b(0x90));
                    extra |= ge_a4 & !vs;
                }
                if m_f0 != 0 {
                    let f0_9f = _mm512_mask_cmpeq_epi8_mask(m_f0, v1, b(0x9F));
                    extra |= _mm512_mask_cmple_epu8_mask(f0_9f, _mm512_sub_epi8(v2, b(0x84)), b(5))
                        | _mm512_mask_cmpeq_epi8_mask(f0_9f, v2, b(0xAF));
                    let f0_other = m_f0 ^ f0_9f;
                    if f0_other != 0 {
                        let f0_lo = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(OFF_NFKC_F0_LO).cast()) };
                        let f0_len = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(OFF_NFKC_F0_LEN).cast()) };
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
            let tbl = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(OFF_NFKC_2B).cast()) };
            let idx_lo = _mm512_and_si512(v0, b(31));
            let idx_len = _mm512_or_si512(idx_lo, b(32));
            let lo2 = _mm512_permutexvar_epi8(idx_lo, tbl);
            let len2 = _mm512_permutexvar_epi8(idx_len, tbl);
            _mm512_mask_cmple_epu8_mask(two_b, _mm512_sub_epi8(v1, lo2), len2)
        } else {
            0
        };
        if two_b_hit != 0 {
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

        (table_hit | two_b_hit | extra, table_hit, two_b_hit, long, v1, v2)
    }

    /// Exact SIMD NFKC hit refiner + safe-`E0` mark filter:
    /// 1. Runs `filter_safe_e0_hits` FIRST when `(raw_hit & long) != 0` so `hi`/`ta` (whose intervals
    ///    have zero false positives) clear immediately without touching `nfkc_hot_bits`.
    /// 2. For any remaining bits in `table_hit`/`two_b_hit`, eliminates 100% of interval false
    ///    positives (`th` vowels `0E34..0E37`, `zh`/`ja` punctuation `E3 80 81..A9`, `latin1` `C5 88`,
    ///    `ru` `C2 AB/BB`, `ar` digits `D9 A0..AF`). If an `E0` false positive was removed (Thai),
    ///    re-runs `filter_safe_e0_hits` on the refined `real_hit` so marks adjacent to `B4..B7` clear.
    /// Returns `(remaining_hit_for_scalar, exact_real_hit_for_prev_real)`.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn filter_safe_nfkc_hits(
        ptr: *const u8,
        base: usize,
        v0: __m512i,
        v1: __m512i,
        v2: __m512i,
        g_vec: __m512i,
        long: u64,
        raw_hit: u64,
        table_hit: u64,
        two_b_hit: u64,
        prev_real: u64,
        next_raw: u64,
    ) -> (u64, u64) {
        let mut rem = if (raw_hit & long) != 0 {
            let f = filter_safe_e0_hits(ptr, base, v0, v1, v2, raw_hit, prev_real, next_raw);
            if f == 0 {
                // Every bit cleared by `filter_safe_e0_hits` is a genuine mark, so `real_hit == raw_hit`.
                return (0, raw_hit);
            }
            f
        } else {
            raw_hit
        };

        let mut real_hit = raw_hit;
        let mut rem_t = table_hit & rem;
        let mut rem_2 = two_b_hit & rem;
        if (rem_t | rem_2) != 0 {
            let b = |x: u8| _mm512_set1_epi8(x as i8);
            let bit_lut = _mm512_setr_epi64(
                0x8040_2010_0804_0201u64 as i64,
                0,
                0x8040_2010_0804_0201u64 as i64,
                0,
                0x8040_2010_0804_0201u64 as i64,
                0,
                0x8040_2010_0804_0201u64 as i64,
                0,
            );
            let next = if rem_t == 0 {
                v1
            } else if rem_2 == 0 {
                v2
            } else {
                _mm512_mask_mov_epi8(v1, long, v2)
            };
            let byte_idx = _mm512_and_si512(_mm512_srli_epi16(next, 3), b(7));
            let bit_mask = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(next, b(7)));

            if rem_t != 0 {
                let slot7 = _mm512_and_si512(_mm512_add_epi8(_mm512_permutexvar_epi8(v0, g_vec), v1), b(0x7F));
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
                    let ms = _mm512_mask_cmpeq_epi8_mask(rem_2, v0, b(b0));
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
        if ((raw_hit ^ real_hit) & long) != 0 && (rem & long) != 0 {
            rem = filter_safe_e0_hits(ptr, base, v0, v1, v2, real_hit, prev_real, next_raw);
        }
        (rem, real_hit)
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn find_next_nfkc_hit(bytes: &[u8], base: &mut usize, limit: usize) -> u64 {
        let (hot_vec, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi) = unsafe {
            let p = DATA.0.as_ptr();
            (
                _mm512_load_si512(p.add(OFF_NFKC_HOT_LEAD).cast()),
                _mm512_load_si512(p.add(OFF_NFKC_G).cast()),
                _mm512_load_si512(p.add(OFF_NFKC_V).cast()),
                _mm512_load_si512(p.add(OFF_NFKC_V + 64).cast()),
                _mm512_load_si512(p.add(OFF_NFKC_LO).cast()),
                _mm512_load_si512(p.add(OFF_NFKC_LO + 64).cast()),
                _mm512_load_si512(p.add(OFF_NFKC_LEN).cast()),
                _mm512_load_si512(p.add(OFF_NFKC_LEN + 64).cast()),
            )
        };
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

                // 2. Stage-1 calm-lead loop (clears C3 Latin-1, D0/D1 Cyrillic, E4..E9 CJK, EB..ED Hangul!).
                let l0 = _mm512_cmpge_epu8_mask(v0, c0);
                let l1 = _mm512_cmpge_epu8_mask(v1, c0);
                let h0 = _mm512_maskz_permutexvar_epi8(l0, v0, hot_vec);
                let h1 = _mm512_maskz_permutexvar_epi8(l1, v1, hot_vec);
                if _mm512_movepi8_mask(_mm512_or_si512(h0, h1)) == 0 {
                    prev_real = 0;
                    b += 128;
                    while b + 64 <= limit {
                        let a = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                        let c = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                        let la = _mm512_cmpge_epu8_mask(a, c0);
                        let lc = _mm512_cmpge_epu8_mask(c, c0);
                        let ha = _mm512_maskz_permutexvar_epi8(la, a, hot_vec);
                        let hc = _mm512_maskz_permutexvar_epi8(lc, c, hot_vec);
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

                // 2b. Sticky 128 B/iter Hangul syllable loop (`EA B0..BF` + Stage-1 calm) for `ko` NFKC!
                let m0 = _mm512_movepi8_mask(h0);
                let m1 = _mm512_movepi8_mask(h1);
                if _mm512_mask_cmpneq_epi8_mask(m0, v0, _mm512_set1_epi8(0xEAu8 as i8)) == 0
                    && _mm512_mask_cmpneq_epi8_mask(m1, v1, _mm512_set1_epi8(0xEAu8 as i8)) == 0
                {
                    let ea = _mm512_set1_epi8(0xEAu8 as i8);
                    let bb0 = _mm512_set1_epi8(0xB0u8 as i8);
                    let v0_1 = unsafe { _mm512_loadu_si512(ptr.add(b + 1).cast()) };
                    let v1_1 = unsafe { _mm512_loadu_si512(ptr.add(b + 65).cast()) };
                    if (_mm512_mask_cmplt_epu8_mask(m0, v0_1, bb0)
                        | _mm512_mask_cmplt_epu8_mask(m1, v1_1, bb0))
                        == 0
                    {
                        prev_real = 0;
                        b += 128;
                        while b + 64 <= limit {
                            let a = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                            let c = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                            let la = _mm512_cmpge_epu8_mask(a, c0);
                            let lc = _mm512_cmpge_epu8_mask(c, c0);
                            let ha = _mm512_movepi8_mask(_mm512_maskz_permutexvar_epi8(la, a, hot_vec));
                            let hc = _mm512_movepi8_mask(_mm512_maskz_permutexvar_epi8(lc, c, hot_vec));
                            if (_mm512_mask_cmpneq_epi8_mask(ha, a, ea)
                                | _mm512_mask_cmpneq_epi8_mask(hc, c, ea))
                                != 0
                            {
                                break;
                            }
                            let a1 = unsafe { _mm512_loadu_si512(ptr.add(b + 1).cast()) };
                            let c1 = unsafe { _mm512_loadu_si512(ptr.add(b + 65).cast()) };
                            if (_mm512_mask_cmplt_epu8_mask(ha, a1, bb0)
                                | _mm512_mask_cmplt_epu8_mask(hc, c1, bb0))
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

                // 3. Stage 2 directly on `(v0, v1)`.
                let (raw0, th0, tb0, lg0, v0_1, v0_2) = if m0 != 0 {
                    stage2_nfkc_64(v0, unsafe { ptr.add(b) }, c0, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi)
                } else {
                    (0, 0, 0, 0, v0, v0)
                };
                let (raw1, th1, tb1, lg1, v1_1, v1_2) = if m1 != 0 {
                    stage2_nfkc_64(
                        v1,
                        unsafe { ptr.add(b + 64) },
                        c0,
                        e0,
                        g_vec,
                        v_lo,
                        v_hi,
                        lo_lo,
                        lo_hi,
                        len_lo,
                        len_hi,
                    )
                } else {
                    (0, 0, 0, 0, v1, v1)
                };
                let real0 = if raw0 != 0 {
                    let (f0, r0) =
                        filter_safe_nfkc_hits(ptr, b, v0, v0_1, v0_2, g_vec, lg0, raw0, th0, tb0, prev_real, raw1);
                    if f0 != 0 {
                        *base = b;
                        return f0;
                    }
                    r0
                } else {
                    0
                };
                if raw1 != 0 {
                    let (f1, r1) =
                        filter_safe_nfkc_hits(ptr, b + 64, v1, v1_1, v1_2, g_vec, lg1, raw1, th1, tb1, real0, !0u64);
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

                if (m0 != 0 && m1 != 0) || (raw0 | raw1) != 0 {
                    while b + 64 <= limit {
                        let p0 = unsafe { ptr.add(b) };
                        let p1 = unsafe { ptr.add(b + 64) };
                        let a = unsafe { _mm512_loadu_si512(p0.cast()) };
                        let c = unsafe { _mm512_loadu_si512(p1.cast()) };
                        let (x0, xt0, x2b0, xl0, a1, a2) =
                            stage2_nfkc_64(a, p0, c0, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi);
                        let (x1, xt1, x2b1, xl1, c1, c2) =
                            stage2_nfkc_64(c, p1, c0, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi);
                        if (x0 | x1) == 0 {
                            prev_real = 0;
                            b += 128;
                            if _mm512_movepi8_mask(_mm512_or_si512(a, c)) == 0 {
                                break;
                            }
                            continue;
                        }
                        let r0 = if x0 != 0 {
                            let (f0, r0) =
                                filter_safe_nfkc_hits(ptr, b, a, a1, a2, g_vec, xl0, x0, xt0, x2b0, prev_real, x1);
                            if f0 != 0 {
                                *base = b;
                                return f0;
                            }
                            r0
                        } else {
                            0
                        };
                        if x1 != 0 {
                            let (f1, r1) =
                                filter_safe_nfkc_hits(ptr, b + 64, c, c1, c2, g_vec, xl1, x1, xt1, x2b1, r0, !0u64);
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

            let p = unsafe { ptr.add(b) };
            let v0 = unsafe { _mm512_loadu_si512(p.cast()) };
            let (hit, th, tb, lg, v1, v2) =
                stage2_nfkc_64(v0, p, c0, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi);
            if hit != 0 {
                let (f, r) = filter_safe_nfkc_hits(ptr, b, v0, v1, v2, g_vec, lg, hit, th, tb, prev_real, !0u64);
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
    pub(super) fn nfkc_opt(text: &str, out: &mut Option<String>) {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut written = 0usize;

        if len < 66 {
            portable::nfc_from::<true>(text, 0, out, &mut written);
            if let Some(s) = out.as_mut() {
                s.push_str(&text[written..]);
            }
            return;
        }

        let limit = len - 66;
        let mut base = 0usize;

        'chunks: loop {
            let mut hit = find_next_nfkc_hit(bytes, &mut base, limit);
            if hit == 0 {
                break;
            }

            while hit != 0 {
                let tz = hit.trailing_zeros() as usize;
                let pos = base + tz;
                let (c, next_pos) = decode_utf8(bytes, pos);
                let id = prop_id(c);
                if id <= MAX_NFKC_CALM_ID {
                    hit &= hit - 1;
                    continue;
                }
                let next_rel = next_pos - base;
                if next_rel < 64 && ((hit >> next_rel) & 1) == 0 {
                    match verify_isolated::<true>(bytes, pos, c, id) {
                        Ok(()) => {
                            hit &= hit - 1;
                            continue;
                        }
                        Err((span_start, known_comp)) => {
                            let new_pos =
                                normalize_dirty_run::<true, TIER_WIDE>(text, span_start, next_pos, known_comp, out, &mut written);
                            if new_pos >= base + 64 {
                                base = new_pos;
                                continue 'chunks;
                            }
                            hit &= !0u64 << (new_pos - base);
                            continue;
                        }
                    }
                }
                let (span_start, span_end, already_nfkc) = verify_span::<true>(bytes, pos, c, id, next_pos);
                let new_pos = if !already_nfkc {
                    normalize_dirty_run::<true, TIER_WIDE>(text, span_start, span_end, None, out, &mut written)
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
            portable::nfc_from::<true>(text, base, out, &mut written);
        }

        if let Some(s) = out.as_mut() {
            s.push_str(&text[written..]);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn nfkc(text: &str) -> Cow<'_, str> {
        let mut out: Option<String> = None;
        nfkc_opt(text, &mut out);
        match out {
            None => Cow::Borrowed(text),
            Some(s) => Cow::Owned(s),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn nfkc_into(text: &str, dst: &mut String) {
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        nfkc_opt(text, &mut out);
        *dst = out.unwrap();
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn is_nfkc(text: &str) -> bool {
        let bytes = text.as_bytes();
        let len = bytes.len();
        if len < 66 {
            return portable::is_nfc_from::<true>(text, 0);
        }

        let limit = len - 66;
        let mut base = 0usize;

        'chunks: loop {
            let mut hit = find_next_nfkc_hit(bytes, &mut base, limit);
            if hit == 0 {
                break;
            }

            while hit != 0 {
                let tz = hit.trailing_zeros() as usize;
                let pos = base + tz;
                let (c, next_pos) = decode_utf8(bytes, pos);
                let id = prop_id(c);
                if id <= MAX_NFKC_CALM_ID {
                    hit &= hit - 1;
                    continue;
                }
                let next_rel = next_pos - base;
                if next_rel < 64 && ((hit >> next_rel) & 1) == 0 {
                    match verify_isolated::<true>(bytes, pos, c, id) {
                        Ok(()) => {
                            hit &= hit - 1;
                            continue;
                        }
                        Err((span_start, known_comp)) => {
                            if known_comp.is_some() || !span_is_nfc_exact::<true>(bytes, span_start, next_pos) {
                                return false;
                            }
                            hit &= hit - 1;
                            continue;
                        }
                    }
                }
                let (span_start, span_end, already_nfkc) = verify_span::<true>(bytes, pos, c, id, next_pos);
                if !already_nfkc && !span_is_nfc_exact::<true>(bytes, span_start, span_end) {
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
            return portable::is_nfc_from::<true>(text, base);
        }
        true
    }

    /// Branchless Stage-2 NFKD check for a single 64-byte chunk.
    /// Returns `(raw_hit, table_hit, two_b_hit, long, v1, v2)`.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn stage2_nfkd_64(
        v0: __m512i,
        p: *const u8,
        c0: __m512i,
        e0: __m512i,
        g_vec: __m512i,
        v_lo: __m512i,
        v_hi: __m512i,
        lo_lo: __m512i,
        lo_hi: __m512i,
        len_lo: __m512i,
        len_hi: __m512i,
    ) -> (u64, u64, u64, u64, __m512i, __m512i) {
        let b = |x: u8| _mm512_set1_epi8(x as i8);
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
                let off = _mm512_permutexvar_epi8(v0, g_vec);
                let slot = _mm512_add_epi8(off, v1);
                let owner = _mm512_permutex2var_epi8(v_lo, slot, v_hi);
                let lo = _mm512_permutex2var_epi8(lo_lo, slot, lo_hi);
                let len = _mm512_permutex2var_epi8(len_lo, slot, len_hi);
                let matched = _mm512_cmpeq_epi8_mask(owner, v0);
                table_hit = _mm512_mask_cmple_epu8_mask(matched, _mm512_sub_epi8(v2, lo), len);
                if table_hit != 0 {
                    // Strip Thai calm vowels `E0 B8 B4..B7` (`ิ ี ึ ื`) and CJK punctuation `E3 80 81..A9`.
                    let e0_b8 = _mm512_mask_cmpeq_epi8_mask(
                        _mm512_mask_cmpeq_epi8_mask(table_hit, v0, b(0xE0)),
                        v1,
                        b(0xB8),
                    );
                    if e0_b8 != 0 {
                        table_hit &= !_mm512_mask_cmple_epu8_mask(e0_b8, _mm512_sub_epi8(v2, b(0xB4)), b(3));
                    }
                    let e3_80 = _mm512_mask_cmpeq_epi8_mask(
                        _mm512_mask_cmpeq_epi8_mask(table_hit, v0, b(0xE3)),
                        v1,
                        b(0x80),
                    );
                    if e3_80 != 0 {
                        table_hit &= !_mm512_mask_cmple_epu8_mask(e3_80, _mm512_sub_epi8(v2, b(0x81)), b(0x28));
                    }
                }
                extra |= _mm512_cmple_epu8_mask(_mm512_sub_epi8(v0, b(0xEB)), b(1))
                    | _mm512_mask_cmpge_epu8_mask(_mm512_cmpeq_epi8_mask(v0, b(0xEA)), v1, b(0xB0))
                    | _mm512_mask_cmple_epu8_mask(_mm512_cmpeq_epi8_mask(v0, b(0xED)), v1, b(0x9E));
            }
            if special != 0 {
                if m_e2 != 0 {
                    let e2_80 = _mm512_mask_cmpeq_epi8_mask(m_e2, v1, b(0x80));
                    if e2_80 != 0 {
                        let bit_lut = _mm512_setr_epi64(
                            0x8040_2010_0804_0201u64 as i64,
                            0,
                            0x8040_2010_0804_0201u64 as i64,
                            0,
                            0x8040_2010_0804_0201u64 as i64,
                            0,
                            0x8040_2010_0804_0201u64 as i64,
                            0,
                        );
                        let byte_idx = _mm512_and_si512(_mm512_srli_epi16(v2, 3), b(7));
                        let bit_mask = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(v2, b(7)));
                        extra |= test_u64_bits(e2_80, byte_idx, bit_mask, NFKC_E2_80_BITS);
                    }
                    let e2_other = m_e2 ^ e2_80;
                    if e2_other != 0 {
                        let e2_lo = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(OFF_NFKD_E2_LO).cast()) };
                        let e2_len = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(OFF_NFKD_E2_LEN).cast()) };
                        extra |= _mm512_mask_cmple_epu8_mask(
                            e2_other,
                            _mm512_sub_epi8(v2, _mm512_permutexvar_epi8(v1, e2_lo)),
                            _mm512_permutexvar_epi8(v1, e2_len),
                        );
                    }
                }
                if m_ef != 0 {
                    let ge_a4 = _mm512_mask_cmpge_epu8_mask(m_ef, v1, b(0xA4));
                    let vs =
                        _mm512_mask_cmplt_epu8_mask(_mm512_mask_cmpeq_epi8_mask(ge_a4, v1, b(0xB8)), v2, b(0x90));
                    extra |= ge_a4 & !vs;
                }
                if m_f0 != 0 {
                    let f0_9f = _mm512_mask_cmpeq_epi8_mask(m_f0, v1, b(0x9F));
                    extra |= _mm512_mask_cmple_epu8_mask(f0_9f, _mm512_sub_epi8(v2, b(0x84)), b(5))
                        | _mm512_mask_cmpeq_epi8_mask(f0_9f, v2, b(0xAF));
                    let f0_other = m_f0 ^ f0_9f;
                    if f0_other != 0 {
                        let f0_lo = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(OFF_NFKD_F0_LO).cast()) };
                        let f0_len = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(OFF_NFKD_F0_LEN).cast()) };
                        extra |= _mm512_mask_cmple_epu8_mask(
                            f0_other,
                            _mm512_sub_epi8(v2, _mm512_permutexvar_epi8(v1, f0_lo)),
                            _mm512_permutexvar_epi8(v1, f0_len),
                        );
                    }
                }
            }
        }

        let two_b_hit = if two_b != 0 {
            let tbl = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(OFF_NFKD_2B).cast()) };
            let idx_lo = _mm512_and_si512(v0, b(31));
            let idx_len = _mm512_or_si512(idx_lo, b(32));
            let lo2 = _mm512_permutexvar_epi8(idx_lo, tbl);
            let len2 = _mm512_permutexvar_epi8(idx_len, tbl);
            _mm512_mask_cmple_epu8_mask(two_b, _mm512_sub_epi8(v1, lo2), len2)
        } else {
            0
        };

        (table_hit | two_b_hit | extra, table_hit, two_b_hit, long, v1, v2)
    }

    /// Exact SIMD NFKD hit refiner & isolated-mark filter:
    /// Refines both 3-byte table slots (`nfkd_hot_bits` / `nfkd_decomp_bits`) and 2-byte leads
    /// (`nfkd_2b_hot_bits` / `nfkd_2b_decomp_bits`), then clears isolated pure marks and Thai pairs.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn filter_safe_nfkd_hits(
        ptr: *const u8,
        base: usize,
        v0: __m512i,
        v1: __m512i,
        v2: __m512i,
        g_vec: __m512i,
        long: u64,
        raw_hit: u64,
        table_hit: u64,
        two_b_hit: u64,
        prev_real: u64,
        next_raw: u64,
    ) -> (u64, u64) {
        if (table_hit | two_b_hit) == 0 {
            return (raw_hit, raw_hit);
        }
        let b = |x: u8| _mm512_set1_epi8(x as i8);
        let bit_lut = _mm512_setr_epi64(
            0x8040_2010_0804_0201u64 as i64,
            0,
            0x8040_2010_0804_0201u64 as i64,
            0,
            0x8040_2010_0804_0201u64 as i64,
            0,
            0x8040_2010_0804_0201u64 as i64,
            0,
        );
        let next = if table_hit == 0 {
            v1
        } else if two_b_hit == 0 {
            v2
        } else {
            _mm512_mask_mov_epi8(v1, long, v2)
        };
        let byte_idx = _mm512_and_si512(_mm512_srli_epi16(next, 3), b(7));
        let bit_mask = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(next, b(7)));

        let mut real_hit = raw_hit;
        let mut pure_mark = 0u64;

        if table_hit != 0 {
            let slot7 = _mm512_and_si512(_mm512_add_epi8(_mm512_permutexvar_epi8(v0, g_vec), v1), b(0x7F));
            let mut rem_t = table_hit;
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

        if two_b_hit != 0 {
            let mut rem_2 = two_b_hit;
            for _ in 0..3 {
                let tz = rem_2.trailing_zeros() as usize;
                let b0 = unsafe { *ptr.add(base + tz) };
                let idx = (b0 & 31) as usize;
                let ms = _mm512_mask_cmpeq_epi8_mask(rem_2, v0, b(b0));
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

        if real_hit == 0 {
            return (0, 0);
        }
        if pure_mark == 0 {
            return (real_hit, real_hit);
        }

        let mut prev_adj = (real_hit << 2)
            | (real_hit << 3)
            | (real_hit << 4)
            | (prev_real >> 62)
            | (prev_real >> 61)
            | (prev_real >> 60);
        if base >= 1 {
            let pm1 = unsafe { _mm512_loadu_si512(ptr.add(base - 1).cast()) };
            let prev_ascii = _mm512_mask_cmplt_epu8_mask(pure_mark, pm1, b(0x80));
            prev_adj &= !prev_ascii;
        }
        let next_adj_3 = (real_hit >> 3) | (next_raw << 61);
        let next_adj_2 = (real_hit >> 2) | (next_raw << 62);
        let next_adj = (next_adj_3 & long) | (next_adj_2 & !long);
        let start_ok = pure_mark & !prev_adj;
        let mut safe = start_ok & !next_adj;

        let rem_pure = pure_mark & !safe;
        if rem_pure != 0 && (rem_pure & long) != 0 {
            let e0_rem = _mm512_mask_cmpeq_epi8_mask(rem_pure, v0, b(0xE0));
            if e0_rem != 0 {
                let th_lo = _mm512_mask_cmple_epu8_mask(
                    _mm512_mask_cmpeq_epi8_mask(e0_rem, v1, b(0xB8)),
                    _mm512_sub_epi8(v2, b(0xB8)),
                    b(2),
                );
                let th_hi = _mm512_mask_cmple_epu8_mask(
                    _mm512_mask_cmpeq_epi8_mask(e0_rem, v1, b(0xB9)),
                    _mm512_sub_epi8(v2, b(0x88)),
                    b(3),
                );
                let pair = th_lo & start_ok & (th_hi >> 3) & !(real_hit >> 6) & 0x03FF_FFFF_FFFF_FFFFu64;
                safe |= pair | (pair << 3);
            }
        }

        (real_hit & !safe, real_hit)
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn find_next_nfkd_hit(bytes: &[u8], base: &mut usize, limit: usize) -> u64 {
        let (hot_vec, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi) = unsafe {
            let p = DATA.0.as_ptr();
            (
                _mm512_load_si512(p.add(OFF_NFKD_HOT_LEAD).cast()),
                _mm512_load_si512(p.add(OFF_NFKD_G).cast()),
                _mm512_load_si512(p.add(OFF_NFKD_V).cast()),
                _mm512_load_si512(p.add(OFF_NFKD_V + 64).cast()),
                _mm512_load_si512(p.add(OFF_NFKD_LO).cast()),
                _mm512_load_si512(p.add(OFF_NFKD_LO + 64).cast()),
                _mm512_load_si512(p.add(OFF_NFKD_LEN).cast()),
                _mm512_load_si512(p.add(OFF_NFKD_LEN + 64).cast()),
            )
        };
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

                // 2. Stage-1 calm-lead filter (clears CJK E4..E9, etc.).
                let l0 = _mm512_cmpge_epu8_mask(v0, c0);
                let l1 = _mm512_cmpge_epu8_mask(v1, c0);
                let h0 = _mm512_maskz_permutexvar_epi8(l0, v0, hot_vec);
                let h1 = _mm512_maskz_permutexvar_epi8(l1, v1, hot_vec);
                if _mm512_movepi8_mask(_mm512_or_si512(h0, h1)) == 0 {
                    prev_real = 0;
                    b += 128;
                    while b + 64 <= limit {
                        let a = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                        let c = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                        let la = _mm512_cmpge_epu8_mask(a, c0);
                        let lc = _mm512_cmpge_epu8_mask(c, c0);
                        let ha = _mm512_maskz_permutexvar_epi8(la, a, hot_vec);
                        let hc = _mm512_maskz_permutexvar_epi8(lc, c, hot_vec);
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

                // 2b. Sticky 128 B/iter Hangul Jamo loop (`E1 84..87` + `E4..E9` + ASCII) for `ko` Already-NFKD!
                let m0 = _mm512_movepi8_mask(h0);
                let m1 = _mm512_movepi8_mask(h1);
                if _mm512_mask_cmpneq_epi8_mask(m0, v0, _mm512_set1_epi8(0xE1u8 as i8)) == 0
                    && _mm512_mask_cmpneq_epi8_mask(m1, v1, _mm512_set1_epi8(0xE1u8 as i8)) == 0
                {
                    let e1 = _mm512_set1_epi8(0xE1u8 as i8);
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
                            let ha = _mm512_movepi8_mask(_mm512_maskz_permutexvar_epi8(la, a, hot_vec));
                            let hc = _mm512_movepi8_mask(_mm512_maskz_permutexvar_epi8(lc, c, hot_vec));
                            if (_mm512_mask_cmpneq_epi8_mask(ha, a, e1)
                                | _mm512_mask_cmpneq_epi8_mask(hc, c, e1))
                                != 0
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

                // 3. Stage 2 directly on `(v0, v1)`.
                let (raw0, th0, tb0, lg0, v0_1, v0_2) = if m0 != 0 {
                    stage2_nfkd_64(v0, unsafe { ptr.add(b) }, c0, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi)
                } else {
                    (0, 0, 0, 0, v0, v0)
                };
                let (raw1, th1, tb1, lg1, v1_1, v1_2) = if m1 != 0 {
                    stage2_nfkd_64(
                        v1,
                        unsafe { ptr.add(b + 64) },
                        c0,
                        e0,
                        g_vec,
                        v_lo,
                        v_hi,
                        lo_lo,
                        lo_hi,
                        len_lo,
                        len_hi,
                    )
                } else {
                    (0, 0, 0, 0, v1, v1)
                };
                let real0 = if raw0 != 0 {
                    let (f0, r0) =
                        filter_safe_nfkd_hits(ptr, b, v0, v0_1, v0_2, g_vec, lg0, raw0, th0, tb0, prev_real, raw1);
                    if f0 != 0 {
                        *base = b;
                        return f0;
                    }
                    r0
                } else {
                    0
                };
                if raw1 != 0 {
                    let (f1, r1) =
                        filter_safe_nfkd_hits(ptr, b + 64, v1, v1_1, v1_2, g_vec, lg1, raw1, th1, tb1, real0, !0u64);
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

                if (m0 != 0 && m1 != 0) || (raw0 | raw1) != 0 {
                    while b + 64 <= limit {
                        let p0 = unsafe { ptr.add(b) };
                        let p1 = unsafe { ptr.add(b + 64) };
                        let a = unsafe { _mm512_loadu_si512(p0.cast()) };
                        let c = unsafe { _mm512_loadu_si512(p1.cast()) };
                        let (x0, xt0, x2b0, xl0, a1, a2) =
                            stage2_nfkd_64(a, p0, c0, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi);
                        let (x1, xt1, x2b1, xl1, c1, c2) =
                            stage2_nfkd_64(c, p1, c0, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi);
                        if (x0 | x1) == 0 {
                            prev_real = 0;
                            b += 128;
                            if _mm512_movepi8_mask(_mm512_or_si512(a, c)) == 0 {
                                break;
                            }
                            continue;
                        }
                        let r0 = if x0 != 0 {
                            let (f0, r0) =
                                filter_safe_nfkd_hits(ptr, b, a, a1, a2, g_vec, xl0, x0, xt0, x2b0, prev_real, x1);
                            if f0 != 0 {
                                *base = b;
                                return f0;
                            }
                            r0
                        } else {
                            0
                        };
                        if x1 != 0 {
                            let (f1, r1) =
                                filter_safe_nfkd_hits(ptr, b + 64, c, c1, c2, g_vec, xl1, x1, xt1, x2b1, r0, !0u64);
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

            let p = unsafe { ptr.add(b) };
            let v0 = unsafe { _mm512_loadu_si512(p.cast()) };
            let (hit, th, tb, lg, v1, v2) =
                stage2_nfkd_64(v0, p, c0, e0, g_vec, v_lo, v_hi, lo_lo, lo_hi, len_lo, len_hi);
            if hit != 0 {
                let (f, r) = filter_safe_nfkd_hits(ptr, b, v0, v1, v2, g_vec, lg, hit, th, tb, prev_real, !0u64);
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
    pub(super) fn nfkd_opt(text: &str, out: &mut Option<String>) {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut written = 0usize;

        if len < 66 {
            portable::nfd_from::<true>(text, 0, out, &mut written);
            if let Some(s) = out.as_mut() {
                s.push_str(&text[written..]);
            }
            return;
        }

        let limit = len - 66;
        let mut base = 0usize;

        'chunks: loop {
            let mut hit = find_next_nfkd_hit(bytes, &mut base, limit);
            if hit == 0 {
                break;
            }

            while hit != 0 {
                let tz = hit.trailing_zeros() as usize;
                let pos = base + tz;
                let (c, next_pos) = decode_utf8(bytes, pos);
                let id = prop_id(c);
                if is_nfkd_calm(id) {
                    hit &= hit - 1;
                    continue;
                }
                let next_rel = next_pos - base;
                if next_rel < 64 && ((hit >> next_rel) & 1) == 0 {
                    let (_, flags) = prop_meta(id);
                    if (flags & (FLAG_DECOMP | FLAG_COMPAT_DECOMP)) == 0 {
                        hit &= hit - 1;
                        continue;
                    }
                    let new_pos = normalize_nfd_dirty_run::<true, TIER_WIDE>(text, pos, next_pos, out, &mut written);
                    if new_pos >= base + 64 {
                        base = new_pos;
                        continue 'chunks;
                    }
                    hit &= !0u64 << (new_pos - base);
                    continue;
                }
                let (span_end, already_nfkd) = verify_nfd_span::<true>(bytes, id, next_pos);
                let new_pos = if !already_nfkd {
                    normalize_nfd_dirty_run::<true, TIER_WIDE>(text, pos, span_end, out, &mut written)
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
            portable::nfd_from::<true>(text, base, out, &mut written);
        }

        if let Some(s) = out.as_mut() {
            s.push_str(&text[written..]);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn nfkd(text: &str) -> Cow<'_, str> {
        let mut out: Option<String> = None;
        nfkd_opt(text, &mut out);
        match out {
            None => Cow::Borrowed(text),
            Some(s) => Cow::Owned(s),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn nfkd_into(text: &str, dst: &mut String) {
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        nfkd_opt(text, &mut out);
        *dst = out.unwrap();
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn is_nfkd(text: &str) -> bool {
        let bytes = text.as_bytes();
        let len = bytes.len();
        if len < 66 {
            return portable::is_nfd_from::<true>(text, 0);
        }

        let limit = len - 66;
        let mut base = 0usize;

        'chunks: loop {
            let mut hit = find_next_nfkd_hit(bytes, &mut base, limit);
            if hit == 0 {
                break;
            }

            while hit != 0 {
                let tz = hit.trailing_zeros() as usize;
                let pos = base + tz;
                let (c, next_pos) = decode_utf8(bytes, pos);
                let id = prop_id(c);
                if is_nfkd_calm(id) {
                    hit &= hit - 1;
                    continue;
                }
                let next_rel = next_pos - base;
                if next_rel < 64 && ((hit >> next_rel) & 1) == 0 {
                    let (_, flags) = prop_meta(id);
                    if (flags & (FLAG_DECOMP | FLAG_COMPAT_DECOMP)) != 0 {
                        return false;
                    }
                    hit &= hit - 1;
                    continue;
                }
                let (span_end, already_nfkd) = verify_nfd_span::<true>(bytes, id, next_pos);
                if !already_nfkd {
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
            return portable::is_nfd_from::<true>(text, base);
        }
        true
    }
}

/// AVX2 backend (32-byte vectors, 64 B/iter ASCII & Stage-1 calm-lead bitmap via 2× `vpshufb` +
/// `vptest`, direct vectorized Stage-2 calm rules proven at compile time, and 32-byte safe-mark
/// filters for Indic, Thai, and isolated NFD marks).
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;
    use super::*;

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
        let lead =
            _mm256_cmpgt_epi16(_mm256_set1_epi16(0x8004u16 as i16), _mm256_add_epi16(w0, _mm256_set1_epi16(0x7F16)));

        let c3f = _mm256_set1_epi16(0x3F);
        let cp = _mm256_or_si256(
            _mm256_or_si256(_mm256_slli_epi16::<12>(w0), _mm256_slli_epi16::<6>(_mm256_and_si256(w1, c3f))),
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
    pub(super) fn stream_hangul_nfd_avx2(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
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
    static HANGUL_NFC_HOT: [[[u8; 16]; 2]; 2] =
        [hangul_nfc_hot_nibbles(HOT_BITS_NFC), hangul_nfc_hot_nibbles(HOT_BITS_NFKC)];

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
                _mm256_cmpeq_epi8(_mm256_and_si256(x1, _mm256_set1_epi8(0xFCu8 as i8)), _mm256_set1_epi8(0x84u8 as i8)),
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
        let (e0l, e1l, e2l) =
            compose(_mm256_unpacklo_epi8(l, zero), _mm256_unpacklo_epi8(v, zero), _mm256_unpacklo_epi8(t, zero));
        let (e0h, e1h, e2h) =
            compose(_mm256_unpackhi_epi8(l, zero), _mm256_unpackhi_epi8(v, zero), _mm256_unpackhi_epi8(t, zero));
        let e0 = _mm256_or_si256(_mm256_packus_epi16(e0l, e0h), _mm256_set1_epi8(0xE0u8 as i8));
        let c80 = _mm256_set1_epi8(0x80u8 as i8);
        let e1 = _mm256_and_si256(_mm256_or_si256(_mm256_packus_epi16(e1l, e1h), c80), valid_l);
        let e2 = _mm256_and_si256(_mm256_or_si256(_mm256_packus_epi16(e2l, e2h), c80), valid_l);
        let out = _mm256_blendv_epi8(b0, e0, valid_l);

        // SAFETY: the tables are 16 B each.
        let (col, row) = unsafe {
            (_mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())), _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())))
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
    pub(super) fn stream_hangul_nfc_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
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
            let own = if bad == 0 { NFC_OWN } else { NFC_OWN & ((1u64 << bad.trailing_zeros()) - 1) };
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

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    fn in_range_u8(a: __m256i, lo: u8, len: u8) -> __m256i {
        le_u8(_mm256_sub_epi8(a, b(lo)), b(len))
    }

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    fn out_range_u8(a: __m256i, lo: u8, len: u8) -> __m256i {
        _mm256_andnot_si256(in_range_u8(a, lo, len), b(0xFF))
    }

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    fn hot_table_8b(bits: u64) -> __m256i {
        _mm256_setr_epi64x(bits as i64, 0, bits as i64, 0)
    }

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    fn bit_lut() -> __m256i {
        _mm256_setr_epi64x(
            0x8040_2010_0804_0201u64 as i64,
            0,
            0x8040_2010_0804_0201u64 as i64,
            0,
        )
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

    /// Stage-2 AVX2 calm filter for NFC (`COMPAT == false`) and NFKC (`COMPAT == true`).
    /// Clears calm lanes of Arabic (`D8/D9`), Latin compat (`C2/C4/C5`), Japanese (`E3`), Hangul
    /// (`EA B0..BF`), Emoji (`F0 9F`, `EF B8`), English (`E2 80`), and Indic/Thai (`E0`), all
    /// proven at compile time in `const _: ()`.
    #[inline(always)]
    #[target_feature(enable = "avx2")]
    fn stage2_nfc_32<const COMPAT: bool>(
        v0: __m256i,
        p: *const u8,
        hot_mask: u32,
    ) -> (u32, __m256i, __m256i) {
        // SAFETY: caller guarantees `p + 34 <= bytes.as_ptr() + bytes.len()`.
        let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
        let long = (_mm256_movemask_epi8(ge_u8(v0, b(0xE0))) as u32) & hot_mask;
        let mut calm_mask = 0u32;

        if (hot_mask & !long) != 0 {
            let mut c2 = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xD8)), out_range_u8(v1, 0x90, 10));
            let d9_calm = if COMPAT {
                _mm256_or_si256(_mm256_andnot_si256(ge_u8(v1, b(0x8B)), b(0xFF)), in_range_u8(v1, 0xA0, 15))
            } else {
                _mm256_or_si256(out_range_u8(v1, 0x8B, 37), in_range_u8(v1, 0xA0, 15))
            };
            c2 = _mm256_or_si256(c2, _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xD9)), d9_calm));
            if COMPAT {
                let c2_lead = _mm256_cmpeq_epi8(v0, b(0xC2));
                let c2_ok = _mm256_or_si256(
                    _mm256_andnot_si256(ge_u8(v1, b(0xA0)), b(0xFF)),
                    _mm256_or_si256(_mm256_cmpeq_epi8(v1, b(0xAB)), _mm256_cmpeq_epi8(v1, b(0xBB))),
                );
                let c4_ok = _mm256_and_si256(
                    _mm256_cmpeq_epi8(v0, b(0xC4)),
                    _mm256_andnot_si256(ge_u8(v1, b(0xB2)), b(0xFF)),
                );
                let c5_bad = _mm256_or_si256(
                    _mm256_cmpeq_epi8(v1, b(0x80)),
                    _mm256_or_si256(_mm256_cmpeq_epi8(v1, b(0x89)), _mm256_cmpeq_epi8(v1, b(0xBF))),
                );
                let c5_ok = _mm256_andnot_si256(c5_bad, _mm256_cmpeq_epi8(v0, b(0xC5)));
                c2 = _mm256_or_si256(c2, _mm256_or_si256(_mm256_and_si256(c2_lead, c2_ok), _mm256_or_si256(c4_ok, c5_ok)));
            }
            calm_mask |= _mm256_movemask_epi8(c2) as u32;
            if long == 0 {
                return (hot_mask & !calm_mask, v1, v0);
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
                return (hot_mask & !calm_mask, v1, v2);
            }
        }

        c3 = _mm256_or_si256(c3, _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEA)), ge_u8(v1, b(0xB0))));

        // Emoji (`F0 9F`, `EF B8`) & English (`E2 80`).
        let f0_ok = if COMPAT {
            let f0_9f = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xF0)), _mm256_cmpeq_epi8(v1, b(0x9F)));
            let bad = _mm256_or_si256(in_range_u8(v2, 0x84, 5), _mm256_cmpeq_epi8(v2, b(0xAF)));
            _mm256_andnot_si256(bad, f0_9f)
        } else {
            _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xF0)), _mm256_cmpeq_epi8(v1, b(0x9F)))
        };
        let ef_ok = if COMPAT {
            let lt_a4 = _mm256_andnot_si256(ge_u8(v1, b(0xA4)), b(0xFF));
            let vs = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xB8)), _mm256_andnot_si256(ge_u8(v2, b(0x90)), b(0xFF)));
            _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), _mm256_or_si256(lt_a4, vs))
        } else {
            let ge_b9 = ge_u8(v1, b(0xB9));
            let vs = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xB8)), _mm256_andnot_si256(ge_u8(v2, b(0xA0)), b(0xFF)));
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
        c3 = _mm256_or_si256(c3, _mm256_or_si256(f0_ok, _mm256_or_si256(ef_ok, e2_ok)));

        // Japanese (`E3`).
        let e3_lead = _mm256_cmpeq_epi8(v0, b(0xE3));
        if (_mm256_movemask_epi8(e3_lead) as u32 & long) != 0 {
            let e3_ok = if COMPAT {
                let p80 = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x80)), in_range_u8(v2, 0x81, 0x28));
                let p81 = _mm256_cmpeq_epi8(v1, b(0x81));
                let p82 = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x82)), out_range_u8(v2, 0x99, 6));
                let p83 = _mm256_andnot_si256(_mm256_cmpeq_epi8(v2, b(0xBF)), _mm256_cmpeq_epi8(v1, b(0x83)));
                let p90 = ge_u8(v1, b(0x90));
                _mm256_and_si256(
                    e3_lead,
                    _mm256_or_si256(p80, _mm256_or_si256(p81, _mm256_or_si256(p82, _mm256_or_si256(p83, p90)))),
                )
            } else {
                let bad80 = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x80)), in_range_u8(v2, 0xAA, 5));
                let bad82 = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x82)), in_range_u8(v2, 0x99, 1));
                _mm256_andnot_si256(_mm256_or_si256(bad80, bad82), e3_lead)
            };
            c3 = _mm256_or_si256(c3, e3_ok);
        }

        calm_mask |= _mm256_movemask_epi8(c3) as u32;
        (hot_mask & !calm_mask, v1, v2)
    }

    /// 32-byte AVX2 port of `filter_safe_e0_hits` (Tamil `0BCD`/`0BBE`, Devanagari `094D`/`093C`,
    /// Thai isolated & 2-mark clusters `0E38..0E3A` + `0E48..0E4B`).
    #[inline(always)]
    #[target_feature(enable = "avx2")]
    fn filter_safe_e0_hits_avx2(
        ptr: *const u8,
        base: usize,
        v0: __m256i,
        v1: __m256i,
        v2: __m256i,
        hit: u32,
        prev_raw: u32,
        next_raw: u32,
    ) -> u32 {
        if base < 3 {
            return hit;
        }
        let e0_hit = hit & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, b(0xE0))) as u32);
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
                _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xAF)), _mm256_cmpeq_epi8(v2, b(0x8D))),
                _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xAE)), _mm256_cmpeq_epi8(v2, b(0xBE))),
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
                _mm256_cmpeq_epi8(v1, b(0xA5)),
                _mm256_cmpeq_epi8(v2, b(0x8D)),
            )) as u32);
        let hi_n = iso
            & rem_e0
            & (_mm256_movemask_epi8(_mm256_and_si256(
                _mm256_cmpeq_epi8(v1, b(0xA4)),
                _mm256_cmpeq_epi8(v2, b(0xBC)),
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
                _mm256_cmpeq_epi8(v1, b(0xB8)),
                in_range_u8(v2, 0xB8, 2),
            )) as u32);
        let th_hi = rem_e0
            & (_mm256_movemask_epi8(_mm256_and_si256(
                _mm256_cmpeq_epi8(v1, b(0xB9)),
                in_range_u8(v2, 0x88, 3),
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

    /// Sticky 64 B/iter single-script AVX2 loops for NFC / NFKC: bypasses Stage-1 `hot_lead_vec`
    /// completely for homogeneous runs of Korean (`E4..ED`), Japanese/Chinese (`E3..E9` + `EF`),
    /// Arabic (`D8/D9`), Emoji (`F0 9F` + `EF` + `E2 80`), and Latin NFKC (`C3/C4/C5`).
    /// Returns `true` if at least one 64-byte pair was cleared (updating `*b_pos` and `*prev_raw`).
    #[inline(always)]
    #[target_feature(enable = "avx2")]
    fn scan_sticky_nfc_64<const COMPAT: bool>(
        ptr: *const u8,
        b_pos: &mut usize,
        limit: usize,
        prev_raw: &mut u32,
        lead: u8,
    ) -> bool {
        let start = *b_pos;
        let c0 = b(0xC0);
        match lead {
            // Korean Hangul + Hanja (`E4..=ED` excluding `EA < B0`, zero `v2` load!).
            0xEA => {
                while *b_pos + 32 <= limit {
                    let p0 = unsafe { ptr.add(*b_pos) };
                    let p1 = unsafe { ptr.add(*b_pos + 32) };
                    let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
                    let a1 = unsafe { _mm256_loadu_si256(p0.add(1).cast()) };
                    let c0v = unsafe { _mm256_loadu_si256(p1.cast()) };
                    let c1v = unsafe { _mm256_loadu_si256(p1.add(1).cast()) };
                    let bad0 = _mm256_or_si256(
                        _mm256_andnot_si256(in_range_u8(a0, 0xE4, 9), ge_u8(a0, c0)),
                        _mm256_andnot_si256(ge_u8(a1, b(0xB0)), _mm256_cmpeq_epi8(a0, b(0xEA))),
                    );
                    let bad1 = _mm256_or_si256(
                        _mm256_andnot_si256(in_range_u8(c0v, 0xE4, 9), ge_u8(c0v, c0)),
                        _mm256_andnot_si256(ge_u8(c1v, b(0xB0)), _mm256_cmpeq_epi8(c0v, b(0xEA))),
                    );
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
            // Arabic (`D8/D9`, zero `v2` load!).
            0xD8 | 0xD9 => {
                while *b_pos + 32 <= limit {
                    let p0 = unsafe { ptr.add(*b_pos) };
                    let p1 = unsafe { ptr.add(*b_pos + 32) };
                    let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
                    let c0v = unsafe { _mm256_loadu_si256(p1.cast()) };
                    let mut ok_pair = true;
                    for (idx, p, v0) in [(0usize, p0, a0), (32usize, p1, c0v)] {
                        let a1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
                        let d8_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xD8)), out_range_u8(a1, 0x90, 10));
                        let d9_calm = if COMPAT {
                            _mm256_or_si256(
                                _mm256_andnot_si256(ge_u8(a1, b(0x8B)), b(0xFF)),
                                in_range_u8(a1, 0xA0, 15),
                            )
                        } else {
                            _mm256_or_si256(out_range_u8(a1, 0x8B, 37), in_range_u8(a1, 0xA0, 15))
                        };
                        let d9_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xD9)), d9_calm);
                        let bad = _mm256_andnot_si256(_mm256_or_si256(d8_ok, d9_ok), ge_u8(v0, c0));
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
            // Japanese / Chinese (`E3` + `E4..=E9` + `EF >= B9` for NFC).
            0xE3 => {
                while *b_pos + 32 <= limit {
                    let p0 = unsafe { ptr.add(*b_pos) };
                    let p1 = unsafe { ptr.add(*b_pos + 32) };
                    let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
                    let c0v = unsafe { _mm256_loadu_si256(p1.cast()) };
                    let mut ok_pair = true;
                    for (idx, p, v0) in [(0usize, p0, a0), (32usize, p1, c0v)] {
                        let a1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
                        let a2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };
                        let ok = if COMPAT {
                            let e3_lead = _mm256_cmpeq_epi8(v0, b(0xE3));
                            let p80 = _mm256_and_si256(_mm256_cmpeq_epi8(a1, b(0x80)), in_range_u8(a2, 0x81, 0x28));
                            let p81 = _mm256_cmpeq_epi8(a1, b(0x81));
                            let p82 = _mm256_and_si256(_mm256_cmpeq_epi8(a1, b(0x82)), out_range_u8(a2, 0x99, 6));
                            let p83 = _mm256_andnot_si256(_mm256_cmpeq_epi8(a2, b(0xBF)), _mm256_cmpeq_epi8(a1, b(0x83)));
                            let p90 = ge_u8(a1, b(0x90));
                            let e3_ok = _mm256_and_si256(
                                e3_lead,
                                _mm256_or_si256(
                                    p80,
                                    _mm256_or_si256(p81, _mm256_or_si256(p82, _mm256_or_si256(p83, p90))),
                                ),
                            );
                            _mm256_or_si256(in_range_u8(v0, 0xE4, 5), e3_ok)
                        } else {
                            let e3_bad = _mm256_and_si256(
                                _mm256_cmpeq_epi8(v0, b(0xE3)),
                                _mm256_or_si256(
                                    _mm256_and_si256(_mm256_cmpeq_epi8(a1, b(0x80)), in_range_u8(a2, 0xAA, 5)),
                                    _mm256_and_si256(_mm256_cmpeq_epi8(a1, b(0x82)), in_range_u8(a2, 0x99, 1)),
                                ),
                            );
                            let ef_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), ge_u8(a1, b(0xB9)));
                            _mm256_andnot_si256(e3_bad, _mm256_or_si256(in_range_u8(v0, 0xE3, 6), ef_ok))
                        };
                        let bad = _mm256_andnot_si256(ok, ge_u8(v0, c0));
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
            // Latin NFKC (`C3` + `C4 < B2` + `C5 != {80, 89, BF}`, zero `v2` load!).
            0xC4 | 0xC5 if COMPAT => {
                while *b_pos + 32 <= limit {
                    let p0 = unsafe { ptr.add(*b_pos) };
                    let p1 = unsafe { ptr.add(*b_pos + 32) };
                    let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
                    let c0v = unsafe { _mm256_loadu_si256(p1.cast()) };
                    let mut ok_pair = true;
                    for (idx, p, v0) in [(0usize, p0, a0), (32usize, p1, c0v)] {
                        let a1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
                        let c3_ok = _mm256_cmpeq_epi8(v0, b(0xC3));
                        let c4_ok = _mm256_and_si256(
                            _mm256_cmpeq_epi8(v0, b(0xC4)),
                            _mm256_andnot_si256(ge_u8(a1, b(0xB2)), b(0xFF)),
                        );
                        let c5_bad = _mm256_or_si256(
                            _mm256_cmpeq_epi8(a1, b(0x80)),
                            _mm256_or_si256(_mm256_cmpeq_epi8(a1, b(0x89)), _mm256_cmpeq_epi8(a1, b(0xBF))),
                        );
                        let c5_ok = _mm256_andnot_si256(c5_bad, _mm256_cmpeq_epi8(v0, b(0xC5)));
                        let bad = _mm256_andnot_si256(
                            _mm256_or_si256(c3_ok, _mm256_or_si256(c4_ok, c5_ok)),
                            ge_u8(v0, c0),
                        );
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
            _ => {}
        }
        *b_pos > start
    }

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    fn find_next_nfc_hit<const COMPAT: bool>(bytes: &[u8], base: &mut usize, limit: usize) -> u32 {
        let hot_8b = hot_table_8b(if COMPAT { HOT_BITS_NFKC } else { HOT_BITS_NFC });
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

                // 2. Sticky 64 B/iter Stage-1 calm-lead bitmap (`latin1`, `ru`, `zh`, Hangul `EB..ED`).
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

                // 3. Try sticky 64 B/iter single-script Stage-2 loop first (`ko`, `ja`, `ar`, `emoji`, `latin1` NFKC).
                let m0 = nonzero_mask(h0);
                let m1 = nonzero_mask(h1);
                let first_lead = if m0 != 0 {
                    unsafe { *ptr.add(b_pos + m0.trailing_zeros() as usize) }
                } else {
                    unsafe { *ptr.add(b_pos + 32 + m1.trailing_zeros() as usize) }
                };
                if scan_sticky_nfc_64::<COMPAT>(ptr, &mut b_pos, limit, &mut prev_raw, first_lead) {
                    continue;
                }

                // 4. General Stage 2 on `(v0, v1)` (`E0` Indic/Thai, mixed scripts, or actual hot marks).
                let (raw0, v0_1, v0_2) = if m0 != 0 {
                    stage2_nfc_32::<COMPAT>(v0, unsafe { ptr.add(b_pos) }, m0)
                } else {
                    (0, v0, v0)
                };
                let (raw1, v1_1, v1_2) = if m1 != 0 {
                    stage2_nfc_32::<COMPAT>(v1, unsafe { ptr.add(b_pos + 32) }, m1)
                } else {
                    (0, v1, v1)
                };
                if raw0 != 0 {
                    let f0 = filter_safe_e0_hits_avx2(ptr, b_pos, v0, v0_1, v0_2, raw0, prev_raw, raw1);
                    if f0 != 0 {
                        *base = b_pos;
                        return f0;
                    }
                }
                if raw1 != 0 {
                    let f1 = filter_safe_e0_hits_avx2(ptr, b_pos + 32, v1, v1_1, v1_2, raw1, raw0, !0u32);
                    if f1 != 0 {
                        if (f1 & 0x1FFF_FFFFu32) == 0 && b_pos + 64 <= limit {
                            prev_raw = raw0;
                            b_pos += 32;
                        } else {
                            *base = b_pos + 32;
                            return f1;
                        }
                    } else {
                        prev_raw = raw1;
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
                let (h, v1, v2) = stage2_nfc_32::<COMPAT>(v0, p, m);
                if h != 0 {
                    let f = filter_safe_e0_hits_avx2(ptr, b_pos, v0, v1, v2, h, prev_raw, !0u32);
                    if f != 0 {
                        *base = b_pos;
                        return f;
                    }
                }
                h
            } else {
                0
            };
            prev_raw = hit;
            b_pos += 32;
        }

        *base = b_pos;
        0
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn nfc_compat_opt<const COMPAT: bool>(text: &str, out: &mut Option<String>) {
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
            let mut hit = find_next_nfc_hit::<COMPAT>(bytes, &mut base, limit);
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

        if base < len {
            portable::nfc_from::<COMPAT>(text, base, out, &mut written);
        }

        if let Some(s) = out.as_mut() {
            s.push_str(&text[written..]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn nfc_compat<const COMPAT: bool>(text: &str) -> Cow<'_, str> {
        let mut out: Option<String> = None;
        nfc_compat_opt::<COMPAT>(text, &mut out);
        match out {
            None => Cow::Borrowed(text),
            Some(s) => Cow::Owned(s),
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn nfc_compat_into<const COMPAT: bool>(text: &str, dst: &mut String) {
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        nfc_compat_opt::<COMPAT>(text, &mut out);
        *dst = out.unwrap();
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn is_nfc_compat<const COMPAT: bool>(text: &str) -> bool {
        let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
        let bytes = text.as_bytes();
        let len = bytes.len();
        if len < 34 {
            return portable::is_nfc_from::<COMPAT>(text, 0);
        }

        let limit = len - 34;
        let mut base = 0usize;

        'chunks: loop {
            let mut hit = find_next_nfc_hit::<COMPAT>(bytes, &mut base, limit);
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

        if base < len {
            return portable::is_nfc_from::<COMPAT>(text, base);
        }
        true
    }

    /// Stage-2 AVX2 calm filter for NFD (`COMPAT == false`) and NFKD (`COMPAT == true`).
    /// Returns `(raw_hit, long_mask, v1, v2)`.
    #[inline(always)]
    #[target_feature(enable = "avx2")]
    fn stage2_nfd_32<const COMPAT: bool>(
        v0: __m256i,
        p: *const u8,
        hot_mask: u32,
    ) -> (u32, u32, __m256i, __m256i) {
        // SAFETY: caller guarantees `p + 34 <= bytes.as_ptr() + bytes.len()`.
        let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
        let long = (_mm256_movemask_epi8(ge_u8(v0, b(0xE0))) as u32) & hot_mask;
        let mut calm_mask = 0u32;

        if (hot_mask & !long) != 0 {
            let d0_ok = _mm256_and_si256(
                _mm256_cmpeq_epi8(v0, b(0xD0)),
                _mm256_andnot_si256(_mm256_cmpeq_epi8(v1, b(0xB9)), ge_u8(v1, b(0x9A))),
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
                return (hot_mask & !calm_mask, 0, v1, v0);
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
                return (hot_mask & !calm_mask, long, v1, v2);
            }
        }

        // Hangul Jamo `E1 84..87` (`U+1100..11FF`) are 100% NFD-calm & NFKD-calm!
        c3 = _mm256_or_si256(c3, _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xE1)), in_range_u8(v1, 0x84, 3)));

        let f0_ok = if COMPAT {
            let f0_9f = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xF0)), _mm256_cmpeq_epi8(v1, b(0x9F)));
            let bad = _mm256_or_si256(in_range_u8(v2, 0x84, 5), _mm256_cmpeq_epi8(v2, b(0xAF)));
            _mm256_andnot_si256(bad, f0_9f)
        } else {
            _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xF0)), _mm256_cmpeq_epi8(v1, b(0x9F)))
        };
        let ef_ok = if COMPAT {
            let lt_a4 = _mm256_andnot_si256(ge_u8(v1, b(0xA4)), b(0xFF));
            let vs = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xB8)), _mm256_andnot_si256(ge_u8(v2, b(0x90)), b(0xFF)));
            _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), _mm256_or_si256(lt_a4, vs))
        } else {
            let ge_b9 = ge_u8(v1, b(0xB9));
            let vs = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xB8)), _mm256_andnot_si256(ge_u8(v2, b(0xA0)), b(0xFF)));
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
        let e3_ok = _mm256_and_si256(
            _mm256_cmpeq_epi8(v0, b(0xE3)),
            _mm256_or_si256(
                _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x80)), in_range_u8(v2, 0x81, 0x28)),
                ge_u8(v1, b(0x90)),
            ),
        );
        c3 = _mm256_or_si256(
            c3,
            _mm256_or_si256(_mm256_or_si256(f0_ok, ef_ok), _mm256_or_si256(e2_ok, e3_ok)),
        );

        calm_mask |= _mm256_movemask_epi8(c3) as u32;
        (hot_mask & !calm_mask, long, v1, v2)
    }

    /// Clears isolated pure `!has_decomp` NFD/NFKD marks (`CC 80..BF`, `E3 82 99..9A`, Devanagari
    /// `094D`/`093C`, Tamil `0BCD`, Thai `0E38..0E3A` & `0E48..0E4B` + 2-mark Thai clusters).
    #[inline(always)]
    #[target_feature(enable = "avx2")]
    fn filter_safe_nfd_marks_avx2(
        ptr: *const u8,
        base: usize,
        v0: __m256i,
        v1: __m256i,
        v2: __m256i,
        long: u32,
        hit: u32,
        prev_raw: u32,
        next_raw: u32,
    ) -> u32 {
        let cc_mark = hit & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, b(0xCC))) as u32);
        let mut pure_mark = cc_mark;
        let mut th_lo = 0u32;
        let mut th_hi = 0u32;

        if (hit & long) != 0 {
            let e3_m = hit
                & (_mm256_movemask_epi8(_mm256_and_si256(
                    _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xE3)), _mm256_cmpeq_epi8(v1, b(0x82))),
                    in_range_u8(v2, 0x99, 1),
                )) as u32);
            pure_mark |= e3_m;

            let e0_hit = hit & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, b(0xE0))) as u32);
            if e0_hit != 0 {
                let ind = _mm256_or_si256(
                    _mm256_and_si256(
                        _mm256_or_si256(_mm256_cmpeq_epi8(v1, b(0xA5)), _mm256_cmpeq_epi8(v1, b(0xAF))),
                        _mm256_cmpeq_epi8(v2, b(0x8D)),
                    ),
                    _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xA4)), _mm256_cmpeq_epi8(v2, b(0xBC))),
                );
                th_lo = e0_hit
                    & (_mm256_movemask_epi8(_mm256_and_si256(
                        _mm256_cmpeq_epi8(v1, b(0xB8)),
                        in_range_u8(v2, 0xB8, 2),
                    )) as u32);
                th_hi = e0_hit
                    & (_mm256_movemask_epi8(_mm256_and_si256(
                        _mm256_cmpeq_epi8(v1, b(0xB9)),
                        in_range_u8(v2, 0x88, 3),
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
        let next_adj = (next_adj_3 & long) | (next_adj_2 & !long);
        let start_ok = pure_mark & !prev_adj;
        let mut safe = start_ok & !next_adj;

        if (th_lo & th_hi.wrapping_shr(3)) != 0 {
            let pair = th_lo & start_ok & (th_hi >> 3) & !(hit >> 6) & 0x03FF_FFFFu32;
            safe |= pair | (pair << 3);
        }

        hit & !safe
    }

    /// Sticky 64 B/iter single-script AVX2 loops for NFD / NFKD (`ko` Hangul Jamo `E1 84..87`,
    /// `emoji` `F0 9F` + `EF` + `E2 80`).
    #[inline(always)]
    #[target_feature(enable = "avx2")]
    fn scan_sticky_nfd_64<const COMPAT: bool>(
        ptr: *const u8,
        b_pos: &mut usize,
        limit: usize,
        prev_raw: &mut u32,
        lead: u8,
    ) -> bool {
        let start = *b_pos;
        let c0 = b(0xC0);
        match lead {
            // Korean Already-NFD/NFKD Hangul Jamo (`E1 84..87`) + CJK (`E4..E9`), zero `v2` load!
            0xE1 => {
                while *b_pos + 32 <= limit {
                    let p0 = unsafe { ptr.add(*b_pos) };
                    let p1 = unsafe { ptr.add(*b_pos + 32) };
                    let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
                    let a1 = unsafe { _mm256_loadu_si256(p0.add(1).cast()) };
                    let c0v = unsafe { _mm256_loadu_si256(p1.cast()) };
                    let c1v = unsafe { _mm256_loadu_si256(p1.add(1).cast()) };
                    let ok0 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_cmpeq_epi8(a0, b(0xE1)), in_range_u8(a1, 0x84, 3)),
                        in_range_u8(a0, 0xE4, 5),
                    );
                    let ok1 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_cmpeq_epi8(c0v, b(0xE1)), in_range_u8(c1v, 0x84, 3)),
                        in_range_u8(c0v, 0xE4, 5),
                    );
                    let bad0 = _mm256_andnot_si256(ok0, ge_u8(a0, c0));
                    let bad1 = _mm256_andnot_si256(ok1, ge_u8(c0v, c0));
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
            _ => {}
        }
        *b_pos > start
    }

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    fn find_next_nfd_hit<const COMPAT: bool>(bytes: &[u8], base: &mut usize, limit: usize) -> u32 {
        let hot_8b = hot_table_8b(if COMPAT { HOT_BITS_NFKD } else { HOT_BITS_NFD });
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

                // 2. Sticky 64 B/iter Stage-1 calm-lead bitmap (clears CJK E4..E9, etc.).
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

                // 3. Sticky 64 B/iter single-script Stage-2 loop (`ko` Hangul Jamo, `emoji`).
                let m0 = nonzero_mask(h0);
                let m1 = nonzero_mask(h1);
                let first_lead = if m0 != 0 {
                    unsafe { *ptr.add(b_pos + m0.trailing_zeros() as usize) }
                } else {
                    unsafe { *ptr.add(b_pos + 32 + m1.trailing_zeros() as usize) }
                };
                if scan_sticky_nfd_64::<COMPAT>(ptr, &mut b_pos, limit, &mut prev_raw, first_lead) {
                    continue;
                }

                // 4. General Stage 2 on `(v0, v1)`.
                let (raw0, lg0, v0_1, v0_2) = if m0 != 0 {
                    stage2_nfd_32::<COMPAT>(v0, unsafe { ptr.add(b_pos) }, m0)
                } else {
                    (0, 0, v0, v0)
                };
                let (raw1, lg1, v1_1, v1_2) = if m1 != 0 {
                    stage2_nfd_32::<COMPAT>(v1, unsafe { ptr.add(b_pos + 32) }, m1)
                } else {
                    (0, 0, v1, v1)
                };
                if raw0 != 0 {
                    let f0 = filter_safe_nfd_marks_avx2(ptr, b_pos, v0, v0_1, v0_2, lg0, raw0, prev_raw, raw1);
                    if f0 != 0 {
                        *base = b_pos;
                        return f0;
                    }
                }
                if raw1 != 0 {
                    let f1 = filter_safe_nfd_marks_avx2(ptr, b_pos + 32, v1, v1_1, v1_2, lg1, raw1, raw0, !0u32);
                    if f1 != 0 {
                        if (f1 & 0x1FFF_FFFFu32) == 0 && b_pos + 64 <= limit {
                            prev_raw = raw0;
                            b_pos += 32;
                        } else {
                            *base = b_pos + 32;
                            return f1;
                        }
                    } else {
                        prev_raw = raw1;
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
                let (h, lg, v1, v2) = stage2_nfd_32::<COMPAT>(v0, p, m);
                if h != 0 {
                    let f = filter_safe_nfd_marks_avx2(ptr, b_pos, v0, v1, v2, lg, h, prev_raw, !0u32);
                    if f != 0 {
                        *base = b_pos;
                        return f;
                    }
                }
                h
            } else {
                0
            };
            prev_raw = hit;
            b_pos += 32;
        }

        *base = b_pos;
        0
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn nfd_compat_opt<const COMPAT: bool>(text: &str, out: &mut Option<String>) {
        let decomp_mask = if COMPAT { FLAG_DECOMP | FLAG_COMPAT_DECOMP } else { FLAG_DECOMP };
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
            let mut hit = find_next_nfd_hit::<COMPAT>(bytes, &mut base, limit);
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

        if base < len {
            portable::nfd_from::<COMPAT>(text, base, out, &mut written);
        }

        if let Some(s) = out.as_mut() {
            s.push_str(&text[written..]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn nfd_compat<const COMPAT: bool>(text: &str) -> Cow<'_, str> {
        let mut out: Option<String> = None;
        nfd_compat_opt::<COMPAT>(text, &mut out);
        match out {
            None => Cow::Borrowed(text),
            Some(s) => Cow::Owned(s),
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn nfd_compat_into<const COMPAT: bool>(text: &str, dst: &mut String) {
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        nfd_compat_opt::<COMPAT>(text, &mut out);
        *dst = out.unwrap();
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn is_nfd_compat<const COMPAT: bool>(text: &str) -> bool {
        let decomp_mask = if COMPAT { FLAG_DECOMP | FLAG_COMPAT_DECOMP } else { FLAG_DECOMP };
        let bytes = text.as_bytes();
        let len = bytes.len();
        if len < 34 {
            return portable::is_nfd_from::<COMPAT>(text, 0);
        }

        let limit = len - 34;
        let mut base = 0usize;

        'chunks: loop {
            let mut hit = find_next_nfd_hit::<COMPAT>(bytes, &mut base, limit);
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

        if base < len {
            return portable::is_nfd_from::<COMPAT>(text, base);
        }
        true
    }
}

/// Normalizes `text` to Unicode 18.0 NFC.
///
/// Returns `Cow::Borrowed(text)` with zero allocation whenever `text` is already in NFC.
pub fn nfc(text: &str) -> Cow<'_, str> {
    #[cfg(target_arch = "x86_64")]
    match cpu::level() {
        // SAFETY: `cpu::level()` verified AVX-512F/BW/VL/VBMI or AVX2 via CPUID + XGETBV.
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfc(text) },
        cpu::AVX2 => return unsafe { avx2::nfc_compat::<false>(text) },
        _ => {}
    }
    portable::nfc(text)
}

/// Returns `true` iff `text` is already in Unicode 18.0 NFC.
pub fn is_nfc(text: &str) -> bool {
    #[cfg(target_arch = "x86_64")]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::is_nfc(text) },
        cpu::AVX2 => return unsafe { avx2::is_nfc_compat::<false>(text) },
        _ => {}
    }
    portable::is_nfc(text)
}

/// Normalizes `text` to Unicode 18.0 NFD.
///
/// Returns `Cow::Borrowed(text)` with zero allocation whenever `text` is already in NFD.
pub fn nfd(text: &str) -> Cow<'_, str> {
    #[cfg(target_arch = "x86_64")]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfd(text) },
        cpu::AVX2 => return unsafe { avx2::nfd_compat::<false>(text) },
        _ => {}
    }
    portable::nfd(text)
}

/// Returns `true` iff `text` is already in Unicode 18.0 NFD.
pub fn is_nfd(text: &str) -> bool {
    #[cfg(target_arch = "x86_64")]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::is_nfd(text) },
        cpu::AVX2 => return unsafe { avx2::is_nfd_compat::<false>(text) },
        _ => {}
    }
    portable::is_nfd(text)
}

/// Normalizes `text` to Unicode 18.0 NFKC.
///
/// Returns `Cow::Borrowed(text)` with zero allocation whenever `text` is already in NFKC.
pub fn nfkc(text: &str) -> Cow<'_, str> {
    #[cfg(target_arch = "x86_64")]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfkc(text) },
        cpu::AVX2 => return unsafe { avx2::nfc_compat::<true>(text) },
        _ => {}
    }
    portable::nfkc(text)
}

/// Returns `true` iff `text` is already in Unicode 18.0 NFKC.
pub fn is_nfkc(text: &str) -> bool {
    #[cfg(target_arch = "x86_64")]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::is_nfkc(text) },
        cpu::AVX2 => return unsafe { avx2::is_nfc_compat::<true>(text) },
        _ => {}
    }
    portable::is_nfkc(text)
}

/// Normalizes `text` to Unicode 18.0 NFKD.
///
/// Returns `Cow::Borrowed(text)` with zero allocation whenever `text` is already in NFKD.
pub fn nfkd(text: &str) -> Cow<'_, str> {
    #[cfg(target_arch = "x86_64")]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfkd(text) },
        cpu::AVX2 => return unsafe { avx2::nfd_compat::<true>(text) },
        _ => {}
    }
    portable::nfkd(text)
}

/// Returns `true` iff `text` is already in Unicode 18.0 NFKD.
pub fn is_nfkd(text: &str) -> bool {
    #[cfg(target_arch = "x86_64")]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::is_nfkd(text) },
        cpu::AVX2 => return unsafe { avx2::is_nfd_compat::<true>(text) },
        _ => {}
    }
    portable::is_nfkd(text)
}

/// Appends the Unicode 18.0 NFC form of `text` to `out`, reusing `out`'s allocation.
pub fn nfc_into(text: &str, out: &mut String) {
    #[cfg(target_arch = "x86_64")]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfc_into(text, out) },
        cpu::AVX2 => return unsafe { avx2::nfc_compat_into::<false>(text, out) },
        _ => {}
    }
    portable::nfc_into::<false>(text, out);
}

/// Appends the Unicode 18.0 NFD form of `text` to `out`, reusing `out`'s allocation.
pub fn nfd_into(text: &str, out: &mut String) {
    #[cfg(target_arch = "x86_64")]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfd_into(text, out) },
        cpu::AVX2 => return unsafe { avx2::nfd_compat_into::<false>(text, out) },
        _ => {}
    }
    portable::nfd_into::<false>(text, out);
}

/// Appends the Unicode 18.0 NFKC form of `text` to `out`, reusing `out`'s allocation.
pub fn nfkc_into(text: &str, out: &mut String) {
    #[cfg(target_arch = "x86_64")]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfkc_into(text, out) },
        cpu::AVX2 => return unsafe { avx2::nfc_compat_into::<true>(text, out) },
        _ => {}
    }
    portable::nfc_into::<true>(text, out);
}

/// Appends the Unicode 18.0 NFKD form of `text` to `out`, reusing `out`'s allocation.
pub fn nfkd_into(text: &str, out: &mut String) {
    #[cfg(target_arch = "x86_64")]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfkd_into(text, out) },
        cpu::AVX2 => return unsafe { avx2::nfd_compat_into::<true>(text, out) },
        _ => {}
    }
    portable::nfd_into::<true>(text, out);
}

/// AVX2 `nfc_into`, exposed for differential testing and benchmarking.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub fn nfc_into_avx2(text: &str, out: &mut String) {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfc_compat_into::<false>(text, out) };
    }
    portable::nfc_into::<false>(text, out);
}

/// AVX2 `nfd_into`, exposed for differential testing and benchmarking.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub fn nfd_into_avx2(text: &str, out: &mut String) {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfd_compat_into::<false>(text, out) };
    }
    portable::nfd_into::<false>(text, out);
}

/// AVX2 `nfkc_into`, exposed for differential testing and benchmarking.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub fn nfkc_into_avx2(text: &str, out: &mut String) {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfc_compat_into::<true>(text, out) };
    }
    portable::nfc_into::<true>(text, out);
}

/// AVX2 `nfkd_into`, exposed for differential testing and benchmarking.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub fn nfkd_into_avx2(text: &str, out: &mut String) {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfd_compat_into::<true>(text, out) };
    }
    portable::nfd_into::<true>(text, out);
}

/// Portable `nfc_into`, exposed for differential testing and benchmarking.
#[doc(hidden)]
pub fn nfc_into_portable(text: &str, out: &mut String) {
    portable::nfc_into::<false>(text, out);
}

/// Portable `nfd_into`, exposed for differential testing and benchmarking.
#[doc(hidden)]
pub fn nfd_into_portable(text: &str, out: &mut String) {
    portable::nfd_into::<false>(text, out);
}

/// Portable `nfkc_into`, exposed for differential testing and benchmarking.
#[doc(hidden)]
pub fn nfkc_into_portable(text: &str, out: &mut String) {
    portable::nfc_into::<true>(text, out);
}

/// Portable `nfkd_into`, exposed for differential testing and benchmarking.
#[doc(hidden)]
pub fn nfkd_into_portable(text: &str, out: &mut String) {
    portable::nfd_into::<true>(text, out);
}

/// AVX2 NFC implementation, exposed for differential testing and benchmarking.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub fn nfc_avx2(text: &str) -> Cow<'_, str> {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfc_compat::<false>(text) };
    }
    portable::nfc(text)
}

/// AVX2 `is_nfc`, exposed for differential testing and benchmarking.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub fn is_nfc_avx2(text: &str) -> bool {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::is_nfc_compat::<false>(text) };
    }
    portable::is_nfc(text)
}

/// AVX2 NFD implementation, exposed for differential testing and benchmarking.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub fn nfd_avx2(text: &str) -> Cow<'_, str> {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfd_compat::<false>(text) };
    }
    portable::nfd(text)
}

/// AVX2 `is_nfd`, exposed for differential testing and benchmarking.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub fn is_nfd_avx2(text: &str) -> bool {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::is_nfd_compat::<false>(text) };
    }
    portable::is_nfd(text)
}

/// AVX2 NFKC implementation, exposed for differential testing and benchmarking.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub fn nfkc_avx2(text: &str) -> Cow<'_, str> {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfc_compat::<true>(text) };
    }
    portable::nfkc(text)
}

/// AVX2 `is_nfkc`, exposed for differential testing and benchmarking.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub fn is_nfkc_avx2(text: &str) -> bool {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::is_nfc_compat::<true>(text) };
    }
    portable::is_nfkc(text)
}

/// AVX2 NFKD implementation, exposed for differential testing and benchmarking.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub fn nfkd_avx2(text: &str) -> Cow<'_, str> {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfd_compat::<true>(text) };
    }
    portable::nfkd(text)
}

/// AVX2 `is_nfkd`, exposed for differential testing and benchmarking.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub fn is_nfkd_avx2(text: &str) -> bool {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::is_nfd_compat::<true>(text) };
    }
    portable::is_nfkd(text)
}

/// Portable (non-AVX-512) NFC implementation, exposed for differential testing.
#[doc(hidden)]
pub fn nfc_portable(text: &str) -> Cow<'_, str> {
    portable::nfc(text)
}

/// Portable (non-AVX-512) `is_nfc`, exposed for differential testing.
#[doc(hidden)]
pub fn is_nfc_portable(text: &str) -> bool {
    portable::is_nfc(text)
}

/// Portable (non-AVX-512) NFD implementation, exposed for differential testing.
#[doc(hidden)]
pub fn nfd_portable(text: &str) -> Cow<'_, str> {
    portable::nfd(text)
}

/// Portable (non-AVX-512) `is_nfd`, exposed for differential testing.
#[doc(hidden)]
pub fn is_nfd_portable(text: &str) -> bool {
    portable::is_nfd(text)
}

/// Portable (non-AVX-512) NFKC implementation, exposed for differential testing.
#[doc(hidden)]
pub fn nfkc_portable(text: &str) -> Cow<'_, str> {
    portable::nfkc(text)
}

/// Portable (non-AVX-512) `is_nfkc`, exposed for differential testing.
#[doc(hidden)]
pub fn is_nfkc_portable(text: &str) -> bool {
    portable::is_nfkc(text)
}

/// Portable (non-AVX-512) NFKD implementation, exposed for differential testing.
#[doc(hidden)]
pub fn nfkd_portable(text: &str) -> Cow<'_, str> {
    portable::nfkd(text)
}

/// Portable (non-AVX-512) `is_nfkd`, exposed for differential testing.
#[doc(hidden)]
pub fn is_nfkd_portable(text: &str) -> bool {
    portable::is_nfkd(text)
}
