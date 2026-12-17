//! Unicode 18.0 UAX #15 packed tables (`tables.bin`), lookup helpers, algebraic LUTs, and compile-time proofs.

// Table offsets and dispatch tier constants used exclusively by x86_64 SIMD backends
// stay unreferenced on portable / bare-metal targets.
#![cfg_attr(not(all(target_arch = "x86_64", target_feature = "sse2")), allow(dead_code))]

use crate::portable;

pub(crate) const BIN_LEN: usize = include_bytes!("../tables.bin").len();

#[repr(C, align(64))]
pub(crate) struct Aligned(pub(crate) [u8; BIN_LEN]);

pub(crate) static DATA: Aligned = Aligned(*include_bytes!("../tables.bin"));

pub(crate) const OFF_HOT_LEAD: usize = 0;
pub(crate) const OFF_G: usize = 64;
pub(crate) const OFF_V: usize = 128;
pub(crate) const OFF_LO: usize = 256;
pub(crate) const OFF_LEN: usize = 384;
pub(crate) const OFF_NFD_HOT_LEAD: usize = 512;
pub(crate) const OFF_NFD_G: usize = 576;
pub(crate) const OFF_NFD_V: usize = 640;
pub(crate) const OFF_NFD_LO: usize = 768;
pub(crate) const OFF_NFD_LEN: usize = 896;
pub(crate) const OFF_NFD_HOT_BITS: usize = 1024;
pub(crate) const OFF_NFD_DECOMP_BITS: usize = 2048;
pub(crate) const OFF_NFKC_HOT_LEAD: usize = 3072;
pub(crate) const OFF_NFKC_G: usize = 3136;
pub(crate) const OFF_NFKC_V: usize = 3200;
pub(crate) const OFF_NFKC_LO: usize = 3328;
pub(crate) const OFF_NFKC_LEN: usize = 3456;
pub(crate) const OFF_NFKC_E2_LO: usize = 3584;
pub(crate) const OFF_NFKC_E2_LEN: usize = 3648;
pub(crate) const OFF_NFKC_F0_LO: usize = 3712;
pub(crate) const OFF_NFKC_F0_LEN: usize = 3776;
pub(crate) const OFF_NFKC_HOT_BITS: usize = 3840;
pub(crate) const OFF_NFKC_2B_HOT_BITS: usize = 4864;
pub(crate) const OFF_NFKD_HOT_LEAD: usize = 5120;
pub(crate) const OFF_NFKD_G: usize = 5184;
pub(crate) const OFF_NFKD_V: usize = 5248;
pub(crate) const OFF_NFKD_LO: usize = 5376;
pub(crate) const OFF_NFKD_LEN: usize = 5504;
pub(crate) const OFF_NFKD_E2_LO: usize = 5632;
pub(crate) const OFF_NFKD_E2_LEN: usize = 5696;
pub(crate) const OFF_NFKD_F0_LO: usize = 5760;
pub(crate) const OFF_NFKD_F0_LEN: usize = 5824;
pub(crate) const OFF_NFKD_HOT_BITS: usize = 5888;
pub(crate) const OFF_NFKD_DECOMP_BITS: usize = 6912;
pub(crate) const OFF_NFKD_2B_HOT_BITS: usize = 7936;
pub(crate) const OFF_NFKD_2B_DECOMP_BITS: usize = 8192;
pub(crate) const OFF_META: usize = 8448;
pub(crate) const OFF_HEADER: usize = 8960;
pub(crate) const DECOMP_MPH_LOG_B: u32 = 10;
pub(crate) const DECOMP_MPH_B: usize = 1 << DECOMP_MPH_LOG_B;
pub(crate) const COMPAT_MPH_LOG_B: u32 = 11;
pub(crate) const COMPAT_MPH_B: usize = 1 << COMPAT_MPH_LOG_B;
pub(crate) const MPH_A1: u32 = 0x9E37_79B1;

pub(crate) const OFF_DECOMP_MPH_G: usize = 8992;
pub(crate) const OFF_COMPAT_MPH_G: usize = OFF_DECOMP_MPH_G + DECOMP_MPH_B * 2;
pub(crate) const OFF_COMP_HT: usize = OFF_COMPAT_MPH_G + COMPAT_MPH_B * 2;
pub(crate) const COMP_HT_LEN: usize = 2048;
pub(crate) const OFF_DECOMP_MPH_VALS: usize = OFF_COMP_HT + COMP_HT_LEN * 8;

pub(crate) const PROP_BLOCKS: usize = read_u32_const(OFF_HEADER) as usize;
pub(crate) const N_ROWS: usize = read_u32_const(OFF_HEADER + 4) as usize;
pub(crate) const DECOMP_MPH_LEN: usize = read_u32_const(OFF_HEADER + 8) as usize;
pub(crate) const COMPAT_MPH_LEN: usize = read_u32_const(OFF_HEADER + 12) as usize;
pub(crate) const DECOMP_MPH_A2: u32 = read_u32_const(OFF_HEADER + 16);
pub(crate) const COMPAT_MPH_A2: u32 = read_u32_const(OFF_HEADER + 20);
pub(crate) const UTF8_OVERFLOW_LEN: usize = read_u32_const(OFF_HEADER + 24) as usize;

pub(crate) const OFF_COMPAT_MPH_VALS: usize = OFF_DECOMP_MPH_VALS + DECOMP_MPH_LEN * 8;
pub(crate) const OFF_UTF8_OVERFLOW: usize = OFF_COMPAT_MPH_VALS + COMPAT_MPH_LEN * 8;
pub(crate) const OFF_BLOCK_IDX: usize = OFF_UTF8_OVERFLOW + UTF8_OVERFLOW_LEN;
pub(crate) const OFF_ROWS: usize = OFF_BLOCK_IDX + PROP_BLOCKS * 2;

/// 64-bit mask over UTF-8 lead bytes `0xC0..=0xFF` (`bit = lead & 63`) that are compile-time-proven
/// hard left boundaries for both NFD and NFKD: every code point starting with these leads has
/// `ccc == 0` AND its canonical/compatibility decomposition (if any) starts with `ccc == 0`.
/// Covers `C2..=CB`, `CE..=D1`, `D3..=D5`, `DA`, `DE`, `E4..=E9`, `EB..=EE`, `F1..=F4`.
pub(crate) const HARD_NFD_LEAD_MASK: u64 = (1u64 << 0x02)
    | (1u64 << 0x03)
    | (1u64 << 0x04)
    | (1u64 << 0x05)
    | (1u64 << 0x06)
    | (1u64 << 0x07)
    | (1u64 << 0x08)
    | (1u64 << 0x09)
    | (1u64 << 0x0A)
    | (1u64 << 0x0B)
    | (1u64 << 0x0E)
    | (1u64 << 0x0F)
    | (1u64 << 0x10)
    | (1u64 << 0x11)
    | (1u64 << 0x13)
    | (1u64 << 0x14)
    | (1u64 << 0x15)
    | (1u64 << 0x1A)
    | (1u64 << 0x1E)
    | (1u64 << 0x24)
    | (1u64 << 0x25)
    | (1u64 << 0x26)
    | (1u64 << 0x27)
    | (1u64 << 0x28)
    | (1u64 << 0x29)
    | (1u64 << 0x2B)
    | (1u64 << 0x2C)
    | (1u64 << 0x2D)
    | (1u64 << 0x2E)
    | (1u64 << 0x31)
    | (1u64 << 0x32)
    | (1u64 << 0x33)
    | (1u64 << 0x34);

/// Exact 64-bit mask of NFKC/NFKD-hot code points in `U+2000..=U+203F` (`E2 80 80..BF`).
/// Clears common English curly quotes (`‘ ’ “ ”`) and dashes (`– —`) with zero false positives.
pub(crate) const NFKC_E2_80_BITS: u64 = 0x50D8_8070_0082_07FF;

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
    const fn assert_meta(c: u32, ccc: u8, flags: u8) {
        let m = meta_const(prop_id_const(c));
        assert!(m.0 == ccc && m.1 == flags);
    }

    // 1. All 9 Indic viramas `E0 {A5,A7,A9,AB,AD,AF,B1,B3,B5} 8D` have `ccc=9, qc=Yes, !decomp, !compose_first`.
    let mut v1 = 0xA5u8;
    while v1 <= 0xB5 {
        let m = meta_const(prop_id_const(cp_e0(v1, 0x8D)));
        assert!(m.0 == 9 && m.1 == 0);
        v1 += 2;
    }
    // 1b. Other 6 Indic nuktas `E0 {A6,A8,AA,AC,B0,B2} BC` have `ccc=7, qc=Yes, !decomp, !compose_first`;
    //     Malayalam `E0 B4 {BB,BC}` have `ccc=9, qc=Yes, !decomp, !compose_first`;
    //     4 Indic `ā` vowel signs `E0 {A6,AC,AE,B4} BE` have `ccc=0, QC_MAYBE, !decomp, !compose_first`.
    let mut ev = 0xA6u8;
    while ev <= 0xB4 {
        if ev != 0xAE && ev != 0xB4 {
            let m = meta_const(prop_id_const(cp_e0(ev, 0xBC)));
            assert!(m.0 == 7 && m.1 == 0);
        }
        if ev == 0xA6 || ev == 0xAC || ev == 0xAE || ev == 0xB4 {
            let m = meta_const(prop_id_const(cp_e0(ev, 0xBE)));
            assert!(m.0 == 0 && m.1 == QC_MAYBE);
        }
        ev += 2;
    }
    assert_meta(cp_e0(0xB4, 0xBB), 9, 0);
    assert_meta(cp_e0(0xB4, 0xBC), 9, 0);
    // 1c. All calm code points (`prop_id <= 7`) on Indic even pages `{A6,A8,AA,AC,B0,B2,B4,B6}` have
    //     `prop_id <= 1` (`!decomp, !compat`); on `{A6,AC,B4,B6}` all calm chars have `prop_id == 0`;
    //     on `AE` all calm chars except `94` have `prop_id <= 1` and except `{92,94}` have `prop_id == 0`.
    let mut ev2 = 0xA6u8;
    while ev2 <= 0xB6 {
        let mut x = 0x80u8;
        while x <= 0xBF {
            let pid = prop_id_const(cp_e0(ev2, x));
            if ev2 == 0xB6 {
                assert!(pid == 0);
            } else if pid <= MAX_NFC_CALM_ID {
                if ev2 == 0xAE {
                    if x != 0x94 {
                        assert!(pid <= 1);
                        if x != 0x92 {
                            assert!(pid == 0);
                        }
                    }
                } else {
                    assert!(pid <= 1);
                    if ev2 == 0xA6 || ev2 == 0xAC || ev2 == 0xB4 {
                        assert!(pid == 0);
                    }
                }
            }
            x += 1;
        }
        ev2 += 2;
    }
    // 1d. Sinhala `E0 B7`: only `{8A, 8F, 9F}` are NFC/NFKC-hot; `8A` is `ccc=9, QC_MAYBE`, `8F`/`9F` `ccc=0, QC_MAYBE`.
    //     Bengali `E0 A7`: only `{8D, 97, 9C, 9D, 9F, BE}` are NFC/NFKC-hot.
    assert_meta(cp_e0(0xB7, 0x8A), 9, QC_MAYBE);
    assert_meta(cp_e0(0xB7, 0x8F), 0, QC_MAYBE);
    assert_meta(cp_e0(0xB7, 0x9F), 0, QC_MAYBE);
    let mut sb = 0x80u8;
    while sb <= 0xBF {
        if sb != 0x8A && sb != 0x8F && sb != 0x9F {
            assert!(prop_id_const(cp_e0(0xB7, sb)) <= MAX_NFKC_CALM_ID);
        }
        if sb != 0x8D && sb != 0x97 && sb != 0x9C && sb != 0x9D && sb != 0x9F && sb != 0xBE {
            assert!(prop_id_const(cp_e0(0xA7, sb)) <= MAX_NFKC_CALM_ID);
        }
        sb += 1;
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
    // 4b. Lao `U+0E80..=0x0EFF` (`E0 BA/BB ..`): structural mirror of Thai (`BA B8..BA` ccc <= 118,
    //     `BB 88..8B` ccc == 122; compat decomp only on `0EB3, 0EDC, 0EDD`).
    let mut lc = 0x0E80u32;
    while lc <= 0x0EFF {
        let m = meta_const(prop_id_const(lc));
        if lc == 0x0EB3 || lc == 0x0EDC || lc == 0x0EDD {
            assert!(m.0 == 0 && m.1 == FLAG_COMPAT_DECOMP);
        } else {
            assert!(m.1 == 0);
        }
        if lc >= 0x0EB8 && lc <= 0x0EBA {
            assert!(m.0 > 0 && m.0 <= 118);
        } else if lc >= 0x0EC8 && lc <= 0x0ECB {
            assert!(m.0 == 122);
        } else {
            assert!(m.0 == 0);
        }
        lc += 1;
    }
    // 4c. Myanmar (`E1 80..81`) and Khmer (`E1 9E..9F`) safe-mark properties:
    assert_meta(cp_3b(0xE1, 0x80, 0xB7), 7, 0);
    assert_meta(cp_3b(0xE1, 0x80, 0xB9), 9, 0);
    assert_meta(cp_3b(0xE1, 0x80, 0xBA), 9, 0);
    assert_meta(cp_3b(0xE1, 0x9F, 0x92), 9, 0);
    let mut mx = 0x80u8;
    while mx <= 0xBF {
        assert!(prop_id_const(cp_3b(0xE1, 0x81, mx)) == 0);
        assert!(prop_id_const(cp_3b(0xE1, 0x9E, mx)) == 0);
        if mx != 0x92 && mx != 0x9D {
            assert!(prop_id_const(cp_3b(0xE1, 0x9F, mx)) == 0);
        }
        let pid80 = prop_id_const(cp_3b(0xE1, 0x80, mx));
        if mx != 0xAE && mx != 0xB7 && mx != 0xB9 && mx != 0xBA {
            assert!(pid80 <= MAX_NFKC_CALM_ID);
            if mx != 0xA6 {
                assert!(pid80 <= 1);
            }
        }
        mx += 1;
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
        // NFD & NFKD: D0 >= 90 && != 99 && != B9; D1 < 90
        if b1 >= 0x90 && (b1 & 0xDF) != 0x99 {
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
        // Greek `CE`/`CF`, Hebrew `D7`, Persian/Urdu `DB`:
        if b1 != 0x87 {
            assert!(is_nfc_calm_c(cp_2b(0xCE, b1)));
        }
        if b1 >= 0x88 {
            assert!(is_nfkc_calm_c(cp_2b(0xCE, b1)));
        }
        if b1.wrapping_sub(0x91) <= 0x18 || b1 >= 0xB1 {
            assert!(is_nfd_calm_c(cp_2b(0xCE, b1)) && is_nfkd_calm_c(cp_2b(0xCE, b1)));
        }
        if b1 < 0x90 {
            assert!(is_nfkc_calm_c(cp_2b(0xCF, b1)));
        }
        if b1 < 0x8A {
            assert!(is_nfd_calm_c(cp_2b(0xCF, b1)) && is_nfkd_calm_c(cp_2b(0xCF, b1)));
        }
        if b1 >= 0x8A {
            assert!(
                is_nfc_calm_c(cp_2b(0xD7, b1))
                    && is_nfkc_calm_c(cp_2b(0xD7, b1))
                    && is_nfd_calm_c(cp_2b(0xD7, b1))
                    && is_nfkd_calm_c(cp_2b(0xD7, b1))
            );
        }
        if b1.wrapping_sub(0x96) > 0x17 {
            assert!(is_nfc_calm_c(cp_2b(0xDB, b1)) && is_nfkc_calm_c(cp_2b(0xDB, b1)));
        }
        if b1.wrapping_sub(0x83) <= 0x0F || b1 >= 0xAE {
            assert!(is_nfd_calm_c(cp_2b(0xDB, b1)) && is_nfkd_calm_c(cp_2b(0xDB, b1)));
        }
        b1 += 1;
    }

    // 8a2. All 10 Indic/Sinhala even & odd pages (`E0 A4..B7`) and `E1` scripts (Georgian, Ethiopic, Vietnamese):
    let mut ib = 0xA4u8;
    while ib <= 0xB6 {
        let mut x = 0x80u8;
        while x <= 0xBF {
            let even_bad =
                x == 0xBC || x == 0xBE || (ib == 0xA8 && (x == 0xB3 || x == 0xB6)) || (ib == 0xB4 && x == 0xBB);
            if !even_bad {
                assert!(is_nfc_calm_c(cp_e0(ib, x)) && is_nfkc_calm_c(cp_e0(ib, x)));
                if ib != 0xA4 && ib != 0xAE {
                    assert!(is_nfd_calm_c(cp_e0(ib, x)) && is_nfkd_calm_c(cp_e0(ib, x)));
                }
            }
            let odd = ib + 1;
            if odd <= 0xB5 {
                let odd_ok = (x < 0x8D && !(odd == 0xB3 && x == 0x82))
                    || (x >= 0x8E && x <= 0x90)
                    || (x >= 0xA0 && !(odd == 0xA7 && x == 0xBE));
                if odd_ok {
                    assert!(is_nfc_calm_c(cp_e0(odd, x)) && is_nfkc_calm_c(cp_e0(odd, x)));
                }
                let odd_nfd_ok = (x >= 0x81 && x <= 0x86 && !(odd == 0xB3 && x == 0x82))
                    || (x >= 0x8E && x <= 0x90)
                    || (x >= 0xA0 && !(odd == 0xA7 && x == 0xBE));
                if odd_nfd_ok {
                    assert!(is_nfd_calm_c(cp_e0(odd, x)) && is_nfkd_calm_c(cp_e0(odd, x)));
                }
            }
            x += 1;
        }
        ib += 2;
    }
    let mut ex = 0x80u8;
    while ex <= 0xBF {
        // Georgian `E1 82` (`!= 8D`), `E1 83` (NFKC `!= BC`)
        if ex != 0x8D {
            assert!(
                is_nfc_calm_c(cp_3b(0xE1, 0x82, ex))
                    && is_nfkc_calm_c(cp_3b(0xE1, 0x82, ex))
                    && is_nfd_calm_c(cp_3b(0xE1, 0x82, ex))
                    && is_nfkd_calm_c(cp_3b(0xE1, 0x82, ex))
            );
        }
        assert!(is_nfc_calm_c(cp_3b(0xE1, 0x83, ex)) && is_nfd_calm_c(cp_3b(0xE1, 0x83, ex)));
        if ex != 0xBC {
            assert!(is_nfkc_calm_c(cp_3b(0xE1, 0x83, ex)) && is_nfkd_calm_c(cp_3b(0xE1, 0x83, ex)));
        }
        // Ethiopic `E1 88..8C` (all 320 calm in all 4 forms) & `E1 8D` (`outside 9D..9F`)
        let mut eb = 0x88u8;
        while eb <= 0x8C {
            assert!(prop_id_const(cp_3b(0xE1, eb, ex)) == 0);
            eb += 1;
        }
        if ex.wrapping_sub(0x9D) > 2 {
            assert!(prop_id_const(cp_3b(0xE1, 0x8D, ex)) == 0);
        }
        // Vietnamese / Latin Extended Additional `E1 B8..BB` (all NFC-calm; NFKC excludes `BA {9A,9B}`)
        let mut vb = 0xB8u8;
        while vb <= 0xBB {
            assert!(is_nfc_calm_c(cp_3b(0xE1, vb, ex)));
            if !(vb == 0xBA && (ex == 0x9A || ex == 0x9B)) {
                assert!(is_nfkc_calm_c(cp_3b(0xE1, vb, ex)));
            }
            vb += 1;
        }
        ex += 1;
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
            assert!(crate::portable::hot_stage1_nfc::<false>(w) == 0);
            assert!(crate::portable::hot_stage1_nfc::<true>(w) == 0);
            assert!(crate::portable::hot_stage1_nfd::<false>(w) == 0);
            assert!(crate::portable::hot_stage1_nfd::<true>(w) == 0);
        } else {
            // Lead bytes (`0xC0..=0xFF`): zero false negatives against `HOT_BITS_*`!
            let h_nfc = crate::portable::hot_stage1_nfc::<false>(w);
            let h_nfkc = crate::portable::hot_stage1_nfc::<true>(w);
            let h_nfd = crate::portable::hot_stage1_nfd::<false>(w);
            let h_nfkd = crate::portable::hot_stage1_nfd::<true>(w);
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

pub(crate) const fn hot_bits_const(off: usize) -> u64 {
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

pub(crate) const HOT_BITS_NFC: u64 = hot_bits_const(OFF_HOT_LEAD);
pub(crate) const HOT_BITS_NFD: u64 = hot_bits_const(OFF_NFD_HOT_LEAD);
pub(crate) const HOT_BITS_NFKC: u64 = hot_bits_const(OFF_NFKC_HOT_LEAD);
pub(crate) const HOT_BITS_NFKD: u64 = hot_bits_const(OFF_NFKD_HOT_LEAD);

mod algebra;
pub(crate) use algebra::*;

pub(crate) const fn read_u32_const(off: usize) -> u32 {
    let b = &DATA.0;
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

// Hangul algorithmic constants (Unicode Standard §3.12).
pub(crate) const S_BASE: u32 = 0xAC00;
pub(crate) const L_BASE: u32 = 0x1100;
pub(crate) const V_BASE: u32 = 0x1161;
pub(crate) const T_BASE: u32 = 0x11A7;
pub(crate) const L_COUNT: u32 = 19;
pub(crate) const V_COUNT: u32 = 21;
pub(crate) const T_COUNT: u32 = 28;
pub(crate) const N_COUNT: u32 = V_COUNT * T_COUNT; // 588
pub(crate) const S_COUNT: u32 = L_COUNT * N_COUNT; // 11172

/// Dispatch level of a dirty run's caller (its `TIER` parameter): picks the Hangul kernels it may use.
pub(crate) const TIER_PORTABLE: u8 = 0;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) const TIER_AVX2: u8 = 1;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) const TIER_WIDE: u8 = 2;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
pub(crate) const TIER_NEON: u8 = 3;

pub(crate) const QC_MAYBE: u8 = 1;
pub(crate) const QC_NO: u8 = 2;
pub(crate) const FLAG_DECOMP: u8 = 4;
pub(crate) const FLAG_COMPOSE_FIRST: u8 = 8;
pub(crate) const FLAG_COMPAT_DECOMP: u8 = 16;

/// Inline 64-bit UTF-8 MPH entry bit layout (shared by `decomp_mph` and `compat_mph`):
/// - bits `0..48`: up to 6 raw UTF-8 bytes (LE), or when `len_tag == 7`:
///   - bits `0..16`: byte offset into `OFF_UTF8_OVERFLOW`
///   - bits `16..24`: actual UTF-8 byte length (`7..=33`)
/// - bits `48..51`: `len_tag` (`1..=6` inline UTF-8 byte length, `7` = overflow escape)
/// - bit `51` (`MPH_ANY_CCC_NZ`): `1` iff any code point in the decomposition has `ccc != 0`
/// - bits `52..60`: `last_ccc` (`u8`, CCC of final code point)
/// - bit `60` (`MPH_FIRST_CCC_NZ`): `1` iff first code point has `ccc != 0`
/// - bit `61` (`MPH_LEFT_RESET`): compat `ccc(d_0) == 0 && NFC_QC(d_0) == Yes`
/// - bit `62` (`MPH_ALREADY_NFC`): compat flattened NFKD sequence is already in NFC
pub(crate) const MPH_ANY_CCC_NZ: u64 = 1 << 51;
pub(crate) const MPH_FIRST_CCC_NZ: u64 = 1 << 60;
pub(crate) const MPH_LEFT_RESET: u64 = 1 << 61;
pub(crate) const MPH_ALREADY_NFC: u64 = 1 << 62;

pub(crate) const fn read_u16_const(off: usize) -> u16 {
    let b = &DATA.0;
    u16::from_le_bytes([b[off], b[off + 1]])
}

pub(crate) const fn read_u64_const(off: usize) -> u64 {
    let b = &DATA.0;
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Calm `prop_id` layout:
/// - `0..=3`: NFKC-calm AND NFC-calm (`ccc == 0, NFC_QC == Yes, !compat_decomp`):
///   - bit 0 (`1`): `compose_first`
///   - bit 1 (`2`): `has_canon_decomp`
/// - `4..=7`: NFC-calm ONLY (`ccc == 0, NFC_QC == Yes, compat_decomp -> NFKC_QC == No`):
///   - bit 0 (`1`): `compose_first`
///   - bit 1 (`2`): `has_canon_decomp`
///   - bit 2 (`4`): `has_compat_decomp`
/// - `>= 8`: non-NFC-calm (`ccc != 0 || NFC_QC != Yes`).
pub(crate) const MAX_NFKC_CALM_ID: u8 = 3;
pub(crate) const MAX_NFC_CALM_ID: u8 = 7;

#[inline(always)]
pub(crate) fn read_u16(off: usize) -> u16 {
    // SAFETY: callers only pass valid, in-bounds offsets into `DATA.0`.
    let p = unsafe { DATA.0.as_ptr().add(off) };
    u16::from_le_bytes(unsafe { *(p as *const [u8; 2]) })
}

#[inline(always)]
pub(crate) fn read_u64(off: usize) -> u64 {
    // SAFETY: callers only pass valid, in-bounds offsets into `DATA.0`.
    let p = unsafe { DATA.0.as_ptr().add(off) };
    u64::from_le_bytes(unsafe { *(p as *const [u8; 8]) })
}

#[inline(always)]
pub(crate) fn prop_id(c: u32) -> u8 {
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
pub(crate) fn prop_meta(id: u8) -> (u8, u8) {
    let off = OFF_META + (id as usize) * 2;
    // SAFETY: `id <= 255`, `OFF_META + 512 <= BIN_LEN`.
    unsafe { (*DATA.0.get_unchecked(off), *DATA.0.get_unchecked(off + 1)) }
}

/// Looks up the non-Hangul primary composition `(a, b) -> composed`.
#[inline(always)]
pub(crate) fn compose_table(a: u32, b: u32) -> Option<u32> {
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
pub(crate) fn compose_pair(a: u32, b: u32) -> Option<u32> {
    if a >= L_BASE {
        let l_idx = a.wrapping_sub(L_BASE);
        if l_idx < L_COUNT {
            let v_idx = b.wrapping_sub(V_BASE);
            if v_idx < V_COUNT {
                return Some(S_BASE + (l_idx * V_COUNT + v_idx) * T_COUNT);
            }
        }
        let s_idx = a.wrapping_sub(S_BASE);
        if s_idx < S_COUNT && s_idx.is_multiple_of(T_COUNT) {
            let t_idx = b.wrapping_sub(T_BASE);
            if t_idx > 0 && t_idx < T_COUNT {
                return Some(a + t_idx);
            }
        }
    }
    compose_table(a, b)
}

/// Keyless Minimal Perfect Hash lookup for non-Hangul canonical decompositions.
///
/// Caller must ensure `cp` has a non-Hangul canonical decomposition (`(flags & FLAG_DECOMP) != 0`
/// and `cp` outside Hangul `0xAC00..=0xD7A3`). Returns the packed 64-bit inline UTF-8 entry.
#[inline(always)]
pub(crate) fn decomp_mph(cp: u32) -> u64 {
    let h1 = (cp.wrapping_mul(MPH_A1) >> (32 - DECOMP_MPH_LOG_B)) as usize;
    let h2 = (((cp.wrapping_mul(DECOMP_MPH_A2) as u64) * (DECOMP_MPH_LEN as u64)) >> 32) as usize;
    let s = h2 + read_u16(OFF_DECOMP_MPH_G + h1 * 2) as usize;
    let slot = if s >= DECOMP_MPH_LEN { s - DECOMP_MPH_LEN } else { s };
    read_u64(OFF_DECOMP_MPH_VALS + slot * 8)
}

/// Keyless Minimal Perfect Hash lookup for compatibility (NFKD) decompositions whose output differs
/// from canonical decomposition.
///
/// Caller must ensure `(flags & FLAG_COMPAT_DECOMP) != 0`. Returns the packed 64-bit inline UTF-8
/// entry including `MPH_LEFT_RESET` and `MPH_ALREADY_NFC`.
#[inline(always)]
pub(crate) fn compat_mph(cp: u32) -> u64 {
    let h1 = (cp.wrapping_mul(MPH_A1) >> (32 - COMPAT_MPH_LOG_B)) as usize;
    let h2 = (((cp.wrapping_mul(COMPAT_MPH_A2) as u64) * (COMPAT_MPH_LEN as u64)) >> 32) as usize;
    let s = h2 + read_u16(OFF_COMPAT_MPH_G + h1 * 2) as usize;
    let slot = if s >= COMPAT_MPH_LEN { s - COMPAT_MPH_LEN } else { s };
    read_u64(OFF_COMPAT_MPH_VALS + slot * 8)
}

/// Returns the overflow UTF-8 byte slice for a `len_tag == 7` MPH entry.
#[inline(always)]
pub(crate) fn mph_overflow_slice(word: u64) -> &'static [u8] {
    let off = (word & 0xFFFF) as usize;
    let len = ((word >> 16) & 0xFF) as usize;
    &DATA.0[OFF_UTF8_OVERFLOW + off..OFF_UTF8_OVERFLOW + off + len]
}
