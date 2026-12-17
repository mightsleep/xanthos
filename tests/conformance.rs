mod common;

use std::fs;
use std::path::Path;

use common::{check_both, check_both_nfd, check_both_nfkc, check_both_nfkd, parse_codepoints, require_nextest};
use icu_normalizer::{ComposingNormalizer, DecomposingNormalizer};
use xanthos::{nfc, nfc_portable, nfd, nfd_portable, nfkc, nfkc_portable, nfkd, nfkd_portable};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use xanthos::{nfc_avx2, nfd_avx2, nfkc_avx2, nfkd_avx2};

#[test]
fn must_run_under_nextest() {
    require_nextest();
}

#[test]
fn unicode_18_normalization_test_txt() {
    let env_path = std::env::var_os("XANTHOS_NORMALIZATION_TEST").map(std::path::PathBuf::from);
    let path = env_path
        .as_deref()
        .unwrap_or_else(|| Path::new("ucd/NormalizationTest.txt"));
    if !path.exists() {
        assert!(
            env_path.is_none(),
            "XANTHOS_NORMALIZATION_TEST points to missing file: {}",
            path.display()
        );
        return;
    }
    let content = fs::read_to_string(path).unwrap();
    let mut tested = 0usize;
    let mut part1_listed = vec![false; 0x11_0000];
    let mut in_part1 = false;

    for (lineno, raw_line) in content.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("@Part1") {
            in_part1 = true;
            continue;
        }
        if line.starts_with('@') {
            in_part1 = false;
            continue;
        }
        let cols: Vec<&str> = line.split(';').collect();
        assert!(cols.len() >= 5, "bad line {}: {raw_line}", lineno + 1);
        let c1 = parse_codepoints(cols[0]);
        let c2 = parse_codepoints(cols[1]);
        let c3 = parse_codepoints(cols[2]);
        let c4 = parse_codepoints(cols[3]);
        let c5 = parse_codepoints(cols[4]);

        if in_part1 {
            let mut it = c1.chars();
            if let (Some(ch), None) = (it.next(), it.next()) {
                part1_listed[ch as usize] = true;
            }
        }

        // UAX #15 conformance invariants for ALL FOUR FORMS (NFC, NFD, NFKC, NFKD):
        //   c2 == toNFC(c1) == toNFC(c2) == toNFC(c3), c4 == toNFC(c4) == toNFC(c5)
        //   c3 == toNFD(c1) == toNFD(c2) == toNFD(c3), c5 == toNFD(c4) == toNFD(c5)
        //   c4 == toNFKC(c1) == toNFKC(c2) == toNFKC(c3) == toNFKC(c4) == toNFKC(c5)
        //   c5 == toNFKD(c1) == toNFKD(c2) == toNFKD(c3) == toNFKD(c4) == toNFKD(c5)
        let tag = format!("line {}", lineno + 1);
        check_both(&c1, &c2, &format!("{tag} c1"));
        check_both(&c2, &c2, &format!("{tag} c2"));
        check_both(&c3, &c2, &format!("{tag} c3"));
        check_both(&c4, &c4, &format!("{tag} c4"));
        check_both(&c5, &c4, &format!("{tag} c5"));

        check_both_nfd(&c1, &c3, &format!("{tag} c1"));
        check_both_nfd(&c2, &c3, &format!("{tag} c2"));
        check_both_nfd(&c3, &c3, &format!("{tag} c3"));
        check_both_nfd(&c4, &c5, &format!("{tag} c4"));
        check_both_nfd(&c5, &c5, &format!("{tag} c5"));

        check_both_nfkc(&c1, &c4, &format!("{tag} c1"));
        check_both_nfkc(&c2, &c4, &format!("{tag} c2"));
        check_both_nfkc(&c3, &c4, &format!("{tag} c3"));
        check_both_nfkc(&c4, &c4, &format!("{tag} c4"));
        check_both_nfkc(&c5, &c4, &format!("{tag} c5"));

        check_both_nfkd(&c1, &c5, &format!("{tag} c1"));
        check_both_nfkd(&c2, &c5, &format!("{tag} c2"));
        check_both_nfkd(&c3, &c5, &format!("{tag} c3"));
        check_both_nfkd(&c4, &c5, &format!("{tag} c4"));
        check_both_nfkd(&c5, &c5, &format!("{tag} c5"));

        // Also test crossing the 64-byte AVX-512 chunk boundary!
        if tested.is_multiple_of(7) {
            let icu = ComposingNormalizer::new_nfc();
            let icu_d = DecomposingNormalizer::new_nfd();
            let icu_kc = ComposingNormalizer::new_nfkc();
            let icu_kd = DecomposingNormalizer::new_nfkd();
            for pad in [30usize, 31, 32, 33, 62, 63, 64, 65] {
                let prefix = " ".repeat(pad);
                let suffix = " ".repeat(70);
                let s1 = format!("{prefix}{c1}{suffix}");
                check_both(&s1, &icu.normalize(&s1), &format!("{tag} c1 pad={pad}"));
                check_both_nfd(&s1, &icu_d.normalize(&s1), &format!("{tag} c1 nfd pad={pad}"));
                check_both_nfkc(&s1, &icu_kc.normalize(&s1), &format!("{tag} c1 nfkc pad={pad}"));
                check_both_nfkd(&s1, &icu_kd.normalize(&s1), &format!("{tag} c1 nfkd pad={pad}"));
                let s3 = format!("{prefix}{c3}{suffix}");
                check_both(&s3, &icu.normalize(&s3), &format!("{tag} c3 pad={pad}"));
                check_both_nfd(&s3, &icu_d.normalize(&s3), &format!("{tag} c3 nfd pad={pad}"));
                check_both_nfkc(&s3, &icu_kc.normalize(&s3), &format!("{tag} c3 nfkc pad={pad}"));
                check_both_nfkd(&s3, &icu_kd.normalize(&s3), &format!("{tag} c3 nfkd pad={pad}"));
            }
        }
        tested += 1;
    }
    assert!(tested > 18_000, "unexpectedly few NormalizationTest lines: {tested}");

    // Part 1 requirement: every code point X not listed in Part 1 must satisfy NFC == NFD == NFKC == NFKD == X.
    for cp in 0..=0x10_FFFFu32 {
        let Some(ch) = char::from_u32(cp) else { continue };
        if !part1_listed[cp as usize] {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            check_both(s, s, &format!("unlisted U+{cp:04X}"));
            check_both_nfd(s, s, &format!("unlisted U+{cp:04X}"));
            check_both_nfkc(s, s, &format!("unlisted U+{cp:04X}"));
            check_both_nfkd(s, s, &format!("unlisted U+{cp:04X}"));
        }
    }
}

#[test]
fn all_unicode_scalar_values_vs_icu() {
    let icu = ComposingNormalizer::new_nfc();
    let icu_d = DecomposingNormalizer::new_nfd();
    let icu_kc = ComposingNormalizer::new_nfkc();
    let icu_kd = DecomposingNormalizer::new_nfkd();
    let mut big = String::with_capacity(4_500_000);
    let mut buf = [0u8; 4];
    for cp in 0..=0x10_FFFFu32 {
        let Some(ch) = char::from_u32(cp) else { continue };
        let s = ch.encode_utf8(&mut buf);
        check_both(s, &icu.normalize(s), &format!("U+{cp:04X}"));
        check_both_nfd(s, &icu_d.normalize(s), &format!("U+{cp:04X}"));
        check_both_nfkc(s, &icu_kc.normalize(s), &format!("U+{cp:04X}"));
        check_both_nfkd(s, &icu_kd.normalize(s), &format!("U+{cp:04X}"));
        big.push(ch);
        if cp % 3 == 0 {
            big.push(' ');
        }
    }
    let expected_big = icu.normalize(&big);
    assert_eq!(
        nfc(&big).as_ref(),
        expected_big.as_ref(),
        "default NFC mismatch on all-scalar concat"
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    assert_eq!(
        nfc_avx2(&big).as_ref(),
        expected_big.as_ref(),
        "avx2 NFC mismatch on all-scalar concat"
    );
    assert_eq!(
        nfc_portable(&big).as_ref(),
        expected_big.as_ref(),
        "portable NFC mismatch on all-scalar concat"
    );

    let expected_big_d = icu_d.normalize(&big);
    assert_eq!(
        nfd(&big).as_ref(),
        expected_big_d.as_ref(),
        "default NFD mismatch on all-scalar concat"
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    assert_eq!(
        nfd_avx2(&big).as_ref(),
        expected_big_d.as_ref(),
        "avx2 NFD mismatch on all-scalar concat"
    );
    assert_eq!(
        nfd_portable(&big).as_ref(),
        expected_big_d.as_ref(),
        "portable NFD mismatch on all-scalar concat"
    );

    let expected_big_kc = icu_kc.normalize(&big);
    assert_eq!(
        nfkc(&big).as_ref(),
        expected_big_kc.as_ref(),
        "default NFKC mismatch on all-scalar concat"
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    assert_eq!(
        nfkc_avx2(&big).as_ref(),
        expected_big_kc.as_ref(),
        "avx2 NFKC mismatch on all-scalar concat"
    );
    assert_eq!(
        nfkc_portable(&big).as_ref(),
        expected_big_kc.as_ref(),
        "portable NFKC mismatch on all-scalar concat"
    );

    let expected_big_kd = icu_kd.normalize(&big);
    assert_eq!(
        nfkd(&big).as_ref(),
        expected_big_kd.as_ref(),
        "default NFKD mismatch on all-scalar concat"
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    assert_eq!(
        nfkd_avx2(&big).as_ref(),
        expected_big_kd.as_ref(),
        "avx2 NFKD mismatch on all-scalar concat"
    );
    assert_eq!(
        nfkd_portable(&big).as_ref(),
        expected_big_kd.as_ref(),
        "portable NFKD mismatch on all-scalar concat"
    );
}
