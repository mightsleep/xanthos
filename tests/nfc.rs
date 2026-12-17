use std::borrow::Cow;
use std::fs;
use std::path::Path;

use icu_normalizer::{ComposingNormalizer, DecomposingNormalizer};
use xanthos::{
    is_nfc, is_nfc_portable, is_nfd, is_nfd_portable, is_nfkc, is_nfkc_portable, is_nfkd, is_nfkd_portable, nfc,
    nfc_portable, nfd, nfd_portable, nfkc, nfkc_portable, nfkd, nfkd_portable,
};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use xanthos::{is_nfc_avx2, is_nfd_avx2, is_nfkc_avx2, is_nfkd_avx2, nfc_avx2, nfd_avx2, nfkc_avx2, nfkd_avx2};

fn parse_codepoints(field: &str) -> String {
    field
        .split_whitespace()
        .map(|hex| char::from_u32(u32::from_str_radix(hex, 16).unwrap()).unwrap())
        .collect()
}

fn check_both(s: &str, expected: &str, ctx: &str) {
    let w = nfc(s);
    let p = nfc_portable(s);
    assert_eq!(w.as_ref(), expected, "default NFC mismatch on {ctx}: input={s:?}");
    assert_eq!(p.as_ref(), expected, "portable NFC mismatch on {ctx}: input={s:?}");
    let already = s == expected;
    assert_eq!(is_nfc(s), already, "default is_nfc mismatch on {ctx}: input={s:?}");
    assert_eq!(
        is_nfc_portable(s),
        already,
        "portable is_nfc mismatch on {ctx}: input={s:?}"
    );
    if already {
        assert!(
            matches!(w, Cow::Borrowed(_)),
            "default NFC allocated on already-NFC {ctx}: input={s:?}"
        );
        assert!(
            matches!(p, Cow::Borrowed(_)),
            "portable NFC allocated on already-NFC {ctx}: input={s:?}"
        );
    } else {
        assert!(matches!(w, Cow::Owned(_)), "default NFC borrowed on dirty {ctx}");
        assert!(matches!(p, Cow::Owned(_)), "portable NFC borrowed on dirty {ctx}");
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        let a = nfc_avx2(s);
        assert_eq!(a.as_ref(), expected, "avx2 NFC mismatch on {ctx}: input={s:?}");
        assert_eq!(is_nfc_avx2(s), already, "avx2 is_nfc mismatch on {ctx}: input={s:?}");
        assert_eq!(matches!(a, Cow::Borrowed(_)), already, "avx2 NFC Cow mismatch on {ctx}");
    }
}

fn check_both_nfd(s: &str, expected: &str, ctx: &str) {
    let w = nfd(s);
    let p = nfd_portable(s);
    assert_eq!(w.as_ref(), expected, "default NFD mismatch on {ctx}: input={s:?}");
    assert_eq!(p.as_ref(), expected, "portable NFD mismatch on {ctx}: input={s:?}");
    let already = s == expected;
    assert_eq!(is_nfd(s), already, "default is_nfd mismatch on {ctx}: input={s:?}");
    assert_eq!(
        is_nfd_portable(s),
        already,
        "portable is_nfd mismatch on {ctx}: input={s:?}"
    );
    if already {
        assert!(
            matches!(w, Cow::Borrowed(_)),
            "default NFD allocated on already-NFD {ctx}: input={s:?}"
        );
        assert!(
            matches!(p, Cow::Borrowed(_)),
            "portable NFD allocated on already-NFD {ctx}: input={s:?}"
        );
    } else {
        assert!(matches!(w, Cow::Owned(_)), "default NFD borrowed on dirty {ctx}");
        assert!(matches!(p, Cow::Owned(_)), "portable NFD borrowed on dirty {ctx}");
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        let a = nfd_avx2(s);
        assert_eq!(a.as_ref(), expected, "avx2 NFD mismatch on {ctx}: input={s:?}");
        assert_eq!(is_nfd_avx2(s), already, "avx2 is_nfd mismatch on {ctx}: input={s:?}");
        assert_eq!(matches!(a, Cow::Borrowed(_)), already, "avx2 NFD Cow mismatch on {ctx}");
    }
}

fn check_both_nfkc(s: &str, expected: &str, ctx: &str) {
    let w = nfkc(s);
    let p = nfkc_portable(s);
    assert_eq!(w.as_ref(), expected, "default NFKC mismatch on {ctx}: input={s:?}");
    assert_eq!(p.as_ref(), expected, "portable NFKC mismatch on {ctx}: input={s:?}");
    let already = s == expected;
    assert_eq!(is_nfkc(s), already, "default is_nfkc mismatch on {ctx}: input={s:?}");
    assert_eq!(
        is_nfkc_portable(s),
        already,
        "portable is_nfkc mismatch on {ctx}: input={s:?}"
    );
    if already {
        assert!(
            matches!(w, Cow::Borrowed(_)),
            "default NFKC allocated on already-NFKC {ctx}: input={s:?}"
        );
        assert!(
            matches!(p, Cow::Borrowed(_)),
            "portable NFKC allocated on already-NFKC {ctx}: input={s:?}"
        );
    } else {
        assert!(matches!(w, Cow::Owned(_)), "default NFKC borrowed on dirty {ctx}");
        assert!(matches!(p, Cow::Owned(_)), "portable NFKC borrowed on dirty {ctx}");
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        let a = nfkc_avx2(s);
        assert_eq!(a.as_ref(), expected, "avx2 NFKC mismatch on {ctx}: input={s:?}");
        assert_eq!(is_nfkc_avx2(s), already, "avx2 is_nfkc mismatch on {ctx}: input={s:?}");
        assert_eq!(
            matches!(a, Cow::Borrowed(_)),
            already,
            "avx2 NFKC Cow mismatch on {ctx}"
        );
    }
}

fn check_both_nfkd(s: &str, expected: &str, ctx: &str) {
    let w = nfkd(s);
    let p = nfkd_portable(s);
    assert_eq!(w.as_ref(), expected, "default NFKD mismatch on {ctx}: input={s:?}");
    assert_eq!(p.as_ref(), expected, "portable NFKD mismatch on {ctx}: input={s:?}");
    let already = s == expected;
    assert_eq!(is_nfkd(s), already, "default is_nfkd mismatch on {ctx}: input={s:?}");
    assert_eq!(
        is_nfkd_portable(s),
        already,
        "portable is_nfkd mismatch on {ctx}: input={s:?}"
    );
    if already {
        assert!(
            matches!(w, Cow::Borrowed(_)),
            "default NFKD allocated on already-NFKD {ctx}: input={s:?}"
        );
        assert!(
            matches!(p, Cow::Borrowed(_)),
            "portable NFKD allocated on already-NFKD {ctx}: input={s:?}"
        );
    } else {
        assert!(matches!(w, Cow::Owned(_)), "default NFKD borrowed on dirty {ctx}");
        assert!(matches!(p, Cow::Owned(_)), "portable NFKD borrowed on dirty {ctx}");
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        let a = nfkd_avx2(s);
        assert_eq!(a.as_ref(), expected, "avx2 NFKD mismatch on {ctx}: input={s:?}");
        assert_eq!(is_nfkd_avx2(s), already, "avx2 is_nfkd mismatch on {ctx}: input={s:?}");
        assert_eq!(
            matches!(a, Cow::Borrowed(_)),
            already,
            "avx2 NFKD Cow mismatch on {ctx}"
        );
    }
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
        if tested % 7 == 0 {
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

#[test]
fn corpus_ten_scripts_original_and_nfd_vs_icu() {
    let icu_nfc = ComposingNormalizer::new_nfc();
    let icu_nfd = DecomposingNormalizer::new_nfd();
    let icu_nfkc = ComposingNormalizer::new_nfkc();
    let icu_nfkd = DecomposingNormalizer::new_nfkd();
    let corpus_dir = Path::new("../zwj/corpus");
    if !corpus_dir.exists() {
        return;
    }
    let mut count = 0usize;
    for entry in fs::read_dir(corpus_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("txt") {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let text = fs::read_to_string(&path).unwrap();

        // 1. Original corpus text (all 4 forms).
        let exp = icu_nfc.normalize(&text);
        check_both(&text, &exp, &format!("corpus {name}"));
        let exp_d = icu_nfd.normalize(&text);
        check_both_nfd(&text, &exp_d, &format!("corpus {name}"));
        let exp_kc = icu_nfkc.normalize(&text);
        check_both_nfkc(&text, &exp_kc, &format!("corpus {name}"));
        let exp_kd = icu_nfkd.normalize(&text);
        check_both_nfkd(&text, &exp_kd, &format!("corpus {name}"));

        // 2. NFD-decomposed corpus text -> re-NFC & idempotent NFD!
        let nfd_s = exp_d.as_ref();
        check_both(nfd_s, &icu_nfc.normalize(nfd_s), &format!("corpus NFD {name}"));
        check_both_nfd(nfd_s, nfd_s, &format!("corpus already-NFD {name}"));

        // 3. Already-NFKC & already-NFKD corpus text (must return Cow::Borrowed!).
        check_both_nfkc(exp_kc.as_ref(), exp_kc.as_ref(), &format!("corpus already-NFKC {name}"));
        check_both_nfkd(exp_kd.as_ref(), exp_kd.as_ref(), &format!("corpus already-NFKD {name}"));
        check_both_nfkc(exp_kd.as_ref(), exp_kc.as_ref(), &format!("corpus NFKD->NFKC {name}"));
        check_both_nfkd(exp_kc.as_ref(), exp_kd.as_ref(), &format!("corpus NFKC->NFKD {name}"));
        count += 1;
    }
    assert!(count >= 10, "expected >= 10 corpus files, got {count}");
}

#[test]
fn adversarial_and_random_vs_icu() {
    let icu = ComposingNormalizer::new_nfc();
    let icu_d = DecomposingNormalizer::new_nfd();
    let icu_kc = ComposingNormalizer::new_nfkc();
    let icu_kd = DecomposingNormalizer::new_nfkd();

    // Long combining mark chain (> 64 marks) to exercise SpanBuf heap fallback.
    let mut long_chain = String::from("e");
    for _ in 0..80 {
        long_chain.push('\u{0300}'); // ccc 230
    }
    long_chain.push('\u{0323}'); // ccc 220 (moves to front & composes with 'e' -> 'ẹ'!)
    long_chain.push('\u{0334}'); // ccc 1 (moves before 0323!)
    check_both(&long_chain, &icu.normalize(&long_chain), "long combining chain > 64");
    check_both_nfd(
        &long_chain,
        &icu_d.normalize(&long_chain),
        "long combining chain > 64 NFD",
    );
    check_both_nfkc(
        &long_chain,
        &icu_kc.normalize(&long_chain),
        "long combining chain > 64 NFKC",
    );
    check_both_nfkd(
        &long_chain,
        &icu_kd.normalize(&long_chain),
        "long combining chain > 64 NFKD",
    );

    // Precomposed starter, Hangul, Indic, Thai, and tricky compatibility cases.
    for case in [
        "\u{00E9}\u{0334}",                 // é + ccc=1 (already NFC!)
        "\u{00E9}\u{0327}",                 // é + cedilla (reorders/recomposes)
        "\u{0102}\u{0323}",                 // Ă + dot below -> Ặ
        "\u{1100}\u{1161}\u{11A8}",         // Hangul L+V+T -> 각
        "\u{1100}\u{1161}\u{0301}\u{11A8}", // Hangul L+V+mark+T (T blocked!)
        "\u{AC00}\u{11A8}",                 // Hangul LV+T -> 각
        "\u{AC01}\u{11A8}",                 // Hangul LVT+T (cannot compose)
        "\u{0B95}\u{0BBE}",                 // Tamil ka + aa (already NFC!)
        "\u{0BC6}\u{0BBE}",                 // Tamil e + aa -> ொ (composes!)
        "\u{0BC6}\u{0BD7}",                 // Tamil e + au -> ௌ (composes!)
        "\u{113C5}\u{0301}",                // Maybe + decomp char
        "\u{16121}\u{16122}",               // Maybe + decomp chars
        "\u{16D68}\u{16D68}",               // Maybe + decomp char
        "\u{0340}\u{0341}\u{0344}",         // NFC_QC=No
        "\u{0958}\u{094D}\u{093C}",         // Devanagari qa + virama + nukta
        "\u{2F800}\u{2FA1D}",               // CJK Compat Ideographs Supplement singletons
        "\u{0301}\u{0323}",                 // Leading marks with no starter!
        "\u{0301}\u{0BBE}",                 // Leading mark followed by ccc=0 Maybe starter
        "a\u{0301}\u{0BBE}",                // Starter + mark + ccc=0 Maybe starter
        "\u{0E33}\u{0E48}",                 // Thai SARA AM (compat!) + tone mark
        "\u{0E01}\u{0E38}\u{0E33}",         // Thai mark before SARA AM
        "\u{FB01}\u{00B2}\u{FF21}",         // fi ligature + superscript 2 + fullwidth A
        "\u{FDFA}",                         // 18-char longest compat expansion!
        "\u{1D400}\u{0301}",                // Mathematical bold A + acute -> Á in NFKC!
        "\u{2126}\u{212B}\u{00A0}",         // Ohm + Angstrom + NBSP
        "\u{FE0F}\u{FE10}\u{1F197}",        // VS16 (calm!) + vertical comma (compat!) + SQUARED OK (compat!)
        "don\u{2019}t \u{2014} \u{2026}",   // English curly apostrophe & em-dash (calm!) + ellipsis (compat!)
        "\u{3000}\u{30AB}\u{3099}\u{30FF}", // Ideographic space + ka+dakuten + KOTO
    ] {
        check_both(case, &icu.normalize(case), &format!("edge {case:?}"));
        check_both_nfd(case, &icu_d.normalize(case), &format!("edge {case:?}"));
        check_both_nfkc(case, &icu_kc.normalize(case), &format!("edge {case:?}"));
        check_both_nfkd(case, &icu_kd.normalize(case), &format!("edge {case:?}"));
        for pad in [0usize, 1, 29, 30, 31, 32, 33, 61, 62, 63, 64, 65, 127, 128] {
            let s = format!("{}{case}{}", "x".repeat(pad), "y".repeat(67));
            check_both(&s, &icu.normalize(&s), &format!("edge {case:?} pad={pad}"));
            check_both_nfd(&s, &icu_d.normalize(&s), &format!("edge {case:?} nfd pad={pad}"));
            check_both_nfkc(&s, &icu_kc.normalize(&s), &format!("edge {case:?} nfkc pad={pad}"));
            check_both_nfkd(&s, &icu_kd.normalize(&s), &format!("edge {case:?} nfkd pad={pad}"));
        }
    }

    // Pool of interesting characters covering all tricky NFC/NFD/NFKC/NFKD categories.
    let pool: &[char] = &[
        'a',
        'e',
        'A',
        'o',
        'u',
        ' ',
        'z',
        '\u{00A0}',
        '\u{00B2}',
        '\u{00BC}',
        '\u{00E9}',
        '\u{00E0}',
        '\u{0102}',
        '\u{0132}',
        '\u{017F}',
        '\u{1EA0}',
        '\u{1EB6}',
        '\u{00C5}',
        '\u{2126}',
        '\u{212B}',
        '\u{0300}',
        '\u{0301}',
        '\u{0302}',
        '\u{0306}',
        '\u{0308}',
        '\u{030A}',
        '\u{031B}',
        '\u{0323}',
        '\u{0327}',
        '\u{0334}',
        '\u{0340}',
        '\u{0344}',
        '\u{0345}',
        '\u{05B0}',
        '\u{05BC}',
        '\u{05C1}',
        '\u{064E}',
        '\u{0651}',
        '\u{0915}',
        '\u{093C}',
        '\u{094D}',
        '\u{0958}',
        '\u{0B95}',
        '\u{0BBE}',
        '\u{0BC6}',
        '\u{0BCA}',
        '\u{0BCD}',
        '\u{0BD7}',
        '\u{0E01}',
        '\u{0E33}',
        '\u{0E38}',
        '\u{0E48}',
        '\u{0E49}',
        '\u{1100}',
        '\u{1101}',
        '\u{1161}',
        '\u{1162}',
        '\u{11A8}',
        '\u{11A9}',
        '\u{AC00}',
        '\u{AC01}',
        '\u{D7A3}',
        '\u{2014}',
        '\u{2019}',
        '\u{2026}',
        '\u{2070}',
        '\u{2460}',
        '\u{3000}',
        '\u{304B}',
        '\u{3099}',
        '\u{309A}',
        '\u{304C}',
        '\u{309B}',
        '\u{30FF}',
        '\u{3200}',
        '\u{FB01}',
        '\u{FDFA}',
        '\u{FE0F}',
        '\u{FE10}',
        '\u{FF21}',
        '\u{FF76}',
        '\u{FF9E}',
        '\u{113C5}',
        '\u{16121}',
        '\u{16D68}',
        '\u{1D15E}',
        '\u{1D400}',
        '\u{1F197}',
        '\u{1FBF9}',
        '\u{2F800}',
        '中',
        'Я',
        '😀',
        'č',
    ];

    let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
    let mut next = || -> usize {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng as usize
    };

    let mut s = String::with_capacity(300);
    for trial in 0..50_000 {
        s.clear();
        let len = match trial % 5 {
            0 => next() % 12,
            1 => 58 + (next() % 16), // right across 64B boundary
            2 => 120 + (next() % 24),
            _ => 1 + (next() % 80),
        };
        for _ in 0..len {
            if next() % 3 == 0 {
                s.push((b'a' + (next() % 26) as u8) as char);
            } else {
                s.push(pool[next() % pool.len()]);
            }
        }
        let exp = icu.normalize(&s);
        check_both(&s, &exp, &format!("random trial {trial}"));
        let exp_d = icu_d.normalize(&s);
        check_both_nfd(&s, &exp_d, &format!("random trial {trial}"));
        let exp_kc = icu_kc.normalize(&s);
        check_both_nfkc(&s, &exp_kc, &format!("random trial {trial}"));
        let exp_kd = icu_kd.normalize(&s);
        check_both_nfkd(&s, &exp_kd, &format!("random trial {trial}"));
        // Full 4-form semigroup absorption laws (retraction lattice):
        //   C(D(s)) == C(s), D(C(s)) == D(s)
        //   KC(C(s)) == KC(D(s)) == KC(KD(s)) == KC(s)
        //   KD(C(s)) == KD(D(s)) == KD(KC(s)) == KD(s)
        assert_eq!(nfc(&exp_d).as_ref(), exp.as_ref(), "C(D(s)) != C(s) on trial {trial}");
        assert_eq!(nfd(&exp).as_ref(), exp_d.as_ref(), "D(C(s)) != D(s) on trial {trial}");
        assert_eq!(
            nfkc(&exp).as_ref(),
            exp_kc.as_ref(),
            "KC(C(s)) != KC(s) on trial {trial}"
        );
        assert_eq!(
            nfkc(&exp_d).as_ref(),
            exp_kc.as_ref(),
            "KC(D(s)) != KC(s) on trial {trial}"
        );
        assert_eq!(
            nfkc(&exp_kd).as_ref(),
            exp_kc.as_ref(),
            "KC(KD(s)) != KC(s) on trial {trial}"
        );
        assert_eq!(
            nfkd(&exp).as_ref(),
            exp_kd.as_ref(),
            "KD(C(s)) != KD(s) on trial {trial}"
        );
        assert_eq!(
            nfkd(&exp_d).as_ref(),
            exp_kd.as_ref(),
            "KD(D(s)) != KD(s) on trial {trial}"
        );
        assert_eq!(
            nfkd(&exp_kc).as_ref(),
            exp_kd.as_ref(),
            "KD(KC(s)) != KD(s) on trial {trial}"
        );
    }
}

#[test]
fn into_variants_append_and_reuse_vs_icu() {
    let icu_c = ComposingNormalizer::new_nfc();
    let icu_d = DecomposingNormalizer::new_nfd();
    let icu_kc = ComposingNormalizer::new_nfkc();
    let icu_kd = DecomposingNormalizer::new_nfkd();

    let samples: Vec<String> = vec![
        String::new(),
        "hello world".into(),
        "a".repeat(200),
        "cafe\u{0301} re\u{0301}sume\u{0301} nai\u{0308}ve".into(),
        "Příliš žluťoučký kůň úpěl ďábelské ódy. ".repeat(10),
        "e\u{0301} ".repeat(50),
        "\u{1100}\u{1161}\u{11A8} \u{AC01} か\u{3099} が й \u{0438}\u{0306} ﬁ ² Ω \u{2126} ".repeat(15),
        "a\u{0323}\u{0302}\u{0301}".repeat(30),
        "\u{0301}leading mark + trailing\u{0300}".repeat(10),
    ];

    let mut buf = String::with_capacity(8192);
    let initial_ptr = buf.as_ptr();
    let initial_cap = buf.capacity();

    for (idx, s) in samples.iter().enumerate() {
        let exp_c = icu_c.normalize(s);
        let exp_d = icu_d.normalize(s);
        let exp_kc = icu_kc.normalize(s);
        let exp_kd = icu_kd.normalize(s);

        let check = |buf: &mut String, f: fn(&str, &mut String), expected: &str, label: &str| {
            // 1. Fresh/reused empty buffer
            buf.clear();
            f(s, buf);
            assert_eq!(buf.as_str(), expected, "{label} empty sample {idx}");

            // 2. Appending onto an existing prefix
            buf.clear();
            buf.push_str("prefix:");
            f(s, buf);
            assert_eq!(
                buf.as_str(),
                format!("prefix:{expected}"),
                "{label} prefix sample {idx}"
            );
        };

        check(&mut buf, xanthos::nfc_into, &exp_c, "nfc_into");
        check(&mut buf, xanthos::nfc_into_portable, &exp_c, "nfc_into_portable");
        check(&mut buf, xanthos::nfd_into, &exp_d, "nfd_into");
        check(&mut buf, xanthos::nfd_into_portable, &exp_d, "nfd_into_portable");
        check(&mut buf, xanthos::nfkc_into, &exp_kc, "nfkc_into");
        check(&mut buf, xanthos::nfkc_into_portable, &exp_kc, "nfkc_into_portable");
        check(&mut buf, xanthos::nfkd_into, &exp_kd, "nfkd_into");
        check(&mut buf, xanthos::nfkd_into_portable, &exp_kd, "nfkd_into_portable");
        #[cfg(target_arch = "x86_64")]
        {
            check(&mut buf, xanthos::nfc_into_avx2, &exp_c, "nfc_into_avx2");
            check(&mut buf, xanthos::nfd_into_avx2, &exp_d, "nfd_into_avx2");
            check(&mut buf, xanthos::nfkc_into_avx2, &exp_kc, "nfkc_into_avx2");
            check(&mut buf, xanthos::nfkd_into_avx2, &exp_kd, "nfkd_into_avx2");
        }
    }

    // Verify the pre-allocated buffer was reused with zero reallocations!
    assert_eq!(buf.as_ptr(), initial_ptr);
    assert_eq!(buf.capacity(), initial_cap);
}

#[test]
fn hangul_simd_space_aware_edge_cases_vs_icu() {
    let icu_c = ComposingNormalizer::new_nfc();
    let icu_d = DecomposingNormalizer::new_nfd();
    let icu_kc = ComposingNormalizer::new_nfkc();
    let icu_kd = DecomposingNormalizer::new_nfkd();

    // 1. All 11,172 Hangul syllables mixed with ASCII spaces/punctuation (NFC and NFD).
    let mut all_ko_nfc = String::with_capacity(60_000);
    for (idx, cp) in (0xAC00u32..=0xD7A3u32).enumerate() {
        all_ko_nfc.push(char::from_u32(cp).unwrap());
        match idx % 7 {
            0 => all_ko_nfc.push(' '),
            2 => all_ko_nfc.push_str(", "),
            4 => all_ko_nfc.push_str(" (2025) "),
            6 => all_ko_nfc.push('\n'),
            _ => {}
        }
    }
    let all_ko_nfd = icu_d.normalize(&all_ko_nfc);
    check_both(&all_ko_nfc, &icu_c.normalize(&all_ko_nfc), "all_ko_nfc -> nfc");
    check_both_nfd(&all_ko_nfc, &all_ko_nfd, "all_ko_nfc -> nfd");
    check_both(&all_ko_nfd, &all_ko_nfc, "all_ko_nfd -> nfc");
    check_both_nfd(&all_ko_nfd, &all_ko_nfd, "all_ko_nfd -> nfd");
    check_both_nfkc(&all_ko_nfd, &icu_kc.normalize(&all_ko_nfd), "all_ko_nfd -> nfkc");
    check_both_nfkd(&all_ko_nfc, &icu_kd.normalize(&all_ko_nfc), "all_ko_nfc -> nfkd");

    // 2. Boundary & >16-char-per-64B-window traps for `stream_hangul_nfc_avx512` and `stream_hangul_nfd_avx512`:
    //    - `n_raw > 16` (18+ mixed ASCII + Hangul inside 55 bytes)
    //    - `L+V + 'e' + U+0301` (must drop `'e'` so `'e' + U+0301 -> 'é'` is not broken)
    //    - `L+V + U+21A8` (`E2 86 A8` has `t1=86, t2=A8` but `t0 != E1`)
    //    - `L+V + T1 + T2`, `L+V + V2`, `L+V + U+0301`, archaic `U+1113`, Hanja `漢字`
    let patterns = [
        "\u{1100}\u{1161} a b c d e f g h i j k l m n o p q r \u{1100}\u{1161}\u{11A8} ",
        "\u{1100}\u{1161}\u{11A8}e\u{0301} \u{1102}\u{1165}e\u{0301} ",
        "\u{1100}\u{1161}\u{21A8} \u{1100}\u{1161}\u{11A8}\u{11A9} \u{1100}\u{1161}\u{1162} ",
        "\u{1100}\u{1161}\u{0301} \u{1100}\u{1161}\u{11A8}\u{0301} \u{1113}\u{1161} 漢字 \u{1112}\u{1175}\u{11C2} ",
        "한국어 (Korean 12345678901234567890) 漢字 가\u{0301} e\u{0301} 힣 ",
    ];
    for (pidx, pat) in patterns.iter().enumerate() {
        let repeated = pat.repeat(6);
        for pad in [0usize, 1, 2, 3, 7, 13, 31, 52, 53, 54, 55, 62, 63, 64] {
            let s = format!("{}{repeated}{}", " ".repeat(pad), " ".repeat(80));
            let tag = format!("pat={pidx} pad={pad}");
            check_both(&s, &icu_c.normalize(&s), &tag);
            check_both_nfd(&s, &icu_d.normalize(&s), &tag);
            check_both_nfkc(&s, &icu_kc.normalize(&s), &tag);
            check_both_nfkd(&s, &icu_kd.normalize(&s), &tag);
        }
    }
}

/// Fixed-stride Hangul NFD kernel: syllables mixed with ASCII, with characters it copies through
/// (calm leads: `·`, U+00A0 which is calm for NFD but not NFKD, Hanja), with characters that stop it
/// (`’`, emoji, voiced kana, a combining mark after a syllable, conjoining jamo, U+2126, U+F900), and
/// with the last syllables `U+D780..D7A3` next to the non-syllables `U+D7A4..D7FF`, so that every
/// block offset, mid-character block end, and stop position is hit in both NFD and NFKD.
#[test]
fn hangul_nfd_fixed_stride_mixed_vs_icu() {
    let icu_d = DecomposingNormalizer::new_nfd();
    let icu_kd = DecomposingNormalizer::new_nfkd();
    let hangul = [
        "한", "국", "어", "가", "각", "힣", "힢", "\u{D780}", "\u{D7A3}", "뷁", "똠", "얀",
    ];
    let calm = [" ", "a", ".", "\n", "7", "·", "\u{00A0}", "漢", "字", "\u{4E00}"];
    let stop = [
        "’",
        "😀",
        "が",
        "\u{0301}",
        "é",
        "\u{1100}\u{1161}",
        "\u{2126}",
        "\u{F900}",
        "\u{D7A4}",
        "\u{D7B0}",
        "\u{D7FB}",
        "\u{3131}",
    ];
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for case in 0..4000usize {
        let mut s = " ".repeat(case % 67);
        let target = (rnd() % 420) as usize;
        let stop_rate = [0u64, 1, 8, 40][case % 4];
        while s.len() < target {
            let r = rnd();
            let piece = if r % 1000 < stop_rate {
                stop[(r >> 16) as usize % stop.len()]
            } else if r % 3 == 0 {
                calm[(r >> 16) as usize % calm.len()]
            } else {
                hangul[(r >> 16) as usize % hangul.len()]
            };
            s.push_str(piece);
        }
        let tag = format!("case={case}");
        let want_d = icu_d.normalize(&s);
        let want_kd = icu_kd.normalize(&s);
        check_both_nfd(&s, &want_d, &tag);
        check_both_nfkd(&s, &want_kd, &tag);
        let mut o = String::from("x");
        xanthos::nfd_into(&s, &mut o);
        assert_eq!(&o[1..], &*want_d, "nfd_into mismatch on {tag}: input={s:?}");
        let mut o = String::from("x");
        xanthos::nfkd_into(&s, &mut o);
        assert_eq!(&o[1..], &*want_kd, "nfkd_into mismatch on {tag}: input={s:?}");
    }
}

/// Fixed-stride Hangul NFC/NFKC kernel: decomposed `L+V` / `L+V+T` syllables mixed with ASCII,
/// calm characters (`·`, `U+00A0` calm for NFC but not NFKC, Cyrillic `И` which is calm alone
/// yet composes with `U+0306`, Hanja), and stop characters (combining marks, lone jamo, double `T`,
/// `U+21A8`, `’`, emoji, `U+2126`, `ﬁ`), hitting every 48 B block offset, mid-syllable end, and
/// NFC/NFKC retract boundary.
#[test]
fn hangul_nfc_fixed_stride_mixed_vs_icu() {
    let icu_c = ComposingNormalizer::new_nfc();
    let icu_kc = ComposingNormalizer::new_nfkc();
    let hangul = [
        "\u{1100}\u{1161}",
        "\u{1100}\u{1161}\u{11A8}",
        "\u{1112}\u{1161}\u{11AB}",
        "\u{1100}\u{116E}\u{11A8}",
        "\u{110B}\u{1165}",
        "\u{1112}\u{1175}\u{11C2}",
        "\u{1112}\u{1174}",
        "\u{1112}\u{1175}",
        "\u{1107}\u{1170}\u{11B0}",
    ];
    let calm = [
        " ", "e", "a", ".", "\n", "7", "·", "\u{00A0}", "И", "漢", "字", "\u{4E00}",
    ];
    let stop = [
        "\u{0301}",
        "\u{0306}",
        "\u{1100}",
        "\u{1161}",
        "\u{11A8}",
        "\u{11C2}",
        "\u{1113}\u{1161}",
        "\u{21A8}",
        "’",
        "😀",
        "か\u{3099}",
        "\u{2126}",
        "\u{FB01}",
        "\u{F900}",
    ];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for case in 0..4000usize {
        let mut s = " ".repeat(case % 67);
        let target = (rnd() % 520) as usize;
        let stop_rate = [0u64, 1, 8, 40][case % 4];
        while s.len() < target {
            let r = rnd();
            let piece = if r % 1000 < stop_rate {
                stop[(r >> 16) as usize % stop.len()]
            } else if r % 3 == 0 {
                calm[(r >> 16) as usize % calm.len()]
            } else {
                hangul[(r >> 16) as usize % hangul.len()]
            };
            s.push_str(piece);
        }
        let tag = format!("case={case}");
        let want_c = icu_c.normalize(&s);
        let want_kc = icu_kc.normalize(&s);
        check_both(&s, &want_c, &tag);
        check_both_nfkc(&s, &want_kc, &tag);
        let mut o = String::from("x");
        xanthos::nfc_into(&s, &mut o);
        assert_eq!(&o[1..], &*want_c, "nfc_into mismatch on {tag}: input={s:?}");
        let mut o = String::from("x");
        xanthos::nfkc_into(&s, &mut o);
        assert_eq!(&o[1..], &*want_kc, "nfkc_into mismatch on {tag}: input={s:?}");
    }
}

/// Fixed-stride Hangul NFC/NFKC kernels over long uninterrupted runs: decomposed `L+V` / `L+V+T`
/// syllables with sparse ASCII spaces, so the kernels step through many blocks in a row (stride,
/// carried `e1`/`e2` across block ends) at every entry offset and end alignment.
#[test]
fn hangul_nfc_long_runs_vs_icu() {
    let icu_c = ComposingNormalizer::new_nfc();
    let icu_kc = ComposingNormalizer::new_nfkc();
    let syl = [
        "\u{1100}\u{1161}",
        "\u{1100}\u{1161}\u{11A8}",
        "\u{1112}\u{1175}\u{11C2}",
        "\u{110B}\u{1165}",
    ];
    for pad in 0..24usize {
        for n in [40usize, 97, 211] {
            for gap in [0usize, 7, 23] {
                let mut s = " ".repeat(8 + pad);
                for k in 0..n {
                    s.push_str(syl[(k * 7 + pad) % syl.len()]);
                    if gap != 0 && k % gap == gap - 1 {
                        s.push(' ');
                    }
                }
                s.push_str(&"x".repeat(pad % 5));
                let tag = format!("pad={pad} n={n} gap={gap}");
                check_both(&s, &icu_c.normalize(&s), &tag);
                check_both_nfkc(&s, &icu_kc.normalize(&s), &tag);
            }
        }
    }
}

/// Japanese Kana `NFC <-> NFD` & `NFKC <-> NFKD` streaming kernels + Already-NFD/NFKD sticky loops:
/// mixes algebraic dakuten/handakuten (including cross-`b1` `ダ` / `タ+3099`), rare table Kana
/// (`ゔ`, `ヴ`, `ヷ`, `ゞ`, `ヾ`), calm tails (`ま..ん`, `マ..ン`, `・`, `ー`), fullwidth `（`/`）`
/// (`EF BC`), Kanji, ASCII, NFKC/NFKD compat Kana (`ゟ`, `ヿ`, `゛`), and adversarial combining marks
/// (`U+0334` `ccc=1 < 8`, `U+0301` `ccc=230`, double `3099+3099`, `3099+309A`) at every alignment.
#[test]
fn kana_streaming_mixed_vs_icu() {
    let icu_c = ComposingNormalizer::new_nfc();
    let icu_d = DecomposingNormalizer::new_nfd();
    let icu_kc = ComposingNormalizer::new_nfkc();
    let icu_kd = DecomposingNormalizer::new_nfkd();
    let voiced_nfc = ["が", "ぎ", "ざ", "だ", "ば", "ぱ", "ガ", "ダ", "バ", "パ", "ぽ", "ポ"];
    let voiced_nfd = [
        "か\u{3099}",
        "き\u{3099}",
        "さ\u{3099}",
        "た\u{3099}",
        "は\u{3099}",
        "は\u{309A}",
        "カ\u{3099}",
        "タ\u{3099}",
        "ハ\u{3099}",
        "ハ\u{309A}",
        "ほ\u{309A}",
        "ホ\u{309A}",
    ];
    let calm = [
        "あ", "い", "か", "さ", "た", "っ", "な", "は", "ま", "ん", "ア", "タ", "マ", "ン", "・", "ー", "、", "。",
        "「", "」", "漢", "字", "日", "本", "語", "（", "）", " ", "a", "1",
    ];
    let stop = [
        "ゔ",
        "う\u{3099}",
        "ヴ",
        "ウ\u{3099}",
        "ヷ",
        "ゞ",
        "ヾ",
        "あ\u{3099}",
        "か\u{3099}\u{3099}",
        "か\u{3099}\u{309A}",
        "\u{0334}",
        "\u{0301}",
        "\u{3000}",
        "\u{309B}",
        "\u{309F}",
        "\u{30FF}",
        "\u{302A}",
        "’",
        "😀",
    ];
    let mut state: u64 = 0xD1B5_4A32_D192_ED03;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for case in 0..3000usize {
        let mut s = " ".repeat(case % 67);
        let target = (rnd() % 520) as usize;
        let stop_rate = [0u64, 2, 12, 50][case % 4];
        let use_nfd = (case & 1) != 0;
        while s.len() < target {
            let r = rnd();
            let piece = if r % 1000 < stop_rate {
                stop[(r >> 16) as usize % stop.len()]
            } else if r % 4 == 0 {
                if use_nfd {
                    voiced_nfd[(r >> 16) as usize % voiced_nfd.len()]
                } else {
                    voiced_nfc[(r >> 16) as usize % voiced_nfc.len()]
                }
            } else {
                calm[(r >> 16) as usize % calm.len()]
            };
            s.push_str(piece);
        }
        let tag = format!("kana case={case}");
        let want_c = icu_c.normalize(&s);
        let want_d = icu_d.normalize(&s);
        let want_kc = icu_kc.normalize(&s);
        let want_kd = icu_kd.normalize(&s);
        check_both(&s, &want_c, &tag);
        check_both_nfd(&s, &want_d, &tag);
        check_both_nfkc(&s, &want_kc, &tag);
        check_both_nfkd(&s, &want_kd, &tag);
        let mut o = String::from("x");
        xanthos::nfc_into(&s, &mut o);
        assert_eq!(&o[1..], &*want_c, "nfc_into mismatch on {tag}");
        o.truncate(1);
        xanthos::nfd_into(&s, &mut o);
        assert_eq!(&o[1..], &*want_d, "nfd_into mismatch on {tag}");
        o.truncate(1);
        xanthos::nfkc_into(&s, &mut o);
        assert_eq!(&o[1..], &*want_kc, "nfkc_into mismatch on {tag}");
        o.truncate(1);
        xanthos::nfkd_into(&s, &mut o);
        assert_eq!(&o[1..], &*want_kd, "nfkd_into mismatch on {tag}");
    }
}

/// Latin (`C3..C5` & `ASCII + CC 80..BF`) `NFC <-> NFD` / `NFKC <-> NFKD` streaming kernels +
/// Already-NFD/NFKD Latin/Cyrillic sticky loops: tests dense 16-marks-per-45B-block runs, calm
/// `C3..C5` (`ß/ø/æ/ł/œ`), NFKD-only (`Ĳ/ĳ/Ŀ/ŀ/ŉ/ſ`), uncomposed `x+0301`, 3-byte composites
/// (`e+0323 -> ẹ`), non-letter `<=>+0338`, double/reordered marks (`0301+0327`), `U+0340` (`CD`),
/// Cyrillic (`А..Я`, `Й`/`й`, `Ё`/`ё`, `И+0306`, `Е+0308`), and `«»`/NBSP across every offset.
#[test]
fn latin_streaming_mixed_vs_icu() {
    let icu_c = ComposingNormalizer::new_nfc();
    let icu_d = DecomposingNormalizer::new_nfd();
    let icu_kc = ComposingNormalizer::new_nfkc();
    let icu_kd = DecomposingNormalizer::new_nfkd();
    let lat_nfc = [
        "é", "É", "à", "ü", "Ü", "ö", "ç", "ñ", "ÿ", "Ÿ", "ř", "Ř", "ž", "č", "ů", "ě", "ď", "ť", "ň", "İ", "ł", "ß",
        "ø", "æ", "œ",
    ];
    let lat_nfd = [
        "e\u{0301}",
        "E\u{0301}",
        "a\u{0300}",
        "u\u{0308}",
        "c\u{0327}",
        "n\u{0303}",
        "y\u{0308}",
        "Y\u{0308}",
        "r\u{030C}",
        "R\u{030C}",
        "z\u{030C}",
        "u\u{030A}",
        "I\u{0307}",
        "a\u{0328}",
        "x\u{0301}",
        "q\u{0308}",
    ];
    let calm = [" ", "a", "e", "r", "i", "s", ".", ",", "ß", "«", "»", "А", "И", "я"];
    let stop = [
        "e\u{0323}",
        "A\u{0323}",
        "=\u{0338}",
        "<\u{0338}",
        "e\u{0301}\u{0327}",
        "e\u{0327}\u{0301}",
        "\u{0301}",
        "\u{0340}",
        "Ĳ",
        "ĳ",
        "Ŀ",
        "ŀ",
        "ŉ",
        "ſ",
        "\u{00A0}",
        "Й",
        "й",
        "Ё",
        "ё",
        "И\u{0306}",
        "Е\u{0308}",
        "’",
        "😀",
    ];
    let mut state: u64 = 0xA076_1D64_78BD_642F;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for case in 0..3000usize {
        let mut s = " ".repeat(case % 67);
        let target = (rnd() % 520) as usize;
        let stop_rate = [0u64, 2, 12, 50][case % 4];
        let mode = case % 3; // 0 = dense NFC, 1 = dense NFD, 2 = ultra-dense back-to-back NFD (16 marks/45B!)
        while s.len() < target {
            let r = rnd();
            let piece = if r % 1000 < stop_rate {
                stop[(r >> 16) as usize % stop.len()]
            } else if mode == 2 {
                lat_nfd[(r >> 16) as usize % lat_nfd.len()]
            } else if r % 3 != 0 {
                if mode == 1 {
                    lat_nfd[(r >> 16) as usize % lat_nfd.len()]
                } else {
                    lat_nfc[(r >> 16) as usize % lat_nfc.len()]
                }
            } else {
                calm[(r >> 16) as usize % calm.len()]
            };
            s.push_str(piece);
        }
        let tag = format!("latin case={case}");
        let want_c = icu_c.normalize(&s);
        let want_d = icu_d.normalize(&s);
        let want_kc = icu_kc.normalize(&s);
        let want_kd = icu_kd.normalize(&s);
        check_both(&s, &want_c, &tag);
        check_both_nfd(&s, &want_d, &tag);
        check_both_nfkc(&s, &want_kc, &tag);
        check_both_nfkd(&s, &want_kd, &tag);
        let mut o = String::from("x");
        xanthos::nfc_into(&s, &mut o);
        assert_eq!(&o[1..], &*want_c, "nfc_into mismatch on {tag}");
        o.truncate(1);
        xanthos::nfd_into(&s, &mut o);
        assert_eq!(&o[1..], &*want_d, "nfd_into mismatch on {tag}");
        o.truncate(1);
        xanthos::nfkc_into(&s, &mut o);
        assert_eq!(&o[1..], &*want_kc, "nfkc_into mismatch on {tag}");
        o.truncate(1);
        xanthos::nfkd_into(&s, &mut o);
        assert_eq!(&o[1..], &*want_kd, "nfkd_into mismatch on {tag}");
    }
}

/// Tests compatibility monoid fast paths (`COMPAT_LEFT_RESET`, `COMPAT_ALREADY_NFC`) and
/// single-block masked `short_proven` for NFKC/NFKD across lengths `0..=66` and long strings:
/// isolated & consecutive compat runs, compat + combining mark, non-`LEFT_RESET` compat chars
/// (`U+0344`, `U+FF9E/FF9F`), non-`ALREADY_NFC` compat chars (`㈎`, `Ǆ`, `ẛ`, `ﬃ`), Latin compat
/// (`Ĳ/ĳ/Ŀ/ŀ/ŉ/ſ`), Thai `U+0E33` + tone marks, and `E2 80`/`EF B8`/`F0 9F` boundaries.
#[test]
fn compat_monoid_and_short_proven_vs_icu() {
    let icu_c = ComposingNormalizer::new_nfc();
    let icu_d = DecomposingNormalizer::new_nfd();
    let icu_kc = ComposingNormalizer::new_nfkc();
    let icu_kd = DecomposingNormalizer::new_nfkd();

    let pieces = [
        "a",
        " ",
        "é",
        "e\u{0301}",
        "\u{0301}",
        "\u{0308}",
        "\u{00A0}",
        "«",
        "»",
        "Ĳ",
        "ĳ",
        "Ŀ",
        "ŀ",
        "ŉ",
        "ſ",
        "ẛ",
        "Ǆ",
        "ﬁ",
        "ﬃ",
        "²",
        "™",
        "…",
        "“",
        "”",
        "—",
        "😀",
        "✈\u{FE0F}",
        "　",
        "Ａ",
        "Ｂ",
        "（",
        "）",
        "①",
        "㈎",
        "ｶ",
        "\u{FF9E}",
        "\u{FF9F}",
        "\u{0344}",
        "\u{0E33}",
        "\u{0E38}",
        "\u{0E48}",
        "\u{094D}",
        "\u{093C}",
        "\u{0BBE}",
        "\u{0BCD}",
        "ก",
        "क",
        "க",
        "한",
        "\u{1100}\u{1161}",
        "が",
        "か\u{3099}",
        "й",
        "и\u{0306}",
        "ё",
        "е\u{0308}",
        "\u{FE20}",
    ];

    // 1. Short-string boundary matrix (`len = 0..=66`) + long padded versions (`> 66 B`).
    for &p in &pieces {
        for pad in [0usize, 1, 2, 3, 15, 31, 60, 61, 62, 63, 64, 65, 66, 70] {
            let s = format!("{}{p}", "a".repeat(pad));
            let tag = format!("single pad={pad} p={p:?}");
            check_both(&s, &icu_c.normalize(&s), &tag);
            check_both_nfd(&s, &icu_d.normalize(&s), &tag);
            check_both_nfkc(&s, &icu_kc.normalize(&s), &tag);
            check_both_nfkd(&s, &icu_kd.normalize(&s), &tag);
        }
    }

    // 2. Deterministic dense/sparse compat combinations (short 1..=64 B and long 65..=320 B).
    let mut state: u64 = 0x517C_C1B7_2722_0A95;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for case in 0..4000usize {
        let target = if case < 2000 {
            1 + (case % 64)
        } else {
            65 + (rnd() % 260) as usize
        };
        let mut s = String::with_capacity(target + 8);
        while s.len() < target {
            let r = rnd();
            let piece = pieces[(r >> 16) as usize % pieces.len()];
            if s.len() + piece.len() > target && !s.is_empty() {
                break;
            }
            s.push_str(piece);
        }
        let tag = format!("compat_monoid case={case} len={}", s.len());
        let want_c = icu_c.normalize(&s);
        let want_d = icu_d.normalize(&s);
        let want_kc = icu_kc.normalize(&s);
        let want_kd = icu_kd.normalize(&s);
        check_both(&s, &want_c, &tag);
        check_both_nfd(&s, &want_d, &tag);
        check_both_nfkc(&s, &want_kc, &tag);
        check_both_nfkd(&s, &want_kd, &tag);
        let mut o = String::from("x");
        xanthos::nfkc_into(&s, &mut o);
        assert_eq!(&o[1..], &*want_kc, "nfkc_into mismatch on {tag}");
        o.truncate(1);
        xanthos::nfkd_into(&s, &mut o);
        assert_eq!(&o[1..], &*want_kd, "nfkd_into mismatch on {tag}");
    }

    // 3. Fullwidth ASCII (`U+FF01..=U+FF5E`) + `U+3000` + CJK Ext-A (`U+3400..=U+3FFF`) + voiced
    //    Kana + trailing combining mark at every 60B block offset (tests `vpcompressb` 3B->1B
    //    contraction and `kana_{nfc,nfd}_exit_retract::<true>` 1-byte retract boundaries!).
    let fw_pieces = [
        "漢",
        "字",
        "\u{3400}",
        "\u{3FFF}",
        "が",
        "ぱ",
        "ダ",
        "か\u{3099}",
        "は\u{309A}",
        "タ\u{3099}",
        "\u{3000}",
        "\u{FF01}",
        "\u{FF08}",
        "\u{FF09}",
        "\u{FF21}",
        "\u{FF3F}",
        "\u{FF40}",
        "\u{FF41}",
        "\u{FF5E}",
        "\u{FF5F}",
        "a",
        " ",
    ];
    let stops = [
        "\u{0301}",
        "\u{3099}",
        "\u{309A}",
        "\u{FF5F}",
        "\u{00A0}",
        "é",
        "e\u{0301}",
    ];
    for pad in 0..64usize {
        let mut s = "か\u{3099}".to_string();
        s.push_str(&"a".repeat(pad));
        for k in 0..48usize {
            s.push_str(fw_pieces[(k * 5 + pad) % fw_pieces.len()]);
        }
        s.push('\u{FF21}'); // Fullwidth 'A' right before stop char!
        s.push_str(stops[pad % stops.len()]);
        s.push_str("漢字がぱ\u{FF01}\u{3000}");
        let tag = format!("fw_stream pad={pad}");
        check_both(&s, &icu_c.normalize(&s), &tag);
        check_both_nfd(&s, &icu_d.normalize(&s), &tag);
        check_both_nfkc(&s, &icu_kc.normalize(&s), &tag);
        check_both_nfkd(&s, &icu_kd.normalize(&s), &tag);
        let mut o = String::from("x");
        xanthos::nfkc_into(&s, &mut o);
        assert_eq!(&o[1..], &*icu_kc.normalize(&s), "nfkc_into mismatch on {tag}");
        o.truncate(1);
        xanthos::nfkd_into(&s, &mut o);
        assert_eq!(&o[1..], &*icu_kd.normalize(&s), "nfkd_into mismatch on {tag}");
    }
}
