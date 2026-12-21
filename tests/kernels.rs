mod common;

use std::fs;
use std::path::Path;

use common::{check_both, check_both_nfd, check_both_nfkc, check_both_nfkd, require_nextest};
use icu_normalizer::{ComposingNormalizer, DecomposingNormalizer};
use xanthos::{nfc, nfd, nfkc, nfkd};

#[test]
fn must_run_under_nextest() {
    require_nextest();
}

#[test]
fn form_enum_and_unicode_version() {
    assert_eq!(xanthos::UNICODE_VERSION, (18, 0, 0));
    let samples = [
        "",
        "plain ascii",
        "Příliš žluťoučký kůň",
        "cafe\u{0301}",
        "\u{2126}\u{FB01}\u{00B2}\u{00C9}",
        "한국어 \u{1100}\u{1161}\u{11A8}",
        "が か\u{3099} Ａ　",
    ];
    let mut buf = String::new();
    for s in samples {
        for (form, f_norm, f_is, f_into) in [
            (
                xanthos::Form::Nfc,
                xanthos::nfc as fn(&str) -> std::borrow::Cow<'_, str>,
                xanthos::is_nfc as fn(&str) -> bool,
                xanthos::nfc_into as fn(&str, &mut String),
            ),
            (xanthos::Form::Nfd, xanthos::nfd, xanthos::is_nfd, xanthos::nfd_into),
            (xanthos::Form::Nfkc, xanthos::nfkc, xanthos::is_nfkc, xanthos::nfkc_into),
            (xanthos::Form::Nfkd, xanthos::nfkd, xanthos::is_nfkd, xanthos::nfkd_into),
        ] {
            let expected = f_norm(s);
            assert_eq!(form.normalize(s), expected, "{form:?} on {s:?}");
            assert_eq!(form.is_normalized(s), f_is(s), "{form:?} is_normalized on {s:?}");
            buf.clear();
            form.normalize_into(s, &mut buf);
            let mut exp_buf = String::new();
            f_into(s, &mut exp_buf);
            assert_eq!(buf, exp_buf, "{form:?} normalize_into on {s:?}");
        }
    }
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

/// Greek (`CE/CF`, `CC 81/88`) and Vietnamese (`C6` horn, `E1 BA/BB`, one and two marks) streaming
/// kernels on every tier: dense precomposed and decomposed text over every code point of
/// `U+0370..=U+03FF` and `U+1EA0..=U+1EFF`, with marks in canonical and non-canonical order, third
/// marks, compat and polytonic stops, at every alignment of the 28/30 B (AVX2) and 56..60 B
/// (AVX-512) blocks.
#[test]
fn greek_viet_streaming_mixed_vs_icu() {
    let icu_c = ComposingNormalizer::new_nfc();
    let icu_d = DecomposingNormalizer::new_nfd();
    let icu_kc = ComposingNormalizer::new_nfkc();
    let icu_kd = DecomposingNormalizer::new_nfkd();
    let range = |lo: u32, hi: u32| -> Vec<String> { (lo..=hi).filter_map(char::from_u32).map(String::from).collect() };
    let decomposed = |v: &[String]| -> Vec<String> { v.iter().map(|s| icu_d.normalize(s).into_owned()).collect() };

    let greek_all = range(0x0370, 0x03FF);
    let greek_nfc: Vec<String> = "άέήίόύώΆΈΉΊΌΎΏϊϋΪΫ".chars().map(String::from).collect();
    let greek_nfd = decomposed(&greek_nfc);
    let greek_calm: Vec<String> = " αβγδεζηθικλμνξοπρσςτυφχψω.,ΑΒΓΔ".chars().map(String::from).collect();
    let viet_all = range(0x1EA0, 0x1EFF);
    let viet_nfc: Vec<String> = "ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹẠẢẤẦẨẪẬẮẰẲẴẶẸẺẼẾỀỂỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪỬỮỰỲỴỶỸơưƠƯàáâãèéêìíòóôõùúýăĩũđ"
        .chars()
        .map(String::from)
        .collect();
    let viet_nfd = decomposed(&viet_nfc);
    let viet_calm: Vec<String> = " abcdeghiklmnopqrstuvxy.,ĐđNT".chars().map(String::from).collect();
    let stop: Vec<String> = [
        "ΐ",
        "ΰ",
        "ϓ",
        "ϔ",
        "ϐ",
        "ϑ",
        "\u{0387}",
        "\u{037E}",
        "\u{0385}",
        "ῶ",
        "ἀ",
        "α\u{0300}",
        "α\u{0342}",
        "α\u{0345}",
        "α\u{0301}\u{0308}",
        "ι\u{0308}\u{0301}",
        "υ\u{0308}\u{0342}",
        "ά\u{0301}",
        "ω\u{0301}\u{0345}",
        "x\u{0308}α\u{0301}",
        "\u{0301}",
        "\u{0308}",
        "a\u{0302}\u{0323}",
        "a\u{0323}\u{0302}",
        "o\u{0301}\u{031B}",
        "o\u{031B}\u{0301}",
        "u\u{031B}\u{0323}",
        "u\u{0323}\u{031B}",
        "a\u{0302}\u{0301}\u{0323}",
        "e\u{0302}\u{0301}\u{0301}",
        "â\u{0301}",
        "ơ\u{0301}",
        "ạ\u{0302}",
        "B\u{0307}",
        "d\u{0323}",
        "q\u{0323}",
        "ƀ",
        "ɓ",
        "ẚ",
        "ẛ",
        "ẞ",
        "ỻ",
        "Ĳ",
        "\u{00A0}",
        "й",
        "’",
        "😀",
        "한",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();

    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for case in 0..6000usize {
        let mut s = " ".repeat(case % 67);
        let target = (rnd() % 620) as usize;
        let stop_rate = [0u64, 2, 12, 50][case % 4];
        let greek = (case / 4) % 2 == 0;
        // 0 = dense NFC, 1 = dense NFD, 2 = back-to-back NFD, 3 = NFC and NFD mixed with the whole block.
        let mode = (case / 8) % 4;
        let (nfc_p, nfd_p, calm_p, all_p) = if greek {
            (&greek_nfc, &greek_nfd, &greek_calm, &greek_all)
        } else {
            (&viet_nfc, &viet_nfd, &viet_calm, &viet_all)
        };
        while s.len() < target {
            let r = rnd();
            let k = (r >> 16) as usize;
            let piece = if r % 1000 < stop_rate {
                &stop[k % stop.len()]
            } else if mode == 2 {
                &nfd_p[k % nfd_p.len()]
            } else if mode == 3 && r % 5 == 0 {
                &all_p[k % all_p.len()]
            } else if r % 3 != 0 {
                if mode == 1 || (mode == 3 && r % 2 == 0) {
                    &nfd_p[k % nfd_p.len()]
                } else {
                    &nfc_p[k % nfc_p.len()]
                }
            } else {
                &calm_p[k % calm_p.len()]
            };
            s.push_str(piece);
        }
        let tag = format!("{} case={case}", if greek { "greek" } else { "viet" });
        let want_c = icu_c.normalize(&s);
        let want_d = icu_d.normalize(&s);
        let want_kc = icu_kc.normalize(&s);
        let want_kd = icu_kd.normalize(&s);
        check_both(&s, &want_c, &tag);
        check_both_nfd(&s, &want_d, &tag);
        check_both_nfkc(&s, &want_kc, &tag);
        check_both_nfkd(&s, &want_kd, &tag);
        // The decomposed and composed forms of the same text exercise the opposite kernel densely.
        check_both(&want_d, &want_c, &tag);
        check_both_nfd(&want_c, &want_d, &tag);
        check_both_nfkc(&want_kd, &want_kc, &tag);
        check_both_nfkd(&want_kc, &want_kd, &tag);
        let mut o = String::from("x");
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            xanthos::nfc_into_avx2(&want_d, &mut o);
            assert_eq!(&o[1..], &*want_c, "nfc_into_avx2 mismatch on {tag}");
            o.truncate(1);
            xanthos::nfd_into_avx2(&want_c, &mut o);
            assert_eq!(&o[1..], &*want_d, "nfd_into_avx2 mismatch on {tag}");
            o.truncate(1);
        }
        xanthos::nfc_into(&want_d, &mut o);
        assert_eq!(&o[1..], &*want_c, "nfc_into mismatch on {tag}");
        o.truncate(1);
        xanthos::nfd_into(&want_c, &mut o);
        assert_eq!(&o[1..], &*want_d, "nfd_into mismatch on {tag}");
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

#[test]
fn arabic_and_tamil_nfc_stream_boundaries_and_fuzz() {
    let icu_c = ComposingNormalizer::new_nfc();
    let icu_kc = ComposingNormalizer::new_nfkc();

    // 1. Arabic NFD->NFC streaming: sweep all 64 block alignments + every composing pair,
    //    harakat, NFKC-compat `U+0675..0678`, double marks, and non-Arabic stops.
    let ar_pieces = [
        "\u{0627}\u{0653}", // ا + maddah -> آ
        "\u{0627}\u{0654}", // ا + hamza above -> أ
        "\u{0627}\u{0655}", // ا + hamza below -> إ
        "\u{0648}\u{0654}", // و + hamza above -> ؤ
        "\u{064A}\u{0654}", // ي + hamza above -> ئ
        "\u{0628}",         // ب
        "\u{0644}",         // ل
        "\u{0665}",         // ٥ (Arabic-Indic digit)
        "\u{060C}",         // ، (Arabic comma)
        "\u{0623}",         // precomposed أ
        " ",
        "x",
    ];
    let ar_stops = [
        "\u{064E}",         // fatha (ccc=30)
        "\u{0651}\u{064E}", // shadda + fatha
        "\u{0654}",         // orphan hamza above
        "\u{0653}\u{0654}", // double mark
        "\u{0675}",         // NFKC compat high hamza alef
        "\u{06D5}\u{0654}", // Persian ە + hamza -> ۀ
        "\u{0301}",         // Latin acute
        "\u{00A0}",         // NBSP (NFKC)
    ];
    for pad in 0..64usize {
        let mut s = "\u{0627}\u{0654}".to_string();
        s.push_str(&"a".repeat(pad));
        for k in 0..40usize {
            s.push_str(ar_pieces[(k * 3 + pad) % ar_pieces.len()]);
        }
        s.push_str(ar_pieces[pad % 5]); // composing cluster right before stop
        s.push_str(ar_stops[pad % ar_stops.len()]);
        s.push_str("\u{0627}\u{0654}\u{0648}\u{0654}\u{064A}\u{0654}\u{0627}\u{0655}\u{0627}\u{0653}");
        let tag = format!("arabic_stream pad={pad}");
        check_both(&s, &icu_c.normalize(&s), &tag);
        check_both_nfkc(&s, &icu_kc.normalize(&s), &tag);
    }

    // 2. Tamil NFD->NFC streaming: sweep all 64 block alignments + all 4 compositions,
    //    standalone `ா`, virama `்`, precomposed `ொ/ோ/ௌ/ஔ`, double marks, and stops.
    let ta_pieces = [
        "\u{0B92}\u{0BD7}",                 // ஒ + ௗ -> ஔ
        "\u{0BC6}\u{0BBE}",                 // ெ + ா -> ொ
        "\u{0BC7}\u{0BBE}",                 // ே + ா -> ோ
        "\u{0BC6}\u{0BD7}",                 // ெ + ௗ -> ௌ
        "\u{0B95}\u{0BBE}",                 // க + ா (calm!)
        "\u{0B95}\u{0BCD}",                 // க + ் (virama calm!)
        "\u{0BA4}",                         // த
        "\u{0BAE}\u{0BBF}\u{0BB4}\u{0BCD}", // மிழ்
        "\u{0BCA}",                         // precomposed ொ
        " ",
        "a",
    ];
    let ta_stops = [
        "\u{0BCD}",         // virama right after composed cluster
        "\u{0BCD}\u{0BCD}", // double virama
        "\u{0BD7}",         // standalone ௗ
        "\u{0BBE}",         // extra ா
        "\u{0301}",         // Latin combining acute
        "\u{093C}",         // Devanagari nukta
        "\u{00A0}",         // NBSP (NFKC)
        "e\u{0301}",        // Latin NFD
    ];
    for pad in 0..64usize {
        let mut s = "\u{0BC6}\u{0BBE}".to_string();
        s.push_str(&"a".repeat(pad));
        for k in 0..32usize {
            s.push_str(ta_pieces[(k * 5 + pad) % ta_pieces.len()]);
        }
        s.push_str(ta_pieces[pad % 4]); // composing 6-byte Tamil cluster right before stop
        s.push_str(ta_stops[pad % ta_stops.len()]);
        s.push_str("\u{0B95}\u{0BC6}\u{0BBE}\u{0B95}\u{0BC7}\u{0BBE}\u{0B95}\u{0BC6}\u{0BD7}\u{0B92}\u{0BD7}");
        let tag = format!("tamil_stream pad={pad}");
        check_both(&s, &icu_c.normalize(&s), &tag);
        check_both_nfkc(&s, &icu_kc.normalize(&s), &tag);
    }

    // 3. Randomized differential fuzz across Arabic + Tamil + Devanagari + Cyrillic + mixed scripts.
    let mix = [
        "\u{0627}",
        "\u{0648}",
        "\u{064A}",
        "\u{0653}",
        "\u{0654}",
        "\u{0655}",
        "\u{064E}",
        "\u{0623}",
        "\u{0675}",
        "\u{0B92}",
        "\u{0B94}",
        "\u{0B95}",
        "\u{0BBE}",
        "\u{0BC6}",
        "\u{0BC7}",
        "\u{0BCA}",
        "\u{0BCD}",
        "\u{0BD7}",
        "\u{0438}\u{0306}",
        "\u{0435}\u{0308}",
        "\u{0915}\u{093C}",
        " ",
        "a",
        "é",
        "e\u{0301}",
    ];
    let mut state = 0xA4A8_7A31_9123_4567u64;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for case in 0..1000usize {
        let target = 40 + (rnd() % 240) as usize;
        let mut s = String::with_capacity(target + 8);
        let base = if case % 3 == 0 {
            0..9
        } else if case % 3 == 1 {
            9..18
        } else {
            0..mix.len()
        };
        let span = base.end - base.start;
        while s.len() < target {
            s.push_str(mix[base.start + (rnd() as usize % span)]);
        }
        let tag = format!("ar_ta_fuzz case={case}");
        check_both(&s, &icu_c.normalize(&s), &tag);
        check_both_nfkc(&s, &icu_kc.normalize(&s), &tag);
    }

    // 4. Verify `nfc_or_borrow` / `nfkc_or_borrow` borrow when clean and reuse scratch when dirty.
    let mut scratch = String::new();
    let clean_short = "Příliš žluťoučký kůň";
    let r = xanthos::nfc_or_borrow(clean_short, &mut scratch);
    assert!(std::ptr::eq(r.as_ptr(), clean_short.as_ptr()));
    assert_eq!(scratch.capacity(), 0);

    let clean_long = "Příliš žluťoučký kůň úpěl ďábelské ódy. ".repeat(4);
    let r = xanthos::nfc_or_borrow(&clean_long, &mut scratch);
    assert!(std::ptr::eq(r.as_ptr(), clean_long.as_ptr()));
    assert_eq!(scratch.capacity(), 0);

    let dirty_long = "Pr\u{030c}i\u{0301}lis\u{030c} z\u{030c}lut\u{030c}oucky\u{0301} ku\u{030a}n\u{030c} ".repeat(4);
    let r = xanthos::nfc_or_borrow(&dirty_long, &mut scratch);
    assert_eq!(r, &*icu_c.normalize(&dirty_long));
    let ptr = scratch.as_ptr();
    let cap = scratch.capacity();
    assert!(cap > 0);

    for s in [
        "cafe\u{0301}",
        "Pr\u{030c}i\u{0301}lis\u{030c} z\u{030c}lut\u{030c}oucky\u{0301}",
        "Tie\u{0302}\u{0301}ng Vie\u{0302}\u{0323}t",
        "\u{0627}\u{0654}\u{0648}\u{0654}\u{064A}\u{0654}",
        "\u{0BC6}\u{0BBE}\u{0BC7}\u{0BBE}\u{0B92}\u{0BD7}",
    ] {
        let got = xanthos::nfc_or_borrow(s, &mut scratch);
        assert_eq!(got, &*icu_c.normalize(s));
        let got_k = xanthos::nfkc_or_borrow(s, &mut scratch);
        assert_eq!(got_k, &*icu_kc.normalize(s));
    }
    assert_eq!(scratch.as_ptr(), ptr);
    assert_eq!(scratch.capacity(), cap);
}
