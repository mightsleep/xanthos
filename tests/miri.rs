//! Fast, provenance-focused Miri test suite covering every unsafe path Miri can execute:
//! `DstBuf` raw pointers & growth, `SpanBuf` stack-to-heap spill (`> 64` marks), `tables.rs`
//! unchecked lookups, `portable.rs` 64-bit SWAR unaligned reads, `avx2.rs` 32B scanner + both
//! AVX2 Hangul kernels, the AVX2 Greek and Latin/Vietnamese kernels, and their exit retracts.

use icu_normalizer::{ComposingNormalizer, DecomposingNormalizer};

fn check_all_forms(s: &str) {
    let icu_c = ComposingNormalizer::new_nfc();
    let icu_d = DecomposingNormalizer::new_nfd();
    let icu_kc = ComposingNormalizer::new_nfkc();
    let icu_kd = DecomposingNormalizer::new_nfkd();

    let exp_c = icu_c.normalize(s);
    let exp_d = icu_d.normalize(s);
    let exp_kc = icu_kc.normalize(s);
    let exp_kd = icu_kd.normalize(s);

    assert_eq!(xanthos::nfc(s).as_ref(), exp_c.as_ref());
    assert_eq!(xanthos::is_nfc(s), s == exp_c.as_ref());
    assert_eq!(xanthos::nfd(s).as_ref(), exp_d.as_ref());
    assert_eq!(xanthos::is_nfd(s), s == exp_d.as_ref());
    assert_eq!(xanthos::nfkc(s).as_ref(), exp_kc.as_ref());
    assert_eq!(xanthos::is_nfkc(s), s == exp_kc.as_ref());
    assert_eq!(xanthos::nfkd(s).as_ref(), exp_kd.as_ref());
    assert_eq!(xanthos::is_nfkd(s), s == exp_kd.as_ref());

    let mut buf = String::from("p:");
    xanthos::nfc_into(s, &mut buf);
    assert_eq!(&buf[2..], exp_c.as_ref());
    buf.truncate(2);
    xanthos::nfd_into(s, &mut buf);
    assert_eq!(&buf[2..], exp_d.as_ref());
    buf.truncate(2);
    xanthos::nfkc_into(s, &mut buf);
    assert_eq!(&buf[2..], exp_kc.as_ref());
    buf.truncate(2);
    xanthos::nfkd_into(s, &mut buf);
    assert_eq!(&buf[2..], exp_kd.as_ref());
}

#[test]
fn miri_scripts_and_boundaries() {
    // Greek and Vietnamese, precomposed and decomposed, across several 28 B / 30 B blocks of the AVX2
    // streaming kernels: one and two marks, horn, stops (`ΐ`, `ϓ`, a third mark, `B + U+0307`).
    let greek =
        "Καλημέρα κόσμε, τί κάνεις; Ϊ ϋ ΐ ϓ α\u{0301} ε\u{0301} ι\u{0308} υ\u{0308}\u{0301} ω\u{0301}ς «ό» ".repeat(4);
    let viet = "Tiếng Việt: Trường Đại học Quốc gia Hà Nội, ờ ở ỡ ư ơ Ư Ơ a\u{0302}\u{0301} o\u{031B}\u{0323} e\u{0309} u\u{0323}\u{031B} B\u{0307} a\u{0302}\u{0301}\u{0323} ".repeat(4);
    let icu_d = DecomposingNormalizer::new_nfd();
    let cases = [
        icu_d.normalize(&greek).into_owned(),
        icu_d.normalize(&viet).into_owned(),
        greek,
        viet,
        String::new(),
        "plain ascii longer than sixty-four bytes so every SIMD and SWAR loop runs at least twice!!".into(),
        "Příliš žluťoučký kůň úpěl ďábelské ódy. Übermäßige Größe, café résumé naïve Ĳĳſ — cafe\u{0301} r\u{030C}e\u{0301}sume\u{0301} x\u{0301} e\u{0323} \u{00A0} ﬁ ² Ω \u{2126} ".repeat(3),
        "Привет мир АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ йё ЙЁ и\u{0306} е\u{0308} И\u{0306} Е\u{0308} «тест» ".repeat(4),
        "日本語のひらがなとカタカナ（テスト）：がぎぐげご ダパバポ か\u{3099} タ\u{3099} ハ\u{309A} う\u{3099} 漢字・ー、。「」が\u{0334} ".repeat(4),
        "العربية हिन्दी தமிழ் ภาษาไทย 😀🎉 ".repeat(3),
        // Hangul NFC <-> NFD across multiple 16B / 48B / 56B / 60B blocks, calm copies, cut syllables,
        // combining marks after Hangul/ASCII/Cyrillic, double T, and U+D780..D7A3 boundaries:
        format!(
            "{}한국어 위키백과 (2025) 漢字 · \u{00A0} 힣 \u{D780}\u{D7A3}\u{D7A4} ",
            " ".repeat(11)
        )
        .repeat(3),
        format!(
            "{}\u{1100}\u{1161}\u{11A8} \u{1112}\u{1175}\u{11C2} \u{110B}\u{1165} 漢字 \u{00A0} И\u{0306} e\u{0301} \u{1100}\u{1161}\u{11A8}\u{11A9} ",
            " ".repeat(13)
        )
        .repeat(3),
        // SpanBuf heap-spill (> 64 combining marks in a single cluster) + DstBuf reallocation:
        format!("a{}", "\u{0323}\u{0301}".repeat(40)),
    ];

    for case in &cases {
        check_all_forms(case);
    }
}
