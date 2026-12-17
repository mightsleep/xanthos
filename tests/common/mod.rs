#![allow(dead_code)]

use std::borrow::Cow;

use xanthos::{
    is_nfc, is_nfc_portable, is_nfd, is_nfd_portable, is_nfkc, is_nfkc_portable, is_nfkd, is_nfkd_portable, nfc,
    nfc_portable, nfd, nfd_portable, nfkc, nfkc_portable, nfkd, nfkd_portable,
};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use xanthos::{is_nfc_avx2, is_nfd_avx2, is_nfkc_avx2, is_nfkd_avx2, nfc_avx2, nfd_avx2, nfkc_avx2, nfkd_avx2};

pub fn parse_codepoints(field: &str) -> String {
    field
        .split_whitespace()
        .map(|hex| char::from_u32(u32::from_str_radix(hex, 16).unwrap()).unwrap())
        .collect()
}

pub fn check_both(s: &str, expected: &str, ctx: &str) {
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

pub fn check_both_nfd(s: &str, expected: &str, ctx: &str) {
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

pub fn check_both_nfkc(s: &str, expected: &str, ctx: &str) {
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

pub fn check_both_nfkd(s: &str, expected: &str, ctx: &str) {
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

pub fn require_nextest() {
    assert!(
        std::env::var_os("NEXTEST").is_some() || std::env::var_os("XANTHOS_ALLOW_CARGO_TEST").is_some(),
        "run the test suite with `cargo nextest run --release` (or set XANTHOS_ALLOW_CARGO_TEST=1 to bypass)"
    );
}
