#![no_main]

use std::borrow::Cow;
use std::cell::RefCell;

use icu_normalizer::{
    ComposingNormalizer, ComposingNormalizerBorrowed, DecomposingNormalizer, DecomposingNormalizerBorrowed,
};
use libfuzzer_sys::{Corpus, fuzz_target};

struct Oracle {
    nfc: ComposingNormalizerBorrowed<'static>,
    nfd: DecomposingNormalizerBorrowed<'static>,
    nfkc: ComposingNormalizerBorrowed<'static>,
    nfkd: DecomposingNormalizerBorrowed<'static>,
    buf: String,
}

impl Oracle {
    fn new() -> Self {
        Self {
            nfc: ComposingNormalizer::new_nfc(),
            nfd: DecomposingNormalizer::new_nfd(),
            nfkc: ComposingNormalizer::new_nfkc(),
            nfkd: DecomposingNormalizer::new_nfkd(),
            buf: String::with_capacity(512),
        }
    }
}

thread_local! {
    static ORACLE: RefCell<Oracle> = RefCell::new(Oracle::new());
}

fn check_tier(
    tag: &str,
    s: &str,
    exp: &str,
    norm: fn(&str) -> Cow<'_, str>,
    is_norm: fn(&str) -> bool,
    into: fn(&str, &mut String),
    buf: &mut String,
) {
    let out = norm(s);
    assert_eq!(out.as_ref(), exp, "{tag}: output mismatch for {s:?}");
    let unchanged = s == exp;
    assert_eq!(
        matches!(out, Cow::Borrowed(_)),
        unchanged,
        "{tag}: Cow variant mismatch for {s:?}"
    );
    assert_eq!(is_norm(s), unchanged, "{tag}: is_* mismatch for {s:?}");

    const PREFIX: &str = "p:";
    buf.clear();
    buf.push_str(PREFIX);
    into(s, buf);
    assert_eq!(&buf[PREFIX.len()..], exp, "{tag}: *_into mismatch for {s:?}");
}

fuzz_target!(|data: &[u8]| -> Corpus {
    let Ok(s) = core::str::from_utf8(data) else {
        return Corpus::Reject;
    };

    ORACLE.with(|cell| {
        let mut o = cell.borrow_mut();
        let exp_c = o.nfc.normalize(s);
        let exp_d = o.nfd.normalize(s);
        let exp_kc = o.nfkc.normalize(s);
        let exp_kd = o.nfkd.normalize(s);

        let buf = &mut o.buf;

        // Default dispatched tier (AVX-512 / AVX2 / NEON / portable).
        check_tier("nfc", s, &exp_c, xanthos::nfc, xanthos::is_nfc, xanthos::nfc_into, buf);
        check_tier("nfd", s, &exp_d, xanthos::nfd, xanthos::is_nfd, xanthos::nfd_into, buf);
        check_tier(
            "nfkc",
            s,
            &exp_kc,
            xanthos::nfkc,
            xanthos::is_nfkc,
            xanthos::nfkc_into,
            buf,
        );
        check_tier(
            "nfkd",
            s,
            &exp_kd,
            xanthos::nfkd,
            xanthos::is_nfkd,
            xanthos::nfkd_into,
            buf,
        );

        // AVX2 tier (when compiled on x86_64).
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            check_tier(
                "nfc_avx2",
                s,
                &exp_c,
                xanthos::nfc_avx2,
                xanthos::is_nfc_avx2,
                xanthos::nfc_into_avx2,
                buf,
            );
            check_tier(
                "nfd_avx2",
                s,
                &exp_d,
                xanthos::nfd_avx2,
                xanthos::is_nfd_avx2,
                xanthos::nfd_into_avx2,
                buf,
            );
            check_tier(
                "nfkc_avx2",
                s,
                &exp_kc,
                xanthos::nfkc_avx2,
                xanthos::is_nfkc_avx2,
                xanthos::nfkc_into_avx2,
                buf,
            );
            check_tier(
                "nfkd_avx2",
                s,
                &exp_kd,
                xanthos::nfkd_avx2,
                xanthos::is_nfkd_avx2,
                xanthos::nfkd_into_avx2,
                buf,
            );
        }

        // Portable 64-bit SWAR tier.
        check_tier(
            "nfc_portable",
            s,
            &exp_c,
            xanthos::nfc_portable,
            xanthos::is_nfc_portable,
            xanthos::nfc_into_portable,
            buf,
        );
        check_tier(
            "nfd_portable",
            s,
            &exp_d,
            xanthos::nfd_portable,
            xanthos::is_nfd_portable,
            xanthos::nfd_into_portable,
            buf,
        );
        check_tier(
            "nfkc_portable",
            s,
            &exp_kc,
            xanthos::nfkc_portable,
            xanthos::is_nfkc_portable,
            xanthos::nfkc_into_portable,
            buf,
        );
        check_tier(
            "nfkd_portable",
            s,
            &exp_kd,
            xanthos::nfkd_portable,
            xanthos::is_nfkd_portable,
            xanthos::nfkd_into_portable,
            buf,
        );

        // Idempotence and zero-copy borrow on already-normalized forms.
        assert!(matches!(xanthos::nfc(&exp_c), Cow::Borrowed(_)));
        assert!(matches!(xanthos::nfd(&exp_d), Cow::Borrowed(_)));
        assert!(matches!(xanthos::nfkc(&exp_kc), Cow::Borrowed(_)));
        assert!(matches!(xanthos::nfkd(&exp_kd), Cow::Borrowed(_)));
    });

    Corpus::Keep
});
