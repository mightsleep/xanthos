//! Structured differential fuzzer verifying all backends (AVX-512 / AVX2 / NEON / portable),
//! all four UAX #15 forms (`nfc`, `nfd`, `nfkc`, `nfkd`), `is_*`, `*_into`, `Cow` borrowing,
//! idempotence, and UAX #15 algebraic identities against `icu_normalizer`.
//!
//! Default runs 30,000 structured inputs (fast enough for CI / `cargo nextest run --release`).
//! Crank it up locally with:
//! ```text
//! XANTHOS_FUZZ_ITERS=200000 cargo nextest run --release --test fuzz
//! ```

mod common;

use std::borrow::Cow;

use common::{check_both, check_both_nfd, check_both_nfkc, check_both_nfkd, require_nextest};
use icu_normalizer::{
    ComposingNormalizer, ComposingNormalizerBorrowed, DecomposingNormalizer, DecomposingNormalizerBorrowed,
};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn usize(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.usize(hi - lo + 1)
    }
    fn pick<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[self.usize(xs.len())]
    }
    fn char_range(&mut self, lo: u32, hi: u32) -> char {
        loop {
            let cp = lo + (self.next() % (hi - lo + 1) as u64) as u32;
            if let Some(c) = char::from_u32(cp) {
                return c;
            }
        }
    }
}

fn iters_per_gen() -> usize {
    std::env::var("XANTHOS_FUZZ_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5_000)
}

/// Target lengths clustered tightly around SIMD, short-path, and fixed-stride boundaries.
const HOT_LENS: &[usize] = &[
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 18, 24, 31, 32, 33, 34, 47, 48, 49, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    64, 65, 66, 67, 72, 95, 96, 127, 128, 129, 160,
];

fn pick_target_len(rng: &mut Rng) -> usize {
    if rng.usize(3) != 0 {
        *rng.pick(HOT_LENS)
    } else {
        rng.range(0, 220)
    }
}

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

    fn verify(&mut self, s: &str, ctx: &str) {
        let exp_c = self.nfc.normalize(s);
        let exp_d = self.nfd.normalize(s);
        let exp_kc = self.nfkc.normalize(s);
        let exp_kd = self.nfkd.normalize(s);

        check_both(s, &exp_c, ctx);
        check_both_nfd(s, &exp_d, ctx);
        check_both_nfkc(s, &exp_kc, ctx);
        check_both_nfkd(s, &exp_kd, ctx);

        // Verify `*_into` appending to a non-empty buffer (catching any stale-prefix or capacity bug).
        let prefix = "p:";
        for (tag, f_into, exp) in [
            ("nfc_into", xanthos::nfc_into as fn(&str, &mut String), exp_c.as_ref()),
            ("nfd_into", xanthos::nfd_into, exp_d.as_ref()),
            ("nfkc_into", xanthos::nfkc_into, exp_kc.as_ref()),
            ("nfkd_into", xanthos::nfkd_into, exp_kd.as_ref()),
        ] {
            self.buf.clear();
            self.buf.push_str(prefix);
            f_into(s, &mut self.buf);
            assert_eq!(&self.buf[prefix.len()..], exp, "{tag} mismatch on {ctx}: input={s:?}");
        }

        // Verify UAX #15 idempotence + zero-alloc `Cow::Borrowed` on already-normalized outputs,
        // plus canonical/compatibility closure identities.
        assert!(
            matches!(xanthos::nfc(&exp_c), Cow::Borrowed(_)),
            "nfc not idempotent on {ctx}"
        );
        assert!(
            matches!(xanthos::nfd(&exp_d), Cow::Borrowed(_)),
            "nfd not idempotent on {ctx}"
        );
        assert!(
            matches!(xanthos::nfkc(&exp_kc), Cow::Borrowed(_)),
            "nfkc not idempotent on {ctx}"
        );
        assert!(
            matches!(xanthos::nfkd(&exp_kd), Cow::Borrowed(_)),
            "nfkd not idempotent on {ctx}"
        );
        assert_eq!(
            xanthos::nfd(&exp_c).as_ref(),
            exp_d.as_ref(),
            "nfd(nfc(s)) != nfd(s) on {ctx}"
        );
        assert_eq!(
            xanthos::nfc(&exp_d).as_ref(),
            exp_c.as_ref(),
            "nfc(nfd(s)) != nfc(s) on {ctx}"
        );
        assert_eq!(
            xanthos::nfkc(&exp_c).as_ref(),
            exp_kc.as_ref(),
            "nfkc(nfc(s)) != nfkc(s) on {ctx}"
        );
        assert_eq!(
            xanthos::nfkd(&exp_d).as_ref(),
            exp_kd.as_ref(),
            "nfkd(nfd(s)) != nfkd(s) on {ctx}"
        );
    }
}

/// Slice a random sub-window on arbitrary byte alignment (`ptr % 64`) from a generated buffer,
/// ensuring leading/trailing memory outside the slice never leaks into SIMD loads.
fn random_subslice<'a>(buf: &'a str, rng: &mut Rng) -> &'a str {
    if buf.is_empty() || rng.usize(2) == 0 {
        return buf;
    }
    let mut start = rng.usize(buf.len());
    while start < buf.len() && !buf.is_char_boundary(start) {
        start += 1;
    }
    let mut end = start + rng.usize(buf.len() - start + 1);
    while end > start && !buf.is_char_boundary(end) {
        end -= 1;
    }
    &buf[start..end]
}

#[test]
fn must_run_under_nextest() {
    require_nextest();
}

/// 1. Full-Unicode hot-region chaos across all scripts & boundary lengths.
#[test]
fn fuzz_unicode_hot_regions() {
    let mut rng = Rng(0xA1B2_C3D4_E5F6_0718);
    let mut oracle = Oracle::new();
    let n = iters_per_gen();
    let mut s = String::with_capacity(256);

    for iter in 0..n {
        s.clear();
        let target = pick_target_len(&mut rng);
        while s.len() < target {
            let c = match rng.usize(16) {
                0 => rng.char_range(0x0020, 0x007E),    // ASCII
                1 => rng.char_range(0x0080, 0x017F),    // Latin-1 + Ext-A
                2 => rng.char_range(0x0300, 0x036F),    // Combining Diacritical Marks
                3 => rng.char_range(0x0400, 0x045F),    // Cyrillic
                4 => rng.char_range(0x0600, 0x06FF),    // Arabic
                5 => rng.char_range(0x0900, 0x097F),    // Devanagari
                6 => rng.char_range(0x0B80, 0x0BFF),    // Tamil
                7 => rng.char_range(0x0E00, 0x0E7F),    // Thai
                8 => rng.char_range(0x1100, 0x11FF),    // Hangul Jamo
                9 => rng.char_range(0x2000, 0x214F),    // General Punctuation + Letterlike (U+2126, U+212B)
                10 => rng.char_range(0x3000, 0x30FF),   // CJK Punctuation + Kana
                11 => rng.char_range(0xAC00, 0xD7B0),   // Hangul Syllables + just past U+D7A3
                12 => rng.char_range(0xFB00, 0xFDFF),   // Alphabetic/Arabic Presentation Forms
                13 => rng.char_range(0xFE70, 0xFFEF),   // Fullwidth / Halfwidth / Specials
                14 => rng.char_range(0x1F000, 0x1FAFF), // Emoji & SMP symbols
                _ => rng.char_range(0x0000, 0x10_FFFF), // Entire Unicode scalar space
            };
            s.push(c);
        }
        let sub = random_subslice(&s, &mut rng);
        oracle.verify(sub, &format!("hot_regions#{iter}"));
    }
}

/// 2. Hangul boundary, partial-jamo, and exit-retract stress (`L/V/T`, syllables, `U+D7A4`, marks).
#[test]
fn fuzz_hangul_boundaries() {
    let mut rng = Rng(0x2345_6789_ABCD_EF01);
    let mut oracle = Oracle::new();
    let n = iters_per_gen();
    let mut s = String::with_capacity(256);

    for iter in 0..n {
        s.clear();
        let target = pick_target_len(&mut rng);
        while s.len() < target {
            match rng.usize(12) {
                0..=2 => s.push(rng.char_range(0xAC00, 0xD7A3)), // Precomposed Hangul syllable
                3 => {
                    // Valid NFD Hangul L+V or L+V+T
                    s.push(rng.char_range(0x1100, 0x1112));
                    s.push(rng.char_range(0x1161, 0x1175));
                    if rng.usize(2) == 0 {
                        s.push(rng.char_range(0x11A8, 0x11C2));
                    }
                }
                4 => s.push(rng.char_range(0x1100, 0x1115)), // Isolated L (including non-modern 1113..1115)
                5 => s.push(rng.char_range(0x1160, 0x1178)), // Isolated V (including 1160, 1176..1178)
                6 => s.push(rng.char_range(0x11A7, 0x11C5)), // Isolated T (including 11A7, 11C3..11C5)
                7 => s.push(*rng.pick(&['\u{D7A3}', '\u{D7A4}', '\u{D780}', '\u{ABFF}', '\u{EA00}'])),
                8 => s.push(*rng.pick(&[' ', '\n', 'a', '0', '\u{00A0}', '\u{3000}'])),
                9 => s.push(*rng.pick(&['\u{0301}', '\u{0323}', '\u{0334}', '\u{3099}'])), // Marks after Hangul
                10 => s.push(rng.char_range(0x4E00, 0x4E40)),                              // Hanja (calm CJK)
                _ => s.push(*rng.pick(&['é', '\u{FB01}', '\u{FF21}', '\u{2126}'])),
            }
        }
        let sub = random_subslice(&s, &mut rng);
        oracle.verify(sub, &format!("hangul#{iter}"));
    }
}

/// 3. Kana, Fullwidth ASCII, U+3000, and Latin streaming kernels + combining mark chaos.
#[test]
fn fuzz_kana_fullwidth_latin() {
    let mut rng = Rng(0x3456_789A_BCDE_F012);
    let mut oracle = Oracle::new();
    let n = iters_per_gen();
    let mut s = String::with_capacity(256);

    const LATIN_MARKS: &[char] = &[
        '\u{0300}', '\u{0301}', '\u{0302}', '\u{0303}', '\u{0304}', '\u{0306}', '\u{0308}', '\u{030A}', '\u{030C}',
        '\u{031B}', '\u{0323}', '\u{0327}', '\u{0334}',
    ];

    for iter in 0..n {
        s.clear();
        let target = pick_target_len(&mut rng);
        let mode = iter % 3;
        while s.len() < target {
            if mode == 0 {
                // Kana + Fullwidth + U+3000 + halfwidth + CJK
                match rng.usize(10) {
                    0..=2 => s.push(rng.char_range(0x3041, 0x30FA)),
                    3 => s.push(*rng.pick(&['\u{3099}', '\u{309A}', '\u{309B}', '\u{309C}'])),
                    4 => s.push(rng.char_range(0xFF01, 0xFF5E)), // Fullwidth ASCII
                    5 => s.push(*rng.pick(&['\u{3000}', '\u{FF00}', '\u{FF5F}', '\u{FF60}', ' '])),
                    6 => s.push(rng.char_range(0xFF65, 0xFF9F)), // Halfwidth Katakana
                    7 => s.push(rng.char_range(0x4E00, 0x4E30)),
                    8 => s.push(*rng.pick(&['\u{0301}', '\u{0323}', '\u{0334}'])),
                    _ => s.push(rng.char_range(0x0020, 0x007E)),
                }
            } else if mode == 1 {
                // Latin-1 / Ext-A + ASCII + combining marks
                match rng.usize(8) {
                    0..=2 => s.push(rng.char_range(0x0041, 0x007A)),
                    3..=4 => s.push(rng.char_range(0x00C0, 0x017F)),
                    5..=6 => s.push(*rng.pick(LATIN_MARKS)),
                    _ => s.push(*rng.pick(&[' ', '\u{00A0}', '\u{0132}', '\u{017F}', '\u{FB01}', 'ß'])),
                }
            } else {
                // Mixed Cyrillic + Latin + Kana + Compat
                match rng.usize(8) {
                    0..=1 => s.push(rng.char_range(0x0400, 0x045F)),
                    2 => s.push(*rng.pick(&['\u{0306}', '\u{0308}', '\u{0301}', '\u{0323}'])),
                    3 => s.push(rng.char_range(0x304B, 0x30DA)),
                    4 => s.push(*rng.pick(&['\u{3099}', '\u{309A}', '\u{3000}', '\u{FF21}'])),
                    5 => s.push(rng.char_range(0x00C0, 0x017F)),
                    6 => s.push(*rng.pick(&['\u{2126}', '\u{212B}', '\u{00B2}', '\u{2460}', '\u{FB01}'])),
                    _ => s.push(rng.char_range(0x0020, 0x007E)),
                }
            }
        }
        let sub = random_subslice(&s, &mut rng);
        oracle.verify(sub, &format!("kana_latin#{iter}"));
    }
}

/// 4. Global script & safe-mark filter stress (all 9 Indic scripts, Sinhala, Thai, Lao, Myanmar,
///    Khmer, Greek, Hebrew, Persian/Urdu, Georgian, Ethiopic, Vietnamese across SIMD boundaries).
#[test]
fn fuzz_indic_thai_clusters() {
    let mut rng = Rng(0x4567_89AB_CDEF_0123);
    let mut oracle = Oracle::new();
    let n = iters_per_gen();
    let mut s = String::with_capacity(256);

    const HI_HOT: &[char] = &[
        '\u{0915}', '\u{0928}', '\u{0929}', '\u{0930}', '\u{0931}', '\u{0933}', '\u{0934}', '\u{093C}', '\u{094D}',
        '\u{0951}', '\u{0958}', '\u{095F}', ' ', 'a',
    ];
    const INDIC_OTHER: &[char] = &[
        // Bengali, Gurmukhi, Gujarati, Oriya, Telugu, Kannada, Malayalam, Sinhala
        '\u{0995}', '\u{09BC}', '\u{09BE}', '\u{09C7}', '\u{09CB}', '\u{09CD}', '\u{09D7}', '\u{09DC}', '\u{09FE}',
        '\u{0A15}', '\u{0A33}', '\u{0A36}', '\u{0A3C}', '\u{0A4D}', '\u{0A59}', '\u{0A95}', '\u{0ABC}', '\u{0ACD}',
        '\u{0B15}', '\u{0B3C}', '\u{0B3E}', '\u{0B47}', '\u{0B4D}', '\u{0B56}', '\u{0B57}', '\u{0C15}', '\u{0C3C}',
        '\u{0C46}', '\u{0C4D}', '\u{0C55}', '\u{0C56}', '\u{0C95}', '\u{0CBF}', '\u{0CBC}', '\u{0CC2}', '\u{0CC6}',
        '\u{0CCA}', '\u{0CCD}', '\u{0CD5}', '\u{0CD6}', '\u{0D15}', '\u{0D3B}', '\u{0D3C}', '\u{0D3E}', '\u{0D46}',
        '\u{0D47}', '\u{0D4D}', '\u{0D57}', '\u{0D9A}', '\u{0DCA}', '\u{0DCF}', '\u{0DD9}', '\u{0DDA}', '\u{0DDC}',
        '\u{0DDF}', ' ', 'a',
    ];
    const TA_HOT: &[char] = &[
        '\u{0B92}', '\u{0B94}', '\u{0B95}', '\u{0BA4}', '\u{0BBE}', '\u{0BC6}', '\u{0BC7}', '\u{0BCA}', '\u{0BCB}',
        '\u{0BCC}', '\u{0BCD}', '\u{0BD7}', ' ', 'a',
    ];
    const TH_LO_HOT: &[char] = &[
        '\u{0E01}', '\u{0E02}', '\u{0E19}', '\u{0E33}', '\u{0E38}', '\u{0E39}', '\u{0E3A}', '\u{0E48}', '\u{0E49}',
        '\u{0E4A}', '\u{0E4B}', '\u{0E4C}', '\u{0E81}', '\u{0E99}', '\u{0EB3}', '\u{0EB8}', '\u{0EB9}', '\u{0EBA}',
        '\u{0EC8}', '\u{0EC9}', '\u{0ECA}', '\u{0ECB}', '\u{0EDC}', '\u{0EDD}', ' ', 'a',
    ];
    const MY_KM_E1: &[char] = &[
        // Myanmar, Khmer, Georgian, Ethiopic, Vietnamese
        '\u{1000}', '\u{1025}', '\u{1026}', '\u{102E}', '\u{1037}', '\u{1039}', '\u{103A}', '\u{1040}', '\u{108D}',
        '\u{10D0}', '\u{10FC}', '\u{1200}', '\u{135D}', '\u{135F}', '\u{1780}', '\u{17D2}', '\u{17DD}', '\u{1E00}',
        '\u{1E9A}', '\u{1E9B}', '\u{1EC7}', '\u{1ED9}', ' ', 'a',
    ];
    const TWO_BYTE_WORLD: &[char] = &[
        // Greek, Hebrew, Persian/Urdu
        '\u{0384}', '\u{0385}', '\u{0387}', '\u{0391}', '\u{03AC}', '\u{03B1}', '\u{03C0}', '\u{03CA}', '\u{03D0}',
        '\u{03F0}', '\u{05B0}', '\u{05BC}', '\u{05C1}', '\u{05C9}', '\u{05D0}', '\u{05EA}', '\u{06C0}', '\u{06CC}',
        '\u{06D3}', '\u{06D5}', '\u{06D6}', '\u{06ED}', '\u{06F0}', ' ', 'a',
    ];

    let all: [&[char]; 6] = [HI_HOT, INDIC_OTHER, TA_HOT, TH_LO_HOT, MY_KM_E1, TWO_BYTE_WORLD];

    for iter in 0..n {
        s.clear();
        let target = pick_target_len(&mut rng);
        // Optional ASCII prefix of 0..=17 bytes to shift clusters across every lane mod 16/32/64.
        let pad = rng.usize(18);
        for _ in 0..pad {
            s.push(b'a' as char);
        }
        let palette = if iter % 7 < 6 { all[iter % 7] } else { &[][..] };
        while s.len() < target + pad {
            if !palette.is_empty() && rng.usize(8) != 0 {
                s.push(*rng.pick(palette));
            } else {
                let p = *rng.pick(&all);
                s.push(*rng.pick(p));
            }
        }
        let sub = random_subslice(&s, &mut rng);
        oracle.verify(sub, &format!("indic_thai#{iter}"));
    }
}

/// 5. Pathological combining clusters: `SpanBuf` heap spill (> 64 marks), multi-`ccc` reordering,
///    compat-without-left-reset, and canonical singletons.
#[test]
fn fuzz_combining_and_spill() {
    let mut rng = Rng(0x5678_9ABC_DEF0_1234);
    let mut oracle = Oracle::new();
    // Fewer iterations since each string has dense combining clusters (~10x heavier per call).
    let n = (iters_per_gen() / 4).max(500);
    let mut s = String::with_capacity(512);

    const MULTI_CCC: &[char] = &[
        '\u{0300}', // 230
        '\u{0301}', // 230
        '\u{0308}', // 230
        '\u{031B}', // 216
        '\u{0323}', // 220
        '\u{0327}', // 202
        '\u{0334}', // 1
        '\u{0340}', // 230 (singleton -> 0300)
        '\u{0341}', // 230 (singleton -> 0301)
        '\u{0344}', // 230 (decomp -> 0308 0301)
        '\u{0345}', // 240 (iota subscript)
        '\u{05B0}', // 10 (Hebrew)
        '\u{05BC}', // 21 (Hebrew)
        '\u{05C1}', // 24 (Hebrew)
        '\u{093C}', // 7 (Devanagari nukta)
        '\u{094D}', // 9 (Devanagari virama)
        '\u{0E38}', // 103 (Thai)
        '\u{0E48}', // 107 (Thai)
        '\u{1DCE}', // 214
        '\u{3099}', // 8 (Kana)
    ];
    const STARTERS: &[char] = &[
        'a', 'e', 'o', 'u', 'A', 'Ω', '\u{2126}', '\u{212B}', '\u{00C9}', '\u{1FBE}', '\u{0F73}', '\u{FB01}',
        '\u{00B2}', '\u{0385}', '\u{1E00}', '\u{AC00}', '\u{1100}', '\u{1161}', 'か', 'が',
    ];

    for iter in 0..n {
        s.clear();
        let clusters = rng.range(1, 4);
        for _ in 0..clusters {
            if rng.usize(4) != 0 {
                s.push(*rng.pick(STARTERS));
            }
            // Occasionally exceed SpanBuf's 64-entry stack capacity to exercise heap spill.
            let marks = if iter % 16 == 0 {
                rng.range(64, 110)
            } else {
                rng.range(1, 14)
            };
            for _ in 0..marks {
                s.push(*rng.pick(MULTI_CCC));
            }
        }
        oracle.verify(&s, &format!("combining_spill#{iter}"));
    }
}

/// 6. Compat monoid edge cases: `COMPAT_LEFT_RESET` vs non-left-reset, `E2 80`, `EF`, `F0 9F`, `C2..C5`.
#[test]
fn fuzz_compat_monoid_edges() {
    let mut rng = Rng(0x6789_ABCD_EF01_2345);
    let mut oracle = Oracle::new();
    let n = iters_per_gen();
    let mut s = String::with_capacity(256);

    const COMPAT_TRICKY: &[char] = &[
        '\u{00A0}',
        '\u{00A8}',
        '\u{00AA}',
        '\u{00AF}',
        '\u{00B2}',
        '\u{00B4}',
        '\u{00B8}',
        '\u{00BC}',
        '\u{0132}',
        '\u{0133}',
        '\u{0149}',
        '\u{017F}',
        '\u{0340}',
        '\u{0344}',
        '\u{037A}',
        '\u{0385}',
        '\u{03D2}',
        '\u{03D3}',
        '\u{03D4}',
        '\u{0E33}',
        '\u{0EB3}',
        '\u{1FBE}',
        '\u{1FC1}',
        '\u{2000}',
        '\u{200A}',
        '\u{200B}',
        '\u{2011}',
        '\u{2017}',
        '\u{2024}',
        '\u{2026}',
        '\u{202F}',
        '\u{2033}',
        '\u{203C}',
        '\u{2070}',
        '\u{2126}',
        '\u{212B}',
        '\u{2460}',
        '\u{3000}',
        '\u{309B}',
        '\u{309C}',
        '\u{30FF}',
        '\u{3200}',
        '\u{3300}',
        '\u{FB00}',
        '\u{FB01}',
        '\u{FB03}',
        '\u{FDFA}',
        '\u{FE70}',
        '\u{FEFF}',
        '\u{FF01}',
        '\u{FF21}',
        '\u{FF5E}',
        '\u{FF76}',
        '\u{FF9E}',
        '\u{FF9F}',
        '\u{1D400}',
        '\u{1F100}',
        '\u{1F200}',
        '\u{1F600}',
    ];
    const NEIGHBORS: &[char] = &[
        'a', 'e', ' ', '\u{0301}', '\u{0308}', '\u{0323}', '\u{0345}', '\u{0334}', 'é', 'č', '漢', '한',
    ];

    for iter in 0..n {
        s.clear();
        let target = pick_target_len(&mut rng);
        while s.len() < target {
            if rng.usize(2) == 0 {
                s.push(*rng.pick(COMPAT_TRICKY));
            } else {
                s.push(*rng.pick(NEIGHBORS));
            }
        }
        let sub = random_subslice(&s, &mut rng);
        oracle.verify(sub, &format!("compat_monoid#{iter}"));
    }
}
