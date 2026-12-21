//! Unicode 18.0 normalization (UAX #15) at the speed of memory in every script, not only ASCII.
//!
//! Named after *Ξάνθος*, Achilles' swift, speaking horse in the *Iliad*, and the ancient
//! Lycian city of the multi-script Xanthos Obelisk.
//!
//! Pure `#![no_std]` (`alloc`), zero runtime dependencies, with automatic SIMD acceleration on
//! **x86-64** (runtime CPUID + XGETBV dispatch: AVX-512 / VBMI2 + GFNI → AVX2 → 64-bit SWAR,
//! even in `#![no_std]`) and **AArch64** (NEON `vqtbl4q_u8` + Hangul kernels), falling back to a
//! portable 64-bit SWAR engine everywhere else.
//!
//! ```
//! use std::borrow::Cow;
//! use xanthos::{Form, UNICODE_VERSION};
//!
//! assert_eq!(UNICODE_VERSION, (18, 0, 0));
//! assert!(matches!(xanthos::nfc("Příliš žluťoučký kůň"), Cow::Borrowed(_)));
//! assert_eq!(xanthos::nfc("e\u{0301}"), "é");
//! assert_eq!(xanthos::nfd("é"), "e\u{0301}");
//! assert_eq!(xanthos::nfc("\u{2126}"), "\u{03A9}");
//! assert!(xanthos::is_nfc("é"));
//! assert!(!xanthos::is_nfc("e\u{0301}"));
//! assert!(xanthos::is_nfd("e\u{0301}"));
//! assert!(!xanthos::is_nfd("é"));
//! assert_eq!(xanthos::nfkc("\u{FB01}x\u{00B2}"), "fix2");
//! assert_eq!(xanthos::nfkd("\u{00C9}\u{00B2}"), "E\u{0301}2");
//! assert!(xanthos::is_nfkc("fix2"));
//! assert!(!xanthos::is_nfkc("\u{FB01}x\u{00B2}"));
//! assert!(xanthos::is_nfkd("E\u{0301}2"));
//! assert!(!xanthos::is_nfkd("\u{00C9}\u{00B2}"));
//!
//! // Dynamic form selection and buffer reuse:
//! let mut buf = String::new();
//! Form::Nfc.normalize_into("cafe\u{0301}", &mut buf);
//! assert_eq!(buf, "café");
//! assert!(Form::Nfc.is_normalized(&buf));
//! ```
//!
//! Almost all real-world UTF-8 text is already in NFC. Every backend scans input through a
//! multi-stage calm filter that proves chunks have no combining marks (`ccc != 0`) and no
//! `Quick_Check != Yes` code points:
//!
//! 1. **Pure ASCII** (128 B/iter AVX-512, 64 B/iter AVX2 & NEON, 32 B/iter SWAR).
//! 2. **Stage-1 lead-byte filter** (`hot_lead`): clears calm UTF-8 leads (`C2..CB` Latin,
//!    `D0/D1` Cyrillic, `E4..E9` CJK, `EB..ED` Hangul, …) without loading continuation bytes.
//! 3. **Stage-2 vector filter & sticky script loops**: clears emoji (`F0 9F`), Arabic letters,
//!    Japanese kana, Hangul `EA B0..BF` / Jamo `E1 84..87`, and already-ordered Indic/Thai clusters.
//!
//! Already-normalized inputs return `Cow::Borrowed(text)` with zero allocation. When a rewrite is
//! required, dedicated out-of-line dirty-run normalizers and fixed-stride SIMD streaming kernels
//! (Hangul `NFC <-> NFD`, Kana, Fullwidth ASCII, Latin) emit into a raw-pointer `DstBuf` and
//! return to the SIMD scanner once 16 calm bytes are seen.

#![no_std]
#![warn(missing_docs)]

extern crate alloc;

use alloc::borrow::Cow;
use alloc::string::String;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod avx2;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod cpu;
mod dirty;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
mod neon;
mod portable;
mod tables;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod wide;

/// The Unicode Standard version implemented by this crate (`18.0.0`).
pub const UNICODE_VERSION: (u8, u8, u8) = (18, 0, 0);

/// One of the four Unicode Normalization Forms defined by UAX #15.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Form {
    /// Canonical Decomposition, followed by Canonical Composition (NFC).
    Nfc,
    /// Canonical Decomposition (NFD).
    Nfd,
    /// Compatibility Decomposition, followed by Canonical Composition (NFKC).
    Nfkc,
    /// Compatibility Decomposition (NFKD).
    Nfkd,
}

impl Form {
    /// Normalizes `text` into this form.
    ///
    /// Returns `Cow::Borrowed(text)` with zero allocation whenever `text` is already normalized.
    #[must_use]
    #[inline]
    pub fn normalize(self, text: &str) -> Cow<'_, str> {
        match self {
            Self::Nfc => nfc(text),
            Self::Nfd => nfd(text),
            Self::Nfkc => nfkc(text),
            Self::Nfkd => nfkd(text),
        }
    }

    /// Returns `true` iff `text` is already in this normalization form.
    #[must_use]
    #[inline]
    pub fn is_normalized(self, text: &str) -> bool {
        match self {
            Self::Nfc => is_nfc(text),
            Self::Nfd => is_nfd(text),
            Self::Nfkc => is_nfkc(text),
            Self::Nfkd => is_nfkd(text),
        }
    }

    /// Appends the normalized form of `text` to `out`, reusing `out`'s allocation.
    #[inline]
    pub fn normalize_into(self, text: &str, out: &mut String) {
        match self {
            Self::Nfc => nfc_into(text, out),
            Self::Nfd => nfd_into(text, out),
            Self::Nfkc => nfkc_into(text, out),
            Self::Nfkd => nfkd_into(text, out),
        }
    }
}

/// Normalizes `text` to Unicode 18.0 NFC.
///
/// Returns `Cow::Borrowed(text)` with zero allocation whenever `text` is already in NFC.
#[must_use]
pub fn nfc(text: &str) -> Cow<'_, str> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        // SAFETY: `cpu::level()` verified AVX-512F/BW/VL/VBMI/BITALG or AVX2 via CPUID + XGETBV.
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfc_compat::<false>(text) },
        cpu::AVX2 => return unsafe { avx2::nfc_compat::<false>(text) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return neon::nfc_compat::<false>(text);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    portable::nfc_compat::<false>(text)
}

/// Returns `true` iff `text` is already in Unicode 18.0 NFC.
#[must_use]
pub fn is_nfc(text: &str) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::is_nfc_compat::<false>(text) },
        cpu::AVX2 => return unsafe { avx2::is_nfc_compat::<false>(text) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return neon::is_nfc_compat::<false>(text);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    portable::is_nfc_from::<false>(text, 0)
}

/// Normalizes `text` to Unicode 18.0 NFD.
///
/// Returns `Cow::Borrowed(text)` with zero allocation whenever `text` is already in NFD.
#[must_use]
pub fn nfd(text: &str) -> Cow<'_, str> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfd_compat::<false>(text) },
        cpu::AVX2 => return unsafe { avx2::nfd_compat::<false>(text) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return neon::nfd_compat::<false>(text);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    portable::nfd_compat::<false>(text)
}

/// Returns `true` iff `text` is already in Unicode 18.0 NFD.
#[must_use]
pub fn is_nfd(text: &str) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::is_nfd_compat::<false>(text) },
        cpu::AVX2 => return unsafe { avx2::is_nfd_compat::<false>(text) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return neon::is_nfd_compat::<false>(text);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    portable::is_nfd_from::<false>(text, 0)
}

/// Normalizes `text` to Unicode 18.0 NFKC.
///
/// Returns `Cow::Borrowed(text)` with zero allocation whenever `text` is already in NFKC.
#[must_use]
pub fn nfkc(text: &str) -> Cow<'_, str> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfc_compat::<true>(text) },
        cpu::AVX2 => return unsafe { avx2::nfc_compat::<true>(text) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return neon::nfc_compat::<true>(text);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    portable::nfc_compat::<true>(text)
}

/// Returns `true` iff `text` is already in Unicode 18.0 NFKC.
#[must_use]
pub fn is_nfkc(text: &str) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::is_nfc_compat::<true>(text) },
        cpu::AVX2 => return unsafe { avx2::is_nfc_compat::<true>(text) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return neon::is_nfc_compat::<true>(text);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    portable::is_nfc_from::<true>(text, 0)
}

/// Normalizes `text` to Unicode 18.0 NFKD.
///
/// Returns `Cow::Borrowed(text)` with zero allocation whenever `text` is already in NFKD.
#[must_use]
pub fn nfkd(text: &str) -> Cow<'_, str> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfd_compat::<true>(text) },
        cpu::AVX2 => return unsafe { avx2::nfd_compat::<true>(text) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return neon::nfd_compat::<true>(text);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    portable::nfd_compat::<true>(text)
}

/// Returns `true` iff `text` is already in Unicode 18.0 NFKD.
#[must_use]
pub fn is_nfkd(text: &str) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::is_nfd_compat::<true>(text) },
        cpu::AVX2 => return unsafe { avx2::is_nfd_compat::<true>(text) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return neon::is_nfd_compat::<true>(text);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    portable::is_nfd_from::<true>(text, 0)
}

/// Appends the Unicode 18.0 NFC form of `text` to `out`, reusing `out`'s allocation.
pub fn nfc_into(text: &str, out: &mut String) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfc_compat_into::<false>(text, out) },
        cpu::AVX2 => return unsafe { avx2::nfc_compat_into::<false>(text, out) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return neon::nfc_compat_into::<false>(text, out);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    portable::nfc_into::<false>(text, out);
}

/// Appends the Unicode 18.0 NFD form of `text` to `out`, reusing `out`'s allocation.
pub fn nfd_into(text: &str, out: &mut String) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfd_compat_into::<false>(text, out) },
        cpu::AVX2 => return unsafe { avx2::nfd_compat_into::<false>(text, out) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return neon::nfd_compat_into::<false>(text, out);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    portable::nfd_into::<false>(text, out);
}

/// Appends the Unicode 18.0 NFKC form of `text` to `out`, reusing `out`'s allocation.
pub fn nfkc_into(text: &str, out: &mut String) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfc_compat_into::<true>(text, out) },
        cpu::AVX2 => return unsafe { avx2::nfc_compat_into::<true>(text, out) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return neon::nfc_compat_into::<true>(text, out);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    portable::nfc_into::<true>(text, out);
}

/// Appends the Unicode 18.0 NFKD form of `text` to `out`, reusing `out`'s allocation.
pub fn nfkd_into(text: &str, out: &mut String) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfd_compat_into::<true>(text, out) },
        cpu::AVX2 => return unsafe { avx2::nfd_compat_into::<true>(text, out) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return neon::nfd_compat_into::<true>(text, out);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    portable::nfd_into::<true>(text, out);
}

/// Normalizes `text` to Unicode 18.0 NFC in a single pass: returns `text` directly (zero copy,
/// zero allocation) when already NFC, or writes the normalized form into `scratch` (reusing its
/// existing capacity) and returns `scratch.as_str()`.
pub fn nfc_or_borrow<'a>(text: &'a str, scratch: &'a mut String) -> &'a str {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfc_compat_or_borrow::<false>(text, scratch) },
        cpu::AVX2 => return unsafe { avx2::nfc_compat_or_borrow::<false>(text, scratch) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return neon::nfc_compat_or_borrow::<false>(text, scratch);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    portable::nfc_or_borrow::<false>(text, scratch)
}

/// Normalizes `text` to Unicode 18.0 NFKC in a single pass: returns `text` directly (zero copy,
/// zero allocation) when already NFKC, or writes the normalized form into `scratch` (reusing its
/// existing capacity) and returns `scratch.as_str()`.
pub fn nfkc_or_borrow<'a>(text: &'a str, scratch: &'a mut String) -> &'a str {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfc_compat_or_borrow::<true>(text, scratch) },
        cpu::AVX2 => return unsafe { avx2::nfc_compat_or_borrow::<true>(text, scratch) },
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    return neon::nfc_compat_or_borrow::<true>(text, scratch);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    portable::nfc_or_borrow::<true>(text, scratch)
}

// Hidden tier-pinned entry points for differential testing and benchmarking.
macro_rules! hidden_tier_fns {
    ($(
        ($avx2_fn:ident, $port_fn:ident, $into_avx2:ident, $into_port:ident, $is_avx2:ident, $is_port:ident)
        => ($compat_fn:ident, $avx2_into:ident, $port_into:ident, $avx2_is:ident, $port_is:ident, $compat:expr)
    ),* $(,)?) => {
        $(
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            #[doc(hidden)]
            pub fn $avx2_fn(text: &str) -> Cow<'_, str> {
                if cpu::level() >= cpu::AVX2 {
                    return unsafe { avx2::$compat_fn::<$compat>(text) };
                }
                portable::$compat_fn::<$compat>(text)
            }

            #[doc(hidden)]
            pub fn $port_fn(text: &str) -> Cow<'_, str> {
                portable::$compat_fn::<$compat>(text)
            }

            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            #[doc(hidden)]
            pub fn $into_avx2(text: &str, out: &mut String) {
                if cpu::level() >= cpu::AVX2 {
                    return unsafe { avx2::$avx2_into::<$compat>(text, out) };
                }
                portable::$port_into::<$compat>(text, out);
            }

            #[doc(hidden)]
            pub fn $into_port(text: &str, out: &mut String) {
                portable::$port_into::<$compat>(text, out);
            }

            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            #[doc(hidden)]
            pub fn $is_avx2(text: &str) -> bool {
                if cpu::level() >= cpu::AVX2 {
                    return unsafe { avx2::$avx2_is::<$compat>(text) };
                }
                portable::$port_is::<$compat>(text, 0)
            }

            #[doc(hidden)]
            pub fn $is_port(text: &str) -> bool {
                portable::$port_is::<$compat>(text, 0)
            }
        )*
    };
}

hidden_tier_fns! {
    (nfc_avx2, nfc_portable, nfc_into_avx2, nfc_into_portable, is_nfc_avx2, is_nfc_portable)
        => (nfc_compat, nfc_compat_into, nfc_into, is_nfc_compat, is_nfc_from, false),
    (nfd_avx2, nfd_portable, nfd_into_avx2, nfd_into_portable, is_nfd_avx2, is_nfd_portable)
        => (nfd_compat, nfd_compat_into, nfd_into, is_nfd_compat, is_nfd_from, false),
    (nfkc_avx2, nfkc_portable, nfkc_into_avx2, nfkc_into_portable, is_nfkc_avx2, is_nfkc_portable)
        => (nfc_compat, nfc_compat_into, nfc_into, is_nfc_compat, is_nfc_from, true),
    (nfkd_avx2, nfkd_portable, nfkd_into_avx2, nfkd_into_portable, is_nfkd_avx2, is_nfkd_portable)
        => (nfd_compat, nfd_compat_into, nfd_into, is_nfd_compat, is_nfd_from, true),
}
