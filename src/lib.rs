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
//! thrashing and returns to the SIMD scanner once 16 calm bytes are seen.

#![no_std]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

use alloc::borrow::Cow;
use alloc::string::String;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod avx2;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod cpu;
mod dirty;
mod portable;
mod tables;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod wide;

/// Normalizes `text` to Unicode 18.0 NFC.
///
/// Returns `Cow::Borrowed(text)` with zero allocation whenever `text` is already in NFC.
pub fn nfc(text: &str) -> Cow<'_, str> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        // SAFETY: `cpu::level()` verified AVX-512F/BW/VL/VBMI or AVX2 via CPUID + XGETBV.
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfc_compat::<false>(text) },
        cpu::AVX2 => return unsafe { avx2::nfc_compat::<false>(text) },
        _ => {}
    }
    portable::nfc(text)
}

/// Returns `true` iff `text` is already in Unicode 18.0 NFC.
pub fn is_nfc(text: &str) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::is_nfc_compat::<false>(text) },
        cpu::AVX2 => return unsafe { avx2::is_nfc_compat::<false>(text) },
        _ => {}
    }
    portable::is_nfc(text)
}

/// Normalizes `text` to Unicode 18.0 NFD.
///
/// Returns `Cow::Borrowed(text)` with zero allocation whenever `text` is already in NFD.
pub fn nfd(text: &str) -> Cow<'_, str> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfd_compat::<false>(text) },
        cpu::AVX2 => return unsafe { avx2::nfd_compat::<false>(text) },
        _ => {}
    }
    portable::nfd(text)
}

/// Returns `true` iff `text` is already in Unicode 18.0 NFD.
pub fn is_nfd(text: &str) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::is_nfd_compat::<false>(text) },
        cpu::AVX2 => return unsafe { avx2::is_nfd_compat::<false>(text) },
        _ => {}
    }
    portable::is_nfd(text)
}

/// Normalizes `text` to Unicode 18.0 NFKC.
///
/// Returns `Cow::Borrowed(text)` with zero allocation whenever `text` is already in NFKC.
pub fn nfkc(text: &str) -> Cow<'_, str> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfc_compat::<true>(text) },
        cpu::AVX2 => return unsafe { avx2::nfc_compat::<true>(text) },
        _ => {}
    }
    portable::nfkc(text)
}

/// Returns `true` iff `text` is already in Unicode 18.0 NFKC.
pub fn is_nfkc(text: &str) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::is_nfc_compat::<true>(text) },
        cpu::AVX2 => return unsafe { avx2::is_nfc_compat::<true>(text) },
        _ => {}
    }
    portable::is_nfkc(text)
}

/// Normalizes `text` to Unicode 18.0 NFKD.
///
/// Returns `Cow::Borrowed(text)` with zero allocation whenever `text` is already in NFKD.
pub fn nfkd(text: &str) -> Cow<'_, str> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfd_compat::<true>(text) },
        cpu::AVX2 => return unsafe { avx2::nfd_compat::<true>(text) },
        _ => {}
    }
    portable::nfkd(text)
}

/// Returns `true` iff `text` is already in Unicode 18.0 NFKD.
pub fn is_nfkd(text: &str) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::is_nfd_compat::<true>(text) },
        cpu::AVX2 => return unsafe { avx2::is_nfd_compat::<true>(text) },
        _ => {}
    }
    portable::is_nfkd(text)
}

/// Appends the Unicode 18.0 NFC form of `text` to `out`, reusing `out`'s allocation.
pub fn nfc_into(text: &str, out: &mut String) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    match cpu::level() {
        cpu::AVX512 | cpu::AVX512_VBMI2 => return unsafe { wide::nfc_compat_into::<false>(text, out) },
        cpu::AVX2 => return unsafe { avx2::nfc_compat_into::<false>(text, out) },
        _ => {}
    }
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
    portable::nfd_into::<true>(text, out);
}

/// AVX2 `nfc_into`, exposed for differential testing and benchmarking.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[doc(hidden)]
pub fn nfc_into_avx2(text: &str, out: &mut String) {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfc_compat_into::<false>(text, out) };
    }
    portable::nfc_into::<false>(text, out);
}

/// AVX2 `nfd_into`, exposed for differential testing and benchmarking.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[doc(hidden)]
pub fn nfd_into_avx2(text: &str, out: &mut String) {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfd_compat_into::<false>(text, out) };
    }
    portable::nfd_into::<false>(text, out);
}

/// AVX2 `nfkc_into`, exposed for differential testing and benchmarking.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[doc(hidden)]
pub fn nfkc_into_avx2(text: &str, out: &mut String) {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfc_compat_into::<true>(text, out) };
    }
    portable::nfc_into::<true>(text, out);
}

/// AVX2 `nfkd_into`, exposed for differential testing and benchmarking.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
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
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[doc(hidden)]
pub fn nfc_avx2(text: &str) -> Cow<'_, str> {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfc_compat::<false>(text) };
    }
    portable::nfc(text)
}

/// AVX2 `is_nfc`, exposed for differential testing and benchmarking.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[doc(hidden)]
pub fn is_nfc_avx2(text: &str) -> bool {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::is_nfc_compat::<false>(text) };
    }
    portable::is_nfc(text)
}

/// AVX2 NFD implementation, exposed for differential testing and benchmarking.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[doc(hidden)]
pub fn nfd_avx2(text: &str) -> Cow<'_, str> {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfd_compat::<false>(text) };
    }
    portable::nfd(text)
}

/// AVX2 `is_nfd`, exposed for differential testing and benchmarking.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[doc(hidden)]
pub fn is_nfd_avx2(text: &str) -> bool {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::is_nfd_compat::<false>(text) };
    }
    portable::is_nfd(text)
}

/// AVX2 NFKC implementation, exposed for differential testing and benchmarking.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[doc(hidden)]
pub fn nfkc_avx2(text: &str) -> Cow<'_, str> {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfc_compat::<true>(text) };
    }
    portable::nfkc(text)
}

/// AVX2 `is_nfkc`, exposed for differential testing and benchmarking.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[doc(hidden)]
pub fn is_nfkc_avx2(text: &str) -> bool {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::is_nfc_compat::<true>(text) };
    }
    portable::is_nfkc(text)
}

/// AVX2 NFKD implementation, exposed for differential testing and benchmarking.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[doc(hidden)]
pub fn nfkd_avx2(text: &str) -> Cow<'_, str> {
    if cpu::level() >= cpu::AVX2 {
        return unsafe { avx2::nfd_compat::<true>(text) };
    }
    portable::nfkd(text)
}

/// AVX2 `is_nfkd`, exposed for differential testing and benchmarking.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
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
