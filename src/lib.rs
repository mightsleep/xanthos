//! Unicode 18.0 normalization (UAX #15) with a multi-stage SIMD calm filter and zero-copy fast path.
//!
//! Named after *Ξάνθος* — Achilles' swift, speaking horse in the *Iliad*, and the ancient
//! Lycian city of the multi-script Xanthos Obelisk.
//!
//! ```
//! use std::borrow::Cow;
//!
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
#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
mod neon;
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
