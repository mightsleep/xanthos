# xanthos

Unicode 18.0 normalization (UAX #15) at the speed of memory in every script,
not only in ASCII. Named after *Ξάνθος* — Achilles' swift, speaking horse in
the *Iliad*, and the ancient Lycian city of the multi-script Xanthos Obelisk.

```rust
use std::borrow::Cow;

assert!(matches!(xanthos::nfc("Příliš žluťoučký kůň"), Cow::Borrowed(_)));
assert_eq!(xanthos::nfc("e\u{0301}"), "é");
assert_eq!(xanthos::nfd("é"), "e\u{0301}");
assert_eq!(xanthos::nfc("\u{2126}"), "\u{03A9}");
assert_eq!(xanthos::nfkc("\u{FB01}x\u{00B2}"), "fix2");
assert_eq!(xanthos::nfkd("\u{00C9}\u{00B2}"), "E\u{0301}2");
assert!(!xanthos::is_nfc("\u{2126}"));
assert!(xanthos::is_nfd("e\u{0301}"));
assert!(xanthos::is_nfkc("fix2"));
assert!(xanthos::is_nfkd("E\u{0301}2"));

// Reuse an existing allocation with zero page-fault overhead:
let mut buf = String::new();
xanthos::Form::Nfc.normalize_into("cafe\u{0301}", &mut buf);
assert_eq!(buf, "café");
```

## Design

Pure `#![no_std]` (`alloc`) with zero runtime dependencies and zero feature flags:
automatic SIMD acceleration on **x86-64** (runtime CPUID + XGETBV dispatch:
**AVX-512 / VBMI2 + GFNI → AVX2 → 64-bit SWAR**, even in `#![no_std]`) and
**AArch64** (**NEON** `vqtbl4q_u8` + Hangul kernels), backed by a single
130.6 KiB aligned table (`src/tables.bin`) generated from Unicode 18.0 UCD
covering all four UAX #15 normalization forms (**NFC**, **NFD**, **NFKC**,
**NFKD**), `Form`, `is_*` predicates, and buffer-reusing `*_into` variants:

1. **Pure ASCII** (128 B/iter AVX-512, 64 B/iter AVX2, 32 B/iter SWAR): `v0 | v1` MSB test with instant emoji/punctuation bridge skip.
2. **Stage-1 lead-byte calm filter** (`hot_lead`, 64 B): clears calm UTF-8 leads (`C2..CB` Latin, `D0/D1` Cyrillic, `E4..E9` CJK, `EB..ED` Hangul, …) without loading `v1` or `v2`.
3. **Stage-2 128-slot perfect hash interval filter** (448 B) + sticky script fast paths: clears emoji (`F0 9F`), Arabic letters, Japanese kana, Hangul `EA B0..BF` / Jamo `E1 84..87`, Thai calm vowels, and already-ordered Indic virama/nukta/tone clusters in SIMD.
4. **Algebraic dirty-path kernels**:
   - **Fixed-stride AVX-512 VBMI2 + GFNI Hangul `NFC -> NFD/NFKD`**: 60 B blocks with no carried state but the output pointer, 3 output slots per input byte, `h = gf2p8affine(b0) ^ b1`, `vpunpcklbw` straight into `4s + 0x3000`, exact `vpmulhuw` division, `T` bytes by `gf2p8affineqb`, 3 `vpcompressb` stores.
   - **Fixed-stride AVX-512 VBMI2 + GFNI Hangul `NFD -> NFC/NFKC`**: 48 B blocks (`i - 8..i + 56` window), 1 output slot per input byte (`valid_l * 7`), unified `low` byte via GFNI, branchless GFNI `t_idx`, zero-shift `vpmulhuw` UTF-8 encoding, single `vpcompressb` store.
   - **Compress-free AVX2 Hangul `NFC <-> NFD/NFKC`**: 16 B `NFC -> NFD` blocks with flat parallel division and 256-row `pshufb` packing; 56 B `NFD -> NFC` blocks using `e1`/`e2` high bits as their own `vpblendvb` masks and 8-byte `pshufb` packing.
   - **Zero-table algebraic paths** for Japanese Kana `±1`/`±2` (64-bit bitmasks), case-symmetric Latin-1 (`C3 80..BF`, 32-entry LUT), and Cyrillic `й/ё`.
   - Zero-copy inline verifier for already-normalized spans (`Cow::Borrowed`) and out-of-line streaming emitter (`DstBuf`) returning to the SIMD scanner once 16 calm bytes are seen.

## Layout

- `src/lib.rs` — public API (`nfc*`, `nfd*`, `nfkc*`, `nfkd*`, `is_*`, `*_into`) and dispatch
- `src/tables/` — packed `tables.bin` lookups (`mod.rs`), algebraic LUTs & compile-time proofs (`algebra.rs`)
- `src/cpu.rs` — x86_64 CPUID + XGETBV feature detection
- `src/dirty/` — `SpanBuf`/`DstBuf` (`mod.rs`), zero-copy verifiers (`verify.rs`), dirty-run normalizers (`nfc.rs`, `nfd.rs`), exit retracts (`retract.rs`)
- `src/portable.rs` — portable 64-bit SWAR backend
- `src/avx2/` — AVX2 scanner (`mod.rs`, `scan.rs`), Hangul (`hangul.rs`), Kana & Latin (`stream.rs`)
- `src/wide/` — AVX-512 / VBMI2 + GFNI scanner (`mod.rs`, `scan.rs`), Hangul (`hangul.rs`), Kana/Fullwidth/Latin (`stream.rs`)
- `src/neon/` — AArch64 NEON scanner (`mod.rs`, `scan.rs`) and Hangul `NFC <-> NFD` kernels (`hangul.rs`)

## Usage

```sh
# Enter Nix dev shell (or use direnv via .envrc):
nix develop

# Run full offline Nix verification matrix (portable/avx2/avx512 x default/no_std,
# bare-metal none targets, rustdoc, cargo-deny, cargo-audit, treefmt):
nix flake check

# Run Miri (-Zmiri-strict-provenance) across portable and AVX2 tiers:
nix run .#miri

# Format Rust and Nix files:
nix fmt

# Regenerate src/tables.bin from Unicode 18.0 UCD files in ucd/:
cargo run --release --example tables

# Run conformance, kernel, and structured differential fuzz tests locally via nextest:
cargo nextest run --release

# Run coverage-guided libFuzzer + ASan against icu_normalizer (all forms and SIMD tiers):
cargo fuzz run normalize -- -dict=fuzz/xanthos.dict

# Benchmark 64 MiB DRAM corpus with reused buffers (`*_into` vs `icu::normalize_to`):
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench -- --dir ~/.cache/tok-corpus --into --no-unorm

# Benchmark real-shaped workloads (words/lines/documents, sparse dirt, raw text, anti-predictor mixed)
# in hardware PMU cycles; no target-cpu=native, so this is what a crates.io user gets:
cargo run --release --example workload -- ~/.cache/tok-corpus mixed
```
