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
3. **Stage-2 128-slot perfect hash interval filter** (448 B) + sticky script fast paths: clears emoji (`F0 9F`), Arabic/Persian/Urdu (`D8..DB`), Hebrew (`D7`), Greek (`CE/CF`), Japanese kana, Hangul `EA B0..BF` / Jamo `E1 84..87`, Vietnamese (`E1 B8..BB`), Georgian (`E1 82..83`), Ethiopic (`E1 88..8D`), and already-ordered Indic (all 9 scripts `E0 A4..B5`), Sinhala (`E0 B6..B7`), Thai/Lao (`E0 B8..BB`), Myanmar (`E1 80..81`), and Khmer (`E1 9E..9F`) clusters in SIMD.
4. **Algebraic dirty-path kernels**:
   - **Fixed-stride AVX-512 VBMI2 + GFNI Hangul `NFC -> NFD/NFKD`**: 60 B blocks with no carried state but the output pointer, 3 output slots per input byte, `h = gf2p8affine(b0) ^ b1`, `vpunpcklbw` straight into `4s + 0x3000`, exact `vpmulhuw` division, `T` bytes by `gf2p8affineqb`, 3 `vpcompressb` stores.
   - **Fixed-stride AVX-512 VBMI2 + GFNI Hangul `NFD -> NFC/NFKC`**: 48 B blocks (`i - 8..i + 56` window), 1 output slot per input byte (`valid_l * 7`), unified `low` byte via GFNI, branchless GFNI `t_idx`, zero-shift `vpmulhuw` UTF-8 encoding, single `vpcompressb` store.
   - **Compress-free AVX2 Hangul `NFC <-> NFD/NFKC`**: 16 B `NFC -> NFD` blocks with flat parallel division and 256-row `pshufb` packing; 56 B `NFD -> NFC` blocks using `e1`/`e2` high bits as their own `vpblendvb` masks and 8-byte `pshufb` packing.
   - **Zero-table algebraic paths** for Japanese Kana `±1`/`±2` (64-bit bitmasks), case-symmetric Latin-1 (`C3 80..BF`, 32-entry LUT), and Cyrillic `й/ё`.
   - Zero-copy inline verifier for already-normalized spans (`Cow::Borrowed`) and out-of-line streaming emitter (`DstBuf`) returning to the SIMD scanner once 16 calm bytes are seen.

## Benchmarks

Measured on **AMD Ryzen AI 5 340** (Zen 5 P-core pinned via `taskset -c 0`, Linux x86-64,
default `cargo build --release` **without** `-C target-cpu=native` — exact crates.io runtime
CPUID/XGETBV dispatch) against `icu_normalizer 2.4` (ICU4X). Datasets are real Wikipedia dumps
tiled to ≥ 64 MiB (4× L3 cache, DRAM-resident). Single-core DRAM ceilings: **52.4 GB/s** raw
read, **22.2 GB/s** reused-buffer `memcpy`.

### Already-NFC zero-copy throughput (64 MiB DRAM, GB/s)

Every row returns `Cow::Borrowed` with zero allocation.

| Script | Language | AVX-512 | % RAM | AVX2 | SWAR | `icu_normalizer` | AVX-512 / ICU |
|---|---|---:|---:|---:|---:|---:|---:|
| ASCII | `ascii` | **53.07** | 100% | 54.93 | 53.06 | 4.47 | **11.9×** |
| Latin Ext | Czech (`cs`) | **43.05** | 90% | 29.09 | 4.00 | 4.08 | **10.6×** |
| Ethiopic | Amharic (`am`) | **37.39** | 79% | 10.37 | 3.67 | 1.21 | **30.8×** |
| Georgian | Georgian (`ka`) | **35.27** | 74% | 8.06 | 10.31 | 1.18 | **29.8×** |
| Latin Ext Add | Vietnamese (`vi`) | **34.37** | 72% | 6.76 | 6.55 | 1.71 | **20.1×** |
| Greek | Greek (`el`) | **33.40** | 70% | 10.94 | 9.16 | 0.84 | **40.0×** |
| Latin | English (`en`) | **32.76** | 69% | 24.93 | 23.09 | 4.13 | **7.9×** |
| Kana + Kanji | Japanese (`ja`) | **31.86** | 67% | 14.39 | 5.07 | 1.19 | **26.9×** |
| Cyrillic | Russian (`ru`) | **30.87** | 65% | 16.88 | 5.95 | 0.78 | **39.5×** |
| Hangul | Korean (`ko`) | **27.07** | 57% | 13.04 | 5.36 | 0.94 | **28.6×** |
| Hebrew | Hebrew (`he`) | **26.23** | 55% | 11.60 | 8.17 | 0.69 | **38.2×** |
| Han | Chinese (`zh`) | **23.24** | 49% | 7.63 | 4.63 | 1.37 | **16.9×** |
| Perso-Arabic | Persian (`fa`) | **16.51** | 35% | 4.10 | 2.88 | 0.71 | **23.1×** |
| Arabic | Arabic (`ar`) | **12.68** | 27% | 5.94 | 3.36 | 0.74 | **17.2×** |
| Lao | Lao (`lo`) | **7.46** | 16% | 4.14 | 2.44 | 0.98 | **7.6×** |
| Khmer | Khmer (`km`) | **7.25** | 15% | 4.06 | 2.06 | 0.80 | **9.1×** |
| Telugu | Telugu (`te`) | **7.04** | 15% | 1.84 | 1.12 | 0.67 | **10.6×** |
| Devanagari | Hindi (`hi`) | **5.00** | 11% | 1.58 | 1.86 | 0.63 | **7.9×** |
| Thai | Thai (`th`) | **4.79** | 10% | 2.97 | 1.83 | 0.74 | **6.5×** |
| Sinhala | Sinhala (`si`) | **3.99** | 8% | 2.66 | 1.22 | 0.59 | **6.7×** |
| Myanmar | Burmese (`my`) | **3.66** | 8% | 2.71 | 1.20 | 0.44 | **8.3×** |
| Malayalam | Malayalam (`ml`) | **3.60** | 8% | 2.11 | 0.97 | 0.40 | **9.1×** |
| Tamil | Tamil (`ta`) | **3.21** | 7% | 2.37 | 1.28 | 0.42 | **7.7×** |
| Bengali | Bengali (`bn`) | **2.76** | 6% | 1.81 | 0.96 | 0.45 | **6.2×** |

### Dirty-text normalization with reused buffer (`*_into` vs `icu::normalize_to`, 64 MiB DRAM, GB/s)

Reused-buffer `memcpy` ceiling: **22.21 GB/s**.

| Language | `NFD→NFC` AVX-512 | % copy | `NFD→NFC` AVX2 | `NFD→NFC` ICU | Speedup | `NFC→NFD` AVX-512 | `NFC→NFD` ICU | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Georgian (`ka`) | **14.67** | 66% | 6.74 | 1.04 | **14.2×** | **11.13** | 1.16 | **9.6×** |
| Hebrew (`he`) | **13.68** | 62% | 8.56 | 0.63 | **21.9×** | **12.52** | 0.71 | **17.6×** |
| Amharic (`am`) | **13.29** | 60% | 7.20 | 1.04 | **12.8×** | **11.24** | 1.20 | **9.3×** |
| English (`en`) | **11.89** | 54% | 9.57 | 3.05 | **3.9×** | **11.76** | 3.57 | **3.3×** |
| Persian (`fa`) | **6.08** | 27% | 2.69 | 0.62 | **9.8×** | **3.62** | 0.72 | **5.0×** |
| Lao (`lo`) | **5.80** | 26% | 3.64 | 0.86 | **6.7×** | **5.34** | 1.18 | **4.5×** |
| Czech (`cs`) | **5.68** | 26% | 1.95 | 0.34 | **16.8×** | **5.81** | 0.78 | **7.5×** |
| Khmer (`km`) | **5.68** | 26% | 3.62 | 0.74 | **7.7×** | **6.22** | 0.99 | **6.3×** |
| Korean (`ko`) | **5.14** | 23% | 3.73 | 0.37 | **13.8×** | **4.67** | 0.30 | **15.6×** |
| Telugu (`te`) | **4.93** | 22% | 1.68 | 0.62 | **8.0×** | **5.10** | 0.80 | **6.3×** |
| Russian (`ru`) | **4.66** | 21% | 2.92 | 0.61 | **7.7×** | **2.99** | 0.73 | **4.1×** |
| Hindi (`hi`) | **4.28** | 19% | 1.53 | 0.60 | **7.1×** | **3.28** | 0.76 | **4.3×** |
| Japanese (`ja`) | **4.13** | 19% | 2.49 | 0.57 | **7.3×** | **2.34** | 0.82 | **2.8×** |
| Burmese (`my`) | **3.17** | 14% | 2.46 | 0.43 | **7.4×** | **3.64** | 0.65 | **5.6×** |
| Arabic (`ar`) | **2.51** | 11% | 1.66 | 0.52 | **4.8×** | **2.52** | 0.65 | **3.9×** |
| Tamil (`ta`) | **2.15** | 10% | 1.68 | 0.38 | **5.7×** | **3.51** | 0.64 | **5.5×** |
| Bengali (`bn`) | **1.97** | 9% | 1.48 | 0.41 | **4.8×** | **3.32** | 0.77 | **4.3×** |
| Greek (`el`) | **1.11** | 5% | 0.60 | 0.33 | **3.4×** | **1.26** | 0.52 | **2.4×** |
| Vietnamese (`vi`) | **0.60** | 3% | 0.59 | 0.22 | **2.7×** | **0.73** | 0.44 | **1.7×** |

### Anti-predictor & hardware PMU suite (`workload mixed`)

16,384 Fisher–Yates shuffled slices across 10 scripts (`en, cs*, ru, ar, hi, ta, th, zh, ja, ko`),
log-uniform lengths `4..=1024 B`, random `ptr % 64` alignments, and Lemire-style data-dependent
index walks (`lat`) that defeat TAGE/BTB branch history, script locality, and OoO overlap.
Hardware `perf_event_open` counters report core cycles/byte (`c/B`), instructions/byte (`ins/B`),
and branch miss rate (`bm%`).

| Workload (Lemire `lat` mode) | `xanthos` c/B | `ins/B` | `bm%` | `xanthos` GB/s | `icu` c/B | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `nfc` mixed 10-script `raw` | **1.68** | 2.48 | 5.77% | 2.81 | 6.86 | **4.07×** |
| `nfc` mixed 10-script `50/50` clean/NFD | **2.56** | 4.05 | 5.09% | 1.85 | 9.32 | **3.64×** |
| `nfc` mixed 10-script `spr5%` sparse dirt | **2.30** | 3.56 | 5.45% | 2.06 | 7.55 | **3.29×** |
| `nfkc` mixed 10-script `50/50` | **3.02** | 4.56 | 4.93% | 1.57 | 9.81 | **3.25×** |
| `nfd` mixed 10-script `50/50` | **2.99** | 4.33 | 5.60% | 1.59 | 8.75 | **2.93×** |
| `nfkd` mixed 10-script `50/50` | **3.11** | 4.50 | 5.30% | 1.52 | 8.76 | **2.81×** |
| `nfc` adversarial `random-utf8` (0% dirty, 16 KiB) | **0.40** | 1.24 | 0.94% | 11.74 | 12.34 | **30.65×** |
| `nfc` adversarial `random-utf8` (0% dirty, `lat`) | **3.04** | 4.29 | 7.65% | 1.55 | 13.32 | **4.38×** |

Even under worst-case `nfc` mixed `50/50` in `lat` mode, every backend tier outperforms ICU:
**AVX-512 3.65×** (`2.57 c/B`), **AVX2 2.79×** (`3.36 c/B`), **portable SWAR 2.47×** (`3.80 c/B`)
vs ICU (`9.39 c/B`).

### Short-string latency (`workload len`, core cycles per `nfc()` call on raw text)

| Language | Word (~6–44 B) `xan` / `icu` | Line (~95–313 B) `xan` / `icu` | 1 KiB `xan` / `icu` | 16 KiB `xan` / `icu` |
|---|---|---|---|---|
| English (`en`) | **14** / 198 (**13.7×**) | **51** / 463 (**9.1×**) | **106** / 1,415 (**13.4×**) | **756** / 18,962 (**25.1×**) |
| Russian (`ru`) | **23** / 256 (**11.1×**) | **100** / 1,910 (**19.2×**) | **144** / 6,326 (**43.9×**) | **1,524** / 96,285 (**63.2×**) |
| Korean (`ko`) | **35** / 227 (**6.5×**) | **96** / 835 (**8.7×**) | **196** / 5,134 (**26.2×**) | **2,105** / 77,250 (**36.7×**) |
| Japanese (`ja`) | **59** / 317 (**5.4×**) | **102** / 546 (**5.4×**) | **241** / 4,441 (**18.4×**) | **2,245** / 67,679 (**30.1×**) |
| Chinese (`zh`) | **52** / 333 (**6.4×**) | **96** / 856 (**8.9×**) | **195** / 3,729 (**19.1×**) | **2,104** / 56,268 (**26.7×**) |
| Arabic (`ar`) | **36** / 241 (**6.6×**) | **165** / 1,438 (**8.7×**) | **483** / 6,556 (**13.6×**) | **3,474** / 102,746 (**29.6×**) |
| Hindi (`hi`) | **49** / 281 (**5.8×**) | **262** / 1,451 (**5.5×**) | **1,204** / 7,720 (**6.4×**) | **13,042** / 119,661 (**9.2×**) |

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
