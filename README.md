# xanthos

> **Status: unreleased & experimental.**
> `xanthos` is an aggressively optimized Unicode 18.0 normalization engine ([UAX #15](https://unicode.org/reports/tr15/): NFC, NFD, NFKC, NFKD) in pure `#![no_std]` (`alloc`) Rust with zero runtime dependencies. The code, internal kernels, and API are actively evolving and will keep changing as better ideas surface.
>
> Correctness is taken seriously despite the experimental nature: every SIMD filter rule is statically proven against the packed Unicode 18.0 tables at compile time (`const _: ()`), all backends (AVX-512, AVX2, AArch64 NEON, and portable SWAR) are checked against the full Unicode 18.0 `NormalizationTest.txt`, hammered by both structured differential tests and coverage-guided `cargo-fuzz` + ASan against [ICU4X (`icu_normalizer`)](https://github.com/unicode-org/icu4x), and checked under Miri (`-Zmiri-strict-provenance`) on the portable and AVX2 tiers. Even so, this is still a moving research-grade codebase full of `unsafe` SIMD and bit-level tricks, so treat it accordingly.

---

## The story

Most Unicode normalizers start from a sensible premise: decode UTF-8 into scalar code points, look each one up in a trie, reorder combining marks, compose or decompose, and re-encode. To keep English fast, they add an ASCII fast path. Everything else (Czech, Russian, Greek, Hebrew, Arabic, Japanese, Korean, Vietnamese, Indic scripts) falls straight into the scalar loop.

`xanthos` started from a stubborn question: **what if non-ASCII scripts ran at memory speed too?**

### 1. Proving text calm instead of decoding it

Almost all UTF-8 text on the wire is already in NFC. That flips the problem on its head: the common case is not rewriting text, it is *proving* that a 64-byte slice contains nothing that could possibly decompose, reorder, or compose, and returning `Cow::Borrowed` without allocating a byte.

Instead of decoding code points, `xanthos` climbs a ladder of progressively sharper vector filters directly over raw UTF-8 bytes, dispatched at runtime via CPUID + XGETBV on x86-64 (**AVX-512 VBMI2 + GFNI → AVX2 → 64-bit SWAR**) and natively on **AArch64 NEON**:

- **Pure ASCII** clears 128 B/iter on AVX-512 (64 B on AVX2/NEON, 32 B on SWAR), with a tiny bridge that hops over isolated curly quotes, dashes, and emoji without leaving the loop.
- **Stage 1** checks only UTF-8 lead bytes against a 64-byte bitmask. That alone clears Latin, Cyrillic, CJK Unified Ideographs, and most Hangul syllables without ever loading continuation bytes.
- **Stage 2** runs a 448-byte, 128-slot perfect-hash interval table (`vpermt2b` on AVX-512) and tight script masks on AVX2/NEON, clearing emoji, Arabic/Persian/Urdu, Hebrew, Greek, Japanese kana, Vietnamese, Georgian, and Ethiopic in SIMD.
- **Safe-mark refiners** inspect combining-mark neighborhoods directly in vector registers so already-ordered virama, nukta, vowel-sign, and tone clusters across all 9 Indic scripts, Sinhala, Thai, Lao, Myanmar, and Khmer never need to drop into the scalar verifier.

Every one of those filter shortcuts is backed by an exhaustive `const` proof in `src/tables/` evaluated by `rustc` against the 130.6 KiB packed Unicode 18.0 table (`src/tables.bin`). If a future Unicode version ever invalidates an assumption, the crate refuses to compile.

### 2. When text actually *is* dirty: algebra over tables

Fast zero-copy scanning is only half the story. When text genuinely needs rewriting (`NFD → NFC`, `NFC → NFD`, compatibility folding), table lookups quickly become the bottleneck unless the script itself is algebraic.

- **Hangul as fixed-stride arithmetic.** Korean syllables are a linear bijection (`S = 0xAC00 + (L·21 + V)·28 + T`). On AVX-512 with VBMI2 + GFNI, `xanthos` turns `NFC → NFD` into 60-byte fixed-stride blocks and `NFD → NFC` into 48-byte blocks with no carried state other than the output pointer: `gf2p8affineqb` maps UTF-8 bit layouts without shifts, exact `vpmulhuw` reciprocals divide by 28 and 588 without hardware division, and `vpcompressb` packs variable-length output in a single instruction. On AVX2 and AArch64 NEON, compress-free `pshufb`/`vqtbl1q_u8` packing, `vqdmulhq_s16`, and FMA achieve the same idea without VBMI2.
- **Kana, Latin-1, and the monoid between forms.** Japanese dakuten/handakuten voicing (`±1`/`±2`) reduces to 64-bit bitmasks; Latin-1 (`C3 80..BF`) folds into a case-symmetric 32-entry table; Cyrillic `й`/`ё` is purely arithmetic. Compatibility decompositions carry precomputed monoid flags (`COMPAT_LEFT_RESET`, `COMPAT_ALREADY_NFC`) so NFKC knows immediately when an expansion is a hard left boundary that cannot compose with its neighbors.

### 3. Squeezing a plain 64-bit register

Even with zero SIMD instructions (on WASM, RISC-V, or short string tails), a 64-bit integer register is still an 8-lane vector unit. The portable SWAR backend leans on broadword identities from Donald E. Knuth's *TAOCP* Vol. 4A §7.1.3 (Exercise 99's heterogeneous multi-byte matching and 2-op aligned interval tests) alongside a 3/4-op maskless `zero_lane` (`((H | (x >> 1)) - x) & H`) that packs entire 2- and 3-byte UTF-8 comparisons into one register without masking down to 6-bit lanes. The result is pure portable Rust that outperforms `icu_normalizer` across 23 of the 24 benchmarked scripts (matching it on Czech), and on Georgian even outruns the AVX2 path.

### 4. Trying not to fool ourselves

64 MiB single-script slabs measure peak streaming ceilings, but branch predictors adore uniform loops. Borrowing from Daniel Lemire's benchmarking methodology in `simdutf`, `xanthos` includes an anti-predictor suite (`examples/workload.rs`) that carves 16,384 slices across 10 scripts with log-uniform lengths (`4..=1024 B`) and random alignments, shuffles them past TAGE/BTB history limits, chains calls through a data-dependent index walk to kill out-of-order overlap, and reads Linux `perf_event_open` hardware counters directly (`cycles`, `instructions`, `branches`, `branch_misses`).

---

## Benchmarks

Measured on **AMD Ryzen AI 5 340** (Zen 5 P-core pinned via `taskset -c 0`, Linux x86-64,
default `cargo build --release` **without** `-C target-cpu=native`, using exact runtime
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

Even under worst-case `nfc` mixed `50/50` in `lat` mode, every tier beats ICU (**AVX-512 3.65×**, **AVX2 2.79×**, **portable SWAR 2.47×**). The one adversarial corner where ICU edges ahead (`0.95×`) is `nfkc` with 50% dirty characters interleaved across random 1-4 B code points in `lat` mode, where calm runs never exist to amortize the SIMD scanner.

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

---

## Influences & interesting techniques

- **[Unicode UAX #15](https://unicode.org/reports/tr15/)**: the specification behind canonical ordering, Quick_Check, and Hangul algorithmic composition/decomposition.
- **[ICU4X (`icu_normalizer`)](https://github.com/unicode-org/icu4x)**: the reference implementation used as our differential oracle and benchmark baseline.
- **[simdutf](https://github.com/simdutf/simdutf)** & **[Daniel Lemire's blog](https://lemire.me/blog/)**: vectorized UTF-8 classification, `vpshufb`/`vpermt2b` lookup design, and branch-predictor-defeating benchmarks.
- **Donald E. Knuth, *The Art of Computer Programming*, Vol. 4A, §7.1.3** (*Bitwise Tricks & Techniques*): broadword SWAR methods and Exercise 99's heterogeneous multi-byte word matching.
- **[GFNI bit-matrix tricks (`gf2p8affineqb`)](https://wunkolo.github.io/post/2020/11/gf2p8affineqb-bit-reversal/)** & **[Wojciech Muła's SIMD UTF-8 notes](https://github.com/WojciechMula/simd-utf8)**: linear bit transforms in GF(2) and register-width UTF-8 transcoding.
- **[Granlund & Montgomery, *Division by Invariant Integers using Multiplication*](https://gmplib.org/~tege/divcnst-pldi94.pdf)** & **[zmij](https://github.com/vitaut/zmij)**: exact reciprocal multiplication and branchless fixed-width algebraic kernels.

---

## Why *xanthos*?

In Book 19 of Homer's *Iliad*, **Xanthos** (*Ξάνθος*) is Achilles' immortal, swift-footed horse, briefly granted human speech by Hera to warn his master before battle. It is also the name of the ancient Lycian city home to the multi-script Xanthos Obelisk. For a fast engine that moves across human scripts without stumbling over them, the name felt right.
