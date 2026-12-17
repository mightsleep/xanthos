//! Benches shaped like real use instead of 64 MiB slabs: short calls, sparse dirt, raw text,
//! and an anti-predictor suite that defeats TAGE/BTB history, alignment regularity, and OoO overlap.
//!
//! ```text
//! cargo run --release --example workload -- ~/.cache/tok-corpus [len|len-nfd|dirty|raw|mixed|all] [--mb N]
//! ```
//!
//! The corpus directory holds `<lang>/wiki.txt`. Build without `target-cpu=native` to see what a
//! crates.io user gets (runtime dispatch); build with it to compare.
//!
//! - `len`: cost of one `nfc()` call on words, lines, 1 KiB and 16 KiB pieces.
//! - `len-nfd`: the same for `nfd()`.
//! - `dirty`: 16 KiB documents with a fraction of decomposable chars decomposed.
//! - `raw`: all four forms over the text as found, with the share of borrowed results.
//! - `mixed`: anti-predictor suite — 16,384 Fisher–Yates shuffled slices across all 10 scripts,
//!   random lengths (4..=1024 B) and alignments (`ptr % 64`), `raw` / `50/50` / `spr5%` dirt
//!   profiles, both throughput and Lemire-style data-dependent index latency, plus adversarial
//!   `random-utf8` with zero script locality.
//!
//! Every number is the median sample of 9 runs (ordered by core cycles, or ns when perf_event is
//! unavailable). Hardware PMU counters report `c/B` (core cycles/B), `ins/B` (instructions/B),
//! `IPC`, `bm/KiB` (branch misses per KiB) and `bm%` (branch miss rate).
use std::borrow::Cow;
use std::fs::File;
use std::hint::black_box;
use std::io::Read;
use std::time::Instant;

use icu_normalizer::{ComposingNormalizer, DecomposingNormalizer, DecomposingNormalizerBorrowed};

// ---------------------------------------------------------------- PMU counters

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const HW_CPU_CYCLES: u64 = 0;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const HW_INSTRUCTIONS: u64 = 1;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const HW_BRANCH_INSTRUCTIONS: u64 = 4;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const HW_BRANCH_MISSES: u64 = 5;

fn open_hw_counter(config: u64) -> Option<File> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use std::os::fd::FromRawFd;
        // perf_event_attr, PERF_ATTR_SIZE_VER0 (64 bytes):
        // type = PERF_TYPE_HARDWARE (0), size = 64, config = `config`,
        // flags = exclude_kernel (bit 5) | exclude_hv (bit 6).
        let mut attr = [0u64; 8];
        attr[0] = 64u64 << 32;
        attr[1] = config;
        attr[5] = (1 << 5) | (1 << 6);
        let fd: i64;
        // SAFETY: perf_event_open(&attr, pid = 0, cpu = -1, group = -1, flags = 0) only reads `attr`.
        unsafe {
            core::arch::asm!(
                "syscall",
                inlateout("rax") 298i64 => fd,
                in("rdi") attr.as_ptr(),
                in("rsi") 0i64,
                in("rdx") -1i64,
                in("r10") -1i64,
                in("r8") 0i64,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack),
            );
        }
        if fd >= 0 {
            // SAFETY: `fd` is a fresh descriptor owned by nobody else.
            return Some(unsafe { File::from_raw_fd(fd as i32) });
        }
    }
    let _ = config;
    None
}

fn read_u64(slot: &mut Option<File>) -> u64 {
    let mut b = [0u8; 8];
    if let Some(f) = slot
        && f.read_exact(&mut b).is_ok()
    {
        return u64::from_le_bytes(b);
    }
    0
}

struct Pmu {
    cycles: Option<File>,
    insns: Option<File>,
    branches: Option<File>,
    br_misses: Option<File>,
}

#[derive(Clone, Copy, Default)]
struct Snap {
    cycles: u64,
    insns: u64,
    branches: u64,
    br_misses: u64,
}

impl Pmu {
    fn open() -> Self {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            Self {
                cycles: open_hw_counter(HW_CPU_CYCLES),
                insns: open_hw_counter(HW_INSTRUCTIONS),
                branches: open_hw_counter(HW_BRANCH_INSTRUCTIONS),
                br_misses: open_hw_counter(HW_BRANCH_MISSES),
            }
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            Self {
                cycles: open_hw_counter(0),
                insns: None,
                branches: None,
                br_misses: None,
            }
        }
    }

    fn snap(&mut self) -> Snap {
        Snap {
            cycles: read_u64(&mut self.cycles),
            insns: read_u64(&mut self.insns),
            branches: read_u64(&mut self.branches),
            br_misses: read_u64(&mut self.br_misses),
        }
    }
}

struct Bench {
    pmu: Pmu,
}

#[derive(Clone, Copy, Default)]
struct M {
    ns: f64,
    cycles: f64,
    insns: f64,
    branches: f64,
    br_misses: f64,
}

impl M {
    fn ipc(self) -> f64 {
        if self.cycles > 0.0 {
            self.insns / self.cycles
        } else {
            0.0
        }
    }

    fn bm_pct(self) -> f64 {
        if self.branches > 0.0 {
            100.0 * self.br_misses / self.branches
        } else {
            0.0
        }
    }

    fn bm_per_kib(self, bytes: f64) -> f64 {
        if bytes > 0.0 {
            self.br_misses / (bytes / 1024.0)
        } else {
            0.0
        }
    }
}

impl Bench {
    /// One sample is at least ~3 ms of `f`. Returns the median sample (ordered by primary cost)
    /// so all PMU metrics (`cycles`, `insns`, `branches`, `br_misses`, `ns`) come from the same run.
    fn run<F: FnMut() -> usize>(&mut self, mut f: F) -> M {
        let t = Instant::now();
        black_box(f());
        let once = t.elapsed().as_secs_f64().max(1e-9);
        let reps = ((3e-3 / once).ceil() as usize).clamp(1, 100_000);
        let mut samples = [M::default(); 9];
        for slot in &mut samples {
            let s0 = self.pmu.snap();
            let t = Instant::now();
            for _ in 0..reps {
                black_box(f());
            }
            let el = t.elapsed();
            let s1 = self.pmu.snap();
            let r = reps as f64;
            *slot = M {
                ns: el.as_secs_f64() * 1e9 / r,
                cycles: s1.cycles.saturating_sub(s0.cycles) as f64 / r,
                insns: s1.insns.saturating_sub(s0.insns) as f64 / r,
                branches: s1.branches.saturating_sub(s0.branches) as f64 / r,
                br_misses: s1.br_misses.saturating_sub(s0.br_misses) as f64 / r,
            };
        }
        let use_cycles = self.has_cycles();
        samples.sort_by(|a, b| {
            let ka = if use_cycles { a.cycles } else { a.ns };
            let kb = if use_cycles { b.cycles } else { b.ns };
            ka.total_cmp(&kb)
        });
        samples[4]
    }

    fn has_cycles(&self) -> bool {
        self.pmu.cycles.is_some()
    }

    fn has_full_pmu(&self) -> bool {
        self.pmu.cycles.is_some()
            && self.pmu.insns.is_some()
            && self.pmu.branches.is_some()
            && self.pmu.br_misses.is_some()
    }

    /// Cost per unit: cycles when available, else ns.
    fn cost(&self, m: M) -> f64 {
        if self.has_cycles() { m.cycles } else { m.ns }
    }
}

// ---------------------------------------------------------------- inputs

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
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.usize(i + 1);
            slice.swap(i, j);
        }
    }
}

const CS_WORDS: &str = "příliš žluťoučký kůň úpěl ďábelské ódy a v se na je že to s z do o k i ale jako \
však podle nebo který byla bylo může také jeho její město řeka území století během mezi několik \
přibližně obyvatel například společnost původně později následně především zároveň součástí \
východní západní severní jižní český česká české Praha Brno Ostrava Plzeň Olomouc Liberec \
železnice nádraží náměstí kostel svatého Václava Jiří Šárka Řehoř Žofie Čeněk Ůdolí měsíc \
červen červenec září říjen únor březen duben květen čtvrtek pátek neděle úterý středa \
vývoj výroba průmysl zemědělství hospodářství školství věda umění hudba divadlo knihovna \
dějiny válka mír král císař říše země svět člověk život práce čas rok den noc ráno večer \
1918 1945 1968 1989 2004 km m kg % ( ) , . ; : – „ “ č. s. r. o.";

fn synth_cs(bytes: usize) -> String {
    let words: Vec<&str> = CS_WORDS.split_whitespace().collect();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut out = String::with_capacity(bytes + 64);
    let mut col = 0;
    while out.len() < bytes {
        let w = words[rng.usize(words.len())];
        out.push_str(w);
        col += 1;
        if col >= 8 + rng.usize(40) {
            out.push('\n');
            col = 0;
        } else {
            out.push(' ');
        }
    }
    out
}

fn load(dir: &str, lang: &str, bytes: usize) -> String {
    if lang == "cs*" {
        return synth_cs(bytes);
    }
    let mut f = File::open(format!("{dir}/{lang}/wiki.txt")).unwrap();
    // Skip the dump header: start 8 MiB in, where articles are.
    let mut raw = Vec::new();
    f.read_to_end(&mut raw).unwrap();
    let start = (8 << 20).min(raw.len() / 2);
    let end = (start + bytes).min(raw.len());
    String::from_utf8_lossy(&raw[start..end]).into_owned()
}

fn floor_boundary(s: &str, mut i: usize) -> usize {
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn ceil_boundary(s: &str, mut i: usize) -> usize {
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn docs(s: &str, size: usize) -> Vec<&str> {
    let mut v = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let j = floor_boundary(s, (i + size).min(s.len()));
        v.push(&s[i..j]);
        i = j;
    }
    v
}

fn pieces<'a>(s: &'a str, unit: &str) -> Vec<&'a str> {
    match unit {
        "word" => s.split_whitespace().collect(),
        "line" => s.lines().filter(|l| !l.is_empty()).collect(),
        "1k" => docs(s, 1 << 10),
        "16k" => docs(s, 16 << 10),
        _ => vec![s],
    }
}

/// Decomposes each decomposable char of NFC `src` with probability `p`. Returns (text, sites).
fn sprinkle(src: &str, p: f64, nfd: &DecomposingNormalizerBorrowed<'static>, rng: &mut Rng) -> (String, usize) {
    let mut out = String::with_capacity(src.len() * 2);
    let mut sites = 0;
    let mut tmp = [0u8; 4];
    for c in src.chars() {
        if (c as u32) < 0xC0 {
            out.push(c);
            continue;
        }
        let cs: &str = c.encode_utf8(&mut tmp);
        let d = nfd.normalize(cs);
        if matches!(d, Cow::Owned(_)) && rng.unit() < p {
            out.push_str(&d);
            sites += 1;
        } else {
            out.push(c);
        }
    }
    (out, sites)
}

// ---------------------------------------------------------------- axes

const LANGS: [&str; 10] = ["en", "cs*", "ru", "ar", "hi", "ta", "th", "zh", "ja", "ko"];

fn axis_len(b: &mut Bench, dir: &str, bytes: usize, to_nfd: bool) {
    let nfc = ComposingNormalizer::new_nfc();
    let nfd = DecomposingNormalizer::new_nfd();
    type Norm<'a> = &'a dyn for<'s> Fn(&'s str) -> Cow<'s, str>;
    type Into<'a> = &'a dyn Fn(&str, &mut String);
    type Is<'a> = &'a dyn Fn(&str) -> bool;
    // (name, xan, xan_into, xan_is, icu, icu_to, tag of the fully converted input)
    let (name, f_xan, f_into, f_is, f_icu, f_icu_to, other): (&str, Norm, Into, Is, Norm, Into, &str) = if to_nfd {
        (
            "nfd",
            &|s| xanthos::nfd(s),
            &|s, o| xanthos::nfd_into(s, o),
            &|s| xanthos::is_nfd(s),
            &|s| nfd.normalize(s),
            &|s, o| nfd.normalize_to(s, o).unwrap(),
            "nfc",
        )
    } else {
        (
            "nfc",
            &|s| xanthos::nfc(s),
            &|s, o| xanthos::nfc_into(s, o),
            &|s| xanthos::is_nfc(s),
            &|s| nfc.normalize(s),
            &|s, o| nfc.normalize_to(s, o).unwrap(),
            "nfd",
        )
    };
    let u = if b.has_cycles() { "cycles" } else { "ns" };
    println!("\n=== Length axis: {u} per call of {name}(), raw text and text fully converted to {other} ===");
    println!(
        "{:<4} {:<5} {:<4} {:>7} {:>7} | {:>8} {:>8} {:>8} {:>8} {:>8} | {:>7}",
        "lang", "unit", "in", "calls", "avg B", "xan", "xan_into", "xan_is", "icu", "icu_to", "icu/xan"
    );
    for lang in LANGS {
        let raw = load(dir, lang, bytes);
        let conv = if to_nfd {
            nfc.normalize(&raw).into_owned()
        } else {
            nfd.normalize(&raw).into_owned()
        };
        for unit in ["word", "line", "1k", "16k"] {
            for (tag, src) in [("raw", &raw), (other, &conv)] {
                if tag != "raw" && *src == raw {
                    continue;
                }
                let ps = pieces(src, unit);
                let n = ps.len() as f64;
                let total: usize = ps.iter().map(|p| p.len()).sum();
                let mut buf = String::with_capacity(1 << 20);
                let m_xan = b.run(|| ps.iter().map(|p| f_xan(black_box(p)).len()).sum());
                let m_into = b.run(|| {
                    ps.iter()
                        .map(|p| {
                            buf.clear();
                            f_into(black_box(p), &mut buf);
                            buf.len()
                        })
                        .sum()
                });
                let m_is = b.run(|| ps.iter().map(|p| f_is(black_box(p)) as usize).sum());
                let m_icu = b.run(|| ps.iter().map(|p| f_icu(black_box(p)).len()).sum());
                let m_icu_to = b.run(|| {
                    ps.iter()
                        .map(|p| {
                            buf.clear();
                            f_icu_to(black_box(p), &mut buf);
                            buf.len()
                        })
                        .sum()
                });
                let c = |m: M| b.cost(m) / n;
                println!(
                    "{:<4} {:<5} {:<4} {:>7} {:>7.1} | {:>8.0} {:>8.0} {:>8.0} {:>8.0} {:>8.0} | {:>6.1}x",
                    lang,
                    unit,
                    tag,
                    ps.len(),
                    total as f64 / n,
                    c(m_xan),
                    c(m_into),
                    c(m_is),
                    c(m_icu),
                    c(m_icu_to),
                    b.cost(m_icu) / b.cost(m_xan)
                );
            }
        }
    }
}

fn axis_dirty(b: &mut Bench, dir: &str, bytes: usize) {
    let nfc = ComposingNormalizer::new_nfc();
    let nfd = DecomposingNormalizer::new_nfd();
    let u = if b.has_cycles() { "c/B" } else { "ns/B" };
    println!(
        "\n=== Dirtiness axis: nfc() over 16 KiB documents, a fraction p of decomposable chars decomposed ({u}) ==="
    );
    println!(
        "{:<4} {:>7} {:>9} {:>7} | {:>7} {:>8} {:>7} {:>7} | {:>7} {:>7}",
        "lang", "p", "sites/KiB", "borrow", "xan", "xan_into", "icu", "icu_to", "icu/xan", "GB/s"
    );
    for lang in LANGS {
        let raw = load(dir, lang, bytes);
        let clean = nfc.normalize(&raw).into_owned();
        let mut last_sites = usize::MAX;
        for p in [0.0, 0.0001, 0.001, 0.01, 0.1, 1.0] {
            let mut rng = Rng(0x2545_F491_4F6C_DD1D);
            let (text, sites) = sprinkle(&clean, p, &nfd, &mut rng);
            if sites == last_sites || (p > 0.0 && sites == 0) {
                continue;
            }
            last_sites = sites;
            assert_eq!(xanthos::nfc(&text), clean, "{lang} p={p}");
            let ps = pieces(&text, "16k");
            let total = text.len() as f64;
            let borrowed = ps
                .iter()
                .filter(|d| matches!(xanthos::nfc(d), Cow::Borrowed(_)))
                .count();
            let mut buf = String::with_capacity(1 << 20);
            let m_xan = b.run(|| ps.iter().map(|p| xanthos::nfc(black_box(p)).len()).sum());
            let m_into = b.run(|| {
                ps.iter()
                    .map(|p| {
                        buf.clear();
                        xanthos::nfc_into(black_box(p), &mut buf);
                        buf.len()
                    })
                    .sum()
            });
            let m_icu = b.run(|| ps.iter().map(|p| nfc.normalize(black_box(p)).len()).sum());
            let m_icu_to = b.run(|| {
                ps.iter()
                    .map(|p| {
                        buf.clear();
                        nfc.normalize_to(black_box(p), &mut buf).unwrap();
                        buf.len()
                    })
                    .sum()
            });
            let c = |m: M| b.cost(m) / total;
            println!(
                "{:<4} {:>7} {:>9.2} {:>6.0}% | {:>7.2} {:>8.2} {:>7.2} {:>7.2} | {:>6.1}x {:>7.2}",
                lang,
                format!("{}%", p * 100.0),
                sites as f64 / (total / 1024.0),
                100.0 * borrowed as f64 / ps.len() as f64,
                c(m_xan),
                c(m_into),
                c(m_icu),
                c(m_icu_to),
                b.cost(m_icu) / b.cost(m_xan),
                total / m_xan.ns
            );
        }
    }
}

fn axis_raw(b: &mut Bench, dir: &str, bytes: usize) {
    let i_nfc = ComposingNormalizer::new_nfc();
    let i_nfd = DecomposingNormalizer::new_nfd();
    let i_nfkc = ComposingNormalizer::new_nfkc();
    let i_nfkd = DecomposingNormalizer::new_nfkd();
    type F<'a> = &'a dyn for<'s> Fn(&'s str) -> Cow<'s, str>;
    let forms: [(&str, F, F); 4] = [
        ("nfc", &|s| xanthos::nfc(s), &|s| i_nfc.normalize(s)),
        ("nfkc", &|s| xanthos::nfkc(s), &|s| i_nfkc.normalize(s)),
        ("nfd", &|s| xanthos::nfd(s), &|s| i_nfd.normalize(s)),
        ("nfkd", &|s| xanthos::nfkd(s), &|s| i_nfkd.normalize(s)),
    ];
    let u = if b.has_cycles() { "c/B" } else { "ns/B" };
    println!(
        "\n=== Raw text as found (wiki dump with markup, nothing pre-normalized), per line and per 16 KiB ({u}) ==="
    );
    println!(
        "{:<4} {:<5} {:<5} {:>7} {:>9} | {:>7} {:>5} {:>6} {:>7} | {:>7} {:>7}",
        "lang", "form", "unit", "borrow", "grown B", "xan", "IPC", "bm%", "icu", "icu/xan", "GB/s"
    );
    for lang in LANGS {
        let raw = load(dir, lang, bytes);
        for (name, f_xan, f_icu) in &forms {
            for unit in ["line", "16k"] {
                let ps = pieces(&raw, unit);
                let in_bytes: usize = ps.iter().map(|p| p.len()).sum();
                let mut borrowed = 0usize;
                let mut out_bytes = 0usize;
                for p in &ps {
                    let r = f_xan(p);
                    assert_eq!(r, f_icu(p), "{lang} {name}");
                    borrowed += matches!(r, Cow::Borrowed(_)) as usize;
                    out_bytes += r.len();
                }
                let m_xan = b.run(|| ps.iter().map(|p| f_xan(black_box(p)).len()).sum());
                let m_icu = b.run(|| ps.iter().map(|p| f_icu(black_box(p)).len()).sum());
                println!(
                    "{:<4} {:<5} {:<5} {:>6.1}% {:>+8.2}% | {:>7.2} {:>5.2} {:>5.2}% {:>7.2} | {:>6.1}x {:>7.2}",
                    lang,
                    name,
                    unit,
                    100.0 * borrowed as f64 / ps.len() as f64,
                    100.0 * (out_bytes as f64 - in_bytes as f64) / in_bytes as f64,
                    b.cost(m_xan) / in_bytes as f64,
                    m_xan.ipc(),
                    m_xan.bm_pct(),
                    b.cost(m_icu) / in_bytes as f64,
                    b.cost(m_icu) / b.cost(m_xan),
                    in_bytes as f64 / m_xan.ns
                );
            }
        }
    }
}

// ---------------------------------------------------------------- anti-predictor suite

/// Power-of-two deck size exceeding TAGE/BTB history tables (16,384 distinct shuffled slices).
const DECK_N: usize = 16_384;
const DECK_MASK: usize = DECK_N - 1;

#[derive(Clone, Copy)]
enum LenBucket {
    Short,  // 4..=64 B
    Med,    // 65..=256 B
    Long,   // 257..=1024 B
    MixLen, // log-uniform octaves across 4..=1024 B
}

impl LenBucket {
    fn sample(self, rng: &mut Rng) -> usize {
        match self {
            Self::Short => rng.range(4, 64),
            Self::Med => rng.range(65, 256),
            Self::Long => rng.range(257, 1024),
            Self::MixLen => {
                // 8 octaves: [4..8), [8..16), ..., [512..1024]
                let oct = rng.usize(8);
                let lo = 4usize << oct;
                let hi = (lo << 1).min(1024);
                rng.range(lo, hi)
            }
        }
    }
}

/// Carve a non-empty valid UTF-8 slice of roughly `target_len` bytes at a random offset
/// (giving uniform `ptr % 64` misalignment across the multi-MiB backing buffer).
fn carve_slice<'a>(src: &'a str, target_len: usize, rng: &mut Rng) -> &'a str {
    let max_start = src.len().saturating_sub(target_len + 16);
    let raw_start = if max_start == 0 { 0 } else { rng.usize(max_start) };
    let start = ceil_boundary(src, raw_start);
    let mut end = floor_boundary(src, (start + target_len).min(src.len()));
    if end <= start {
        end = ceil_boundary(src, (start + 1).min(src.len()));
    }
    &src[start..end]
}

fn build_deck<'a>(sources: &[&'a str], bucket: LenBucket, rng: &mut Rng) -> Vec<&'a str> {
    let mut deck = Vec::with_capacity(DECK_N);
    for i in 0..DECK_N {
        let src = sources[i % sources.len()];
        let target = bucket.sample(rng);
        deck.push(carve_slice(src, target, rng));
    }
    rng.shuffle(&mut deck);
    deck
}

/// Full-period Lemire-style data-dependent index step: `step` advances monotonically `0..DECK_N`
/// (preventing birthday-paradox short cycles), while `dep` carries a rolling hash of every
/// previous call's `(output_len, first_byte)` so the CPU cannot compute the next slice address
/// until the previous normalization finishes — defeating TAGE, BTB, prefetcher, and OoO overlap.
#[inline(always)]
fn dep_next(step: usize, dep: &mut usize, len: usize, first_byte: u8) -> usize {
    *dep = dep
        .wrapping_mul(6_364_136_223_846_793_005usize)
        .wrapping_add(1_442_695_040_888_963_407usize)
        ^ (len << 8)
        ^ (first_byte as usize);
    ((step.wrapping_mul(0x9E37_79B9_7F4A_7C15usize) >> 16) ^ (*dep >> 16)) & DECK_MASK
}

const LAT_SEED_IDX: usize = 0x1337 & DECK_MASK;
const LAT_SEED_DEP: usize = 0x243F_6A88_85A3_08D3usize;

/// Compute exact bytes visited by a dependent-index walk, assert no short-cycle collapse,
/// and spot-verify `xanthos == icu`.
fn verify_and_count_lat<'a, Fx, Fi>(deck: &[&'a str], f_xan: Fx, f_icu: Fi) -> (usize, f64)
where
    Fx: Fn(&'a str) -> Cow<'a, str>,
    Fi: Fn(&'a str) -> Cow<'a, str>,
{
    let mut idx = LAT_SEED_IDX;
    let mut dep = LAT_SEED_DEP;
    let mut visited_bytes = 0usize;
    let mut borrowed = 0usize;
    let mut seen = vec![false; DECK_N];
    let mut uniq = 0usize;
    for step in 0..DECK_N {
        if !seen[idx] {
            seen[idx] = true;
            uniq += 1;
        }
        let s = deck[idx];
        let rx = f_xan(s);
        if step < 1024 {
            assert_eq!(rx.as_ref(), f_icu(s).as_ref(), "mismatch on deck step {step}");
        }
        visited_bytes += s.len();
        borrowed += matches!(rx, Cow::Borrowed(_)) as usize;
        let b0 = rx.as_bytes().first().copied().unwrap_or(0);
        idx = dep_next(step, &mut dep, rx.len(), b0);
    }
    assert!(
        uniq >= DECK_N / 2,
        "dependent walk collapsed into a short cycle: only {uniq}/{DECK_N} unique slices visited"
    );
    (visited_bytes, 100.0 * borrowed as f64 / DECK_N as f64)
}

fn bench_thru_cow<'a, F>(b: &mut Bench, deck: &[&'a str], f: F) -> M
where
    F: Fn(&'a str) -> Cow<'a, str>,
{
    b.run(|| {
        let mut acc = 0usize;
        for &s in deck {
            let r = f(black_box(s));
            acc = acc.wrapping_add(r.len());
        }
        acc
    })
}

fn bench_lat_cow<'a, F>(b: &mut Bench, deck: &[&'a str], f: F) -> M
where
    F: Fn(&'a str) -> Cow<'a, str>,
{
    b.run(|| {
        let mut idx = LAT_SEED_IDX;
        let mut dep = LAT_SEED_DEP;
        let mut acc = 0usize;
        for step in 0..DECK_N {
            let s = unsafe { *deck.get_unchecked(idx) };
            let r = f(black_box(s));
            let b0 = r.as_bytes().first().copied().unwrap_or(0);
            acc = acc.wrapping_add(r.len());
            idx = dep_next(step, &mut dep, r.len(), b0);
        }
        acc ^ idx
    })
}

fn bench_lat_into<F>(b: &mut Bench, deck: &[&str], buf: &mut String, mut f: F) -> M
where
    F: FnMut(&str, &mut String),
{
    b.run(|| {
        let mut idx = LAT_SEED_IDX;
        let mut dep = LAT_SEED_DEP;
        let mut acc = 0usize;
        for step in 0..DECK_N {
            let s = unsafe { *deck.get_unchecked(idx) };
            buf.clear();
            f(black_box(s), buf);
            let b0 = buf.as_bytes().first().copied().unwrap_or(0);
            acc = acc.wrapping_add(buf.len());
            idx = dep_next(step, &mut dep, buf.len(), b0);
        }
        acc ^ idx
    })
}

fn bench_lat_is<F>(b: &mut Bench, deck: &[&str], f: F) -> M
where
    F: Fn(&str) -> bool,
{
    b.run(|| {
        let mut idx = LAT_SEED_IDX;
        let mut dep = LAT_SEED_DEP;
        let mut acc = 0usize;
        for step in 0..DECK_N {
            let s = unsafe { *deck.get_unchecked(idx) };
            let ok = f(black_box(s)) as usize;
            acc += ok;
            idx = dep_next(step, &mut dep, ok, s.len() as u8);
        }
        acc ^ idx
    })
}

/// Build an adversarial UTF-8 buffer with zero script locality: every step draws from
/// 1B ASCII / 2B Latin+Cyrillic+Arabic+Greek / 3B CJK+Hangul+Kana+Indic+Thai / 4B Emoji+SMP,
/// injecting dirty sequences with exact probability `dirty_p`.
fn synth_random_utf8(bytes: usize, dirty_p: f64, compat: bool, rng: &mut Rng) -> String {
    const CLEAN_1B: &[&str] = &[
        "a", "e", "i", "o", "u", "n", "r", "s", "t", " ", "A", "Z", "0", "9", ".", ",", "-", "/",
    ];
    const CLEAN_2B: &[&str] = &[
        "é", "č", "ř", "š", "ž", "ů", "ü", "ß", "ñ", "ø", "ж", "д", "ш", "щ", "я", "Ω", "π", "λ", "ب", "ت", "م", "ن",
        "ع", "ش",
    ];
    const CLEAN_3B: &[&str] = &[
        "漢", "字", "中", "文", "한", "글", "가", "힣", "あ", "い", "か", "が", "ア", "カ", "ガ", "क", "म", "त", "க",
        "ம", "ก", "ข", "ง", "—", "€",
    ];
    const CLEAN_4B: &[&str] = &["😀", "🎉", "🚀", "🐎", "𐀀", "𝌆", "🔥", "🌊"];

    const DIRTY_NFC: &[&str] = &[
        "e\u{0301}",
        "c\u{030C}",
        "a\u{0323}\u{0301}",
        "o\u{0302}\u{0323}",
        "\u{0438}\u{0306}",
        "\u{0435}\u{0308}",
        "\u{304B}\u{3099}",
        "\u{30CF}\u{309A}",
        "\u{1100}\u{1161}\u{11A8}",
        "\u{1112}\u{1175}\u{11C2}",
        "\u{2126}",
    ];
    const DIRTY_NFKC: &[&str] = &[
        "e\u{0301}",
        "c\u{030C}",
        "\u{1100}\u{1161}\u{11A8}",
        "\u{FF21}",
        "\u{FF5A}",
        "\u{3000}",
        "\u{00A0}",
        "\u{FB01}",
        "\u{00B2}",
        "\u{2460}",
        "\u{FF76}\u{FF9E}",
        "\u{212B}",
    ];

    let dirty = if compat { DIRTY_NFKC } else { DIRTY_NFC };
    let mut out = String::with_capacity(bytes + 64);
    while out.len() < bytes {
        if dirty_p > 0.0 && rng.unit() < dirty_p {
            out.push_str(dirty[rng.usize(dirty.len())]);
            continue;
        }
        // Weighted mix of 1B (25%), 2B (25%), 3B (35%), 4B (15%): no long ASCII or single-script runs.
        let r = rng.usize(20);
        let tok = if r < 5 {
            CLEAN_1B[rng.usize(CLEAN_1B.len())]
        } else if r < 10 {
            CLEAN_2B[rng.usize(CLEAN_2B.len())]
        } else if r < 17 {
            CLEAN_3B[rng.usize(CLEAN_3B.len())]
        } else {
            CLEAN_4B[rng.usize(CLEAN_4B.len())]
        };
        out.push_str(tok);
    }
    out
}

fn print_mixed_row(b: &Bench, cols: (&str, &str, &str), borrow_pct: f64, bytes: f64, m_xan: M, m_icu: M) {
    let (col1, col2, col3) = cols;
    println!(
        "{:<7} {:<6} {:<4} {:>5.1}% | {:>6.2} {:>6.2} {:>4.2} {:>6.2} {:>5.2}% {:>6.2} | {:>6.2} {:>5.2}% {:>6.2}x",
        col1,
        col2,
        col3,
        borrow_pct,
        b.cost(m_xan) / bytes,
        m_xan.insns / bytes,
        m_xan.ipc(),
        m_xan.bm_per_kib(bytes),
        m_xan.bm_pct(),
        bytes / m_xan.ns,
        b.cost(m_icu) / bytes,
        m_icu.bm_pct(),
        b.cost(m_icu) / b.cost(m_xan),
    );
}

fn print_tier_row(b: &Bench, case: &str, tier: &str, bytes: f64, m: M, icu_cost: f64) {
    println!(
        "{:<19} {:<6} | {:>6.2} {:>6.2} {:>4.2} {:>6.2} {:>5.2}% {:>6.2} | {:>6.2}x",
        case,
        tier,
        b.cost(m) / bytes,
        m.insns / bytes,
        m.ipc(),
        m.bm_per_kib(bytes),
        m.bm_pct(),
        bytes / m.ns,
        icu_cost / b.cost(m),
    );
}

fn axis_mixed(b: &mut Bench, dir: &str, bytes: usize) {
    let i_nfc = ComposingNormalizer::new_nfc();
    let i_nfd = DecomposingNormalizer::new_nfd();
    let i_nfkc = ComposingNormalizer::new_nfkc();
    let i_nfkd = DecomposingNormalizer::new_nfkd();

    // Load all 10 scripts + precompute clean NFC/NFKC, NFD/NFKD, and 5% sprinkled buffers.
    let mut raws = Vec::with_capacity(LANGS.len());
    let mut nfcs = Vec::with_capacity(LANGS.len());
    let mut nfds = Vec::with_capacity(LANGS.len());
    let mut nfkcs = Vec::with_capacity(LANGS.len());
    let mut nfkds = Vec::with_capacity(LANGS.len());
    let mut spr5s = Vec::with_capacity(LANGS.len());
    let mut spr_rng = Rng(0x517C_C1B7_2722_0A95);

    for lang in LANGS {
        let raw = load(dir, lang, bytes);
        let c = i_nfc.normalize(&raw).into_owned();
        let d = i_nfd.normalize(&c).into_owned();
        let kc = i_nfkc.normalize(&raw).into_owned();
        let kd = i_nfkd.normalize(&kc).into_owned();
        let (sp, _) = sprinkle(&c, 0.05, &i_nfd, &mut spr_rng);
        raws.push(raw);
        nfcs.push(c);
        nfds.push(d);
        nfkcs.push(kc);
        nfkds.push(kd);
        spr5s.push(sp);
    }

    let raw_refs: Vec<&str> = raws.iter().map(String::as_str).collect();
    let spr_refs: Vec<&str> = spr5s.iter().map(String::as_str).collect();
    // 50/50 worst-case sources: half clean target form, half opposite form (every call is a 50% coin flip).
    let mut mix_canon_refs: Vec<&str> = Vec::with_capacity(LANGS.len() * 2);
    let mut mix_compat_refs: Vec<&str> = Vec::with_capacity(LANGS.len() * 2);
    for i in 0..LANGS.len() {
        mix_canon_refs.push(nfcs[i].as_str());
        mix_canon_refs.push(nfds[i].as_str());
        mix_compat_refs.push(nfkcs[i].as_str());
        mix_compat_refs.push(nfkds[i].as_str());
    }

    let mut deck_rng = Rng(0xD1B5_4A32_D192_ED03);
    let deck_raw_mix = build_deck(&raw_refs, LenBucket::MixLen, &mut deck_rng);
    let deck_5050_canon_mix = build_deck(&mix_canon_refs, LenBucket::MixLen, &mut deck_rng);
    let deck_5050_compat_mix = build_deck(&mix_compat_refs, LenBucket::MixLen, &mut deck_rng);
    let deck_spr5_mix = build_deck(&spr_refs, LenBucket::MixLen, &mut deck_rng);

    // Measure bare dependent-index harness overhead (cycles/call) for transparency.
    let m_nop = bench_lat_cow(b, &deck_raw_mix, Cow::Borrowed);
    let nop_per_call = b.cost(m_nop) / DECK_N as f64;

    let u = if b.has_cycles() { "c/B" } else { "ns/B" };
    println!(
        "\n=== Anti-predictor #1: Mixed 10-script, mixed-length (4..=1024 B), random alignment (N = {DECK_N}) ==="
    );
    println!(
        "  thru = independent shuffled walk | lat = Lemire data-dependent index walk (harness overhead: {nop_per_call:.1} cyc/call)"
    );
    println!(
        "  profiles: raw = corpus mix | 50/50 = half clean, half opposite form | spr5% = 5% sprinkled NFD inside every slice"
    );
    println!(
        "{:<7} {:<6} {:<4} {:>6} | {:>6} {:>6} {:>4} {:>6} {:>6} {:>6} | {:>6} {:>6} {:>7}",
        "form", "prof", "mode", "brw%", u, "ins/B", "IPC", "bm/KiB", "bm%", "GB/s", "icu", "icubm%", "icu/xan"
    );

    type NormFn<'a> = &'a dyn for<'s> Fn(&'s str) -> Cow<'s, str>;
    let specs: [(&str, &str, &[&str], NormFn, NormFn); 10] = [
        ("nfc", "raw", &deck_raw_mix, &xanthos::nfc, &|s| i_nfc.normalize(s)),
        ("nfc", "50/50", &deck_5050_canon_mix, &xanthos::nfc, &|s| {
            i_nfc.normalize(s)
        }),
        ("nfc", "spr5%", &deck_spr5_mix, &xanthos::nfc, &|s| i_nfc.normalize(s)),
        ("nfkc", "raw", &deck_raw_mix, &xanthos::nfkc, &|s| i_nfkc.normalize(s)),
        ("nfkc", "50/50", &deck_5050_compat_mix, &xanthos::nfkc, &|s| {
            i_nfkc.normalize(s)
        }),
        ("nfkc", "spr5%", &deck_spr5_mix, &xanthos::nfkc, &|s| {
            i_nfkc.normalize(s)
        }),
        ("nfd", "raw", &deck_raw_mix, &xanthos::nfd, &|s| i_nfd.normalize(s)),
        ("nfd", "50/50", &deck_5050_canon_mix, &xanthos::nfd, &|s| {
            i_nfd.normalize(s)
        }),
        ("nfkd", "raw", &deck_raw_mix, &xanthos::nfkd, &|s| i_nfkd.normalize(s)),
        ("nfkd", "50/50", &deck_5050_compat_mix, &xanthos::nfkd, &|s| {
            i_nfkd.normalize(s)
        }),
    ];

    for &(form, prof, deck, f_xan, f_icu) in &specs {
        let thru_bytes: usize = deck.iter().map(|s| s.len()).sum();
        let thru_brw =
            100.0 * deck.iter().filter(|&&s| matches!(f_xan(s), Cow::Borrowed(_))).count() as f64 / DECK_N as f64;
        let m_xan_t = bench_thru_cow(b, deck, f_xan);
        let m_icu_t = bench_thru_cow(b, deck, f_icu);
        print_mixed_row(b, (form, prof, "thru"), thru_brw, thru_bytes as f64, m_xan_t, m_icu_t);

        let (lat_bytes, lat_brw) = verify_and_count_lat(deck, f_xan, f_icu);
        let m_xan_l = bench_lat_cow(b, deck, f_xan);
        let m_icu_l = bench_lat_cow(b, deck, f_icu);
        print_mixed_row(b, (form, prof, "lat"), lat_brw, lat_bytes as f64, m_xan_l, m_icu_l);
    }

    // ---- Anti-predictor #2: Length & API breakdown on 50/50 worst-case ----
    println!("\n=== Anti-predictor #2: 50/50 worst-case length & API breakdown (10 scripts, N = {DECK_N}) ===");
    println!(
        "{:<7} {:<7} {:<4} {:>6} | {:>6} {:>7} {:>4} {:>7} {:>6} {:>6} | {:>6} {:>7}",
        "api", "bucket", "mode", "avg B", u, "c/call", "IPC", "bm/call", "bm%", "GB/s", "icu", "icu/xan"
    );
    let mut scratch = String::with_capacity(4096);
    for (bname, bucket) in [
        ("short", LenBucket::Short),
        ("med", LenBucket::Med),
        ("long", LenBucket::Long),
        ("mixlen", LenBucket::MixLen),
    ] {
        let deck = build_deck(&mix_canon_refs, bucket, &mut deck_rng);
        let thru_bytes: usize = deck.iter().map(|s| s.len()).sum();
        let (lat_bytes, _) = verify_and_count_lat(&deck, xanthos::nfc, |s| i_nfc.normalize(s));

        // nfc (Cow)
        for (mode, bytes_f, m_x, m_i) in [
            (
                "thru",
                thru_bytes as f64,
                bench_thru_cow(b, &deck, xanthos::nfc),
                bench_thru_cow(b, &deck, |s| i_nfc.normalize(s)),
            ),
            (
                "lat",
                lat_bytes as f64,
                bench_lat_cow(b, &deck, xanthos::nfc),
                bench_lat_cow(b, &deck, |s| i_nfc.normalize(s)),
            ),
        ] {
            println!(
                "{:<7} {:<7} {:<4} {:>6.1} | {:>6.2} {:>7.1} {:>4.2} {:>7.2} {:>5.2}% {:>6.2} | {:>6.2} {:>6.2}x",
                "nfc",
                bname,
                mode,
                bytes_f / DECK_N as f64,
                b.cost(m_x) / bytes_f,
                b.cost(m_x) / DECK_N as f64,
                m_x.ipc(),
                m_x.br_misses / DECK_N as f64,
                m_x.bm_pct(),
                bytes_f / m_x.ns,
                b.cost(m_i) / bytes_f,
                b.cost(m_i) / b.cost(m_x),
            );
        }

        // nfc_into (reused buffer) vs icu normalize_to
        let m_into_l = bench_lat_into(b, &deck, &mut scratch, xanthos::nfc_into);
        let m_icu_to_l = bench_lat_into(b, &deck, &mut scratch, |s, o| {
            i_nfc.normalize_to(s, o).unwrap();
        });
        println!(
            "{:<7} {:<7} {:<4} {:>6.1} | {:>6.2} {:>7.1} {:>4.2} {:>7.2} {:>5.2}% {:>6.2} | {:>6.2} {:>6.2}x",
            "nfc_to",
            bname,
            "lat",
            lat_bytes as f64 / DECK_N as f64,
            b.cost(m_into_l) / lat_bytes as f64,
            b.cost(m_into_l) / DECK_N as f64,
            m_into_l.ipc(),
            m_into_l.br_misses / DECK_N as f64,
            m_into_l.bm_pct(),
            lat_bytes as f64 / m_into_l.ns,
            b.cost(m_icu_to_l) / lat_bytes as f64,
            b.cost(m_icu_to_l) / b.cost(m_into_l),
        );

        // is_nfc vs icu is_normalized (on lat walk seeded by bool + s.len())
        let mut is_lat_bytes = 0usize;
        {
            let mut idx = LAT_SEED_IDX;
            let mut dep = LAT_SEED_DEP;
            for step in 0..DECK_N {
                let s = deck[idx];
                is_lat_bytes += s.len();
                let ok = xanthos::is_nfc(s) as usize;
                idx = dep_next(step, &mut dep, ok, s.len() as u8);
            }
        }
        let m_is_l = bench_lat_is(b, &deck, xanthos::is_nfc);
        let m_icu_is_l = bench_lat_is(b, &deck, |s| i_nfc.is_normalized(s));
        println!(
            "{:<7} {:<7} {:<4} {:>6.1} | {:>6.2} {:>7.1} {:>4.2} {:>7.2} {:>5.2}% {:>6.2} | {:>6.2} {:>6.2}x",
            "is_nfc",
            bname,
            "lat",
            is_lat_bytes as f64 / DECK_N as f64,
            b.cost(m_is_l) / is_lat_bytes as f64,
            b.cost(m_is_l) / DECK_N as f64,
            m_is_l.ipc(),
            m_is_l.br_misses / DECK_N as f64,
            m_is_l.bm_pct(),
            is_lat_bytes as f64 / m_is_l.ns,
            b.cost(m_icu_is_l) / is_lat_bytes as f64,
            b.cost(m_icu_is_l) / b.cost(m_is_l),
        );
    }

    // ---- Anti-predictor #3: Backend tier comparison under dependent-index latency ----
    println!("\n=== Anti-predictor #3: Backend tiers (auto/wide vs avx2 vs port vs icu) under lat mode ===");
    println!(
        "{:<19} {:<6} | {:>6} {:>6} {:>4} {:>6} {:>6} {:>6} | {:>7}",
        "case", "tier", u, "ins/B", "IPC", "bm/KiB", "bm%", "GB/s", "icu/tier"
    );
    let deck_short_5050 = build_deck(&mix_canon_refs, LenBucket::Short, &mut deck_rng);
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    type TierCase<'a> = (&'a str, &'a [&'a str], NormFn<'a>, NormFn<'a>, NormFn<'a>, NormFn<'a>);
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    let tier_cases: [TierCase; 5] = [
        (
            "nfc mix raw",
            &deck_raw_mix,
            &xanthos::nfc,
            &xanthos::nfc_avx2,
            &xanthos::nfc_portable,
            &|s| i_nfc.normalize(s),
        ),
        (
            "nfc mix 50/50",
            &deck_5050_canon_mix,
            &xanthos::nfc,
            &xanthos::nfc_avx2,
            &xanthos::nfc_portable,
            &|s| i_nfc.normalize(s),
        ),
        (
            "nfc short 50/50",
            &deck_short_5050,
            &xanthos::nfc,
            &xanthos::nfc_avx2,
            &xanthos::nfc_portable,
            &|s| i_nfc.normalize(s),
        ),
        (
            "nfkc mix 50/50",
            &deck_5050_compat_mix,
            &xanthos::nfkc,
            &xanthos::nfkc_avx2,
            &xanthos::nfkc_portable,
            &|s| i_nfkc.normalize(s),
        ),
        (
            "nfd mix 50/50",
            &deck_5050_canon_mix,
            &xanthos::nfd,
            &xanthos::nfd_avx2,
            &xanthos::nfd_portable,
            &|s| i_nfd.normalize(s),
        ),
    ];
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    for &(label, deck, f_auto, f_avx2, f_port, f_icu) in &tier_cases {
        let (lat_bytes, _) = verify_and_count_lat(deck, f_auto, f_icu);
        let bytes_f = lat_bytes as f64;
        let m_auto = bench_lat_cow(b, deck, f_auto);
        let m_avx2 = bench_lat_cow(b, deck, f_avx2);
        let m_port = bench_lat_cow(b, deck, f_port);
        let m_icu = bench_lat_cow(b, deck, f_icu);
        let icu_c = b.cost(m_icu);
        print_tier_row(b, label, "auto", bytes_f, m_auto, icu_c);
        print_tier_row(b, "", "avx2", bytes_f, m_avx2, icu_c);
        print_tier_row(b, "", "port", bytes_f, m_port, icu_c);
        print_tier_row(b, "", "icu", bytes_f, m_icu, icu_c);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        let _ = &deck_short_5050;
        let _ = print_tier_row;
    }

    // ---- Anti-predictor #4: Adversarial random-utf8 (zero script locality) ----
    println!(
        "\n=== Anti-predictor #4: Adversarial random-utf8 (1B/2B/3B/4B interleaved every char, zero script locality) ==="
    );
    println!(
        "{:<7} {:<6} {:<4} {:>6} | {:>6} {:>6} {:>4} {:>6} {:>6} {:>6} | {:>6} {:>6} {:>7}",
        "form", "dirty", "mode", "brw%", u, "ins/B", "IPC", "bm/KiB", "bm%", "GB/s", "icu", "icubm%", "icu/xan"
    );
    let mut rand_rng = Rng(0xA076_1D64_78BD_642F);
    let rand_bytes = bytes.min(1 << 20);
    let rand_forms: [(&str, bool, NormFn, NormFn); 2] = [
        ("nfc", false, &xanthos::nfc, &|s| i_nfc.normalize(s)),
        ("nfkc", true, &xanthos::nfkc, &|s| i_nfkc.normalize(s)),
    ];
    for &(form, compat, f_xan, f_icu) in &rand_forms {
        for &p in &[0.0, 0.01, 0.10, 0.50] {
            let buf = synth_random_utf8(rand_bytes, p, compat, &mut rand_rng);
            let p_label = format!("{:.0}%", p * 100.0);

            // 16 KiB chunks (tests scanner + dirty path with zero script locality)
            let chunks = docs(&buf, 16 << 10);
            let mut brw = 0usize;
            for &ch in &chunks {
                let r = f_xan(ch);
                assert_eq!(r.as_ref(), f_icu(ch).as_ref(), "random-utf8 {form} {p_label}");
                brw += matches!(r, Cow::Borrowed(_)) as usize;
            }
            let total_b = chunks.iter().map(|s| s.len()).sum::<usize>() as f64;
            let m_xan_16k = b.run(|| chunks.iter().map(|&c| f_xan(black_box(c)).len()).sum());
            let m_icu_16k = b.run(|| chunks.iter().map(|&c| f_icu(black_box(c)).len()).sum());
            print_mixed_row(
                b,
                (form, &p_label, "16k"),
                100.0 * brw as f64 / chunks.len() as f64,
                total_b,
                m_xan_16k,
                m_icu_16k,
            );

            // Mixed-length shuffled dependent-index walk (4..=1024 B)
            let src_slice = [buf.as_str()];
            let rdeck = build_deck(&src_slice, LenBucket::MixLen, &mut rand_rng);
            let (lat_b, lat_brw) = verify_and_count_lat(&rdeck, f_xan, f_icu);
            let m_xan_l = bench_lat_cow(b, &rdeck, f_xan);
            let m_icu_l = bench_lat_cow(b, &rdeck, f_icu);
            print_mixed_row(b, (form, &p_label, "lat"), lat_brw, lat_b as f64, m_xan_l, m_icu_l);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args
        .get(1)
        .expect("usage: workload <corpus-dir> [len|len-nfd|dirty|raw|mixed|all] [--mb N]");
    let which = args.get(2).map(String::as_str).unwrap_or("all");
    let mb: usize = args
        .windows(2)
        .find(|w| w[0] == "--mb")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(2);
    let mut b = Bench { pmu: Pmu::open() };
    println!(
        "build: {} | pmu: {} | {} MiB per language | cs* is synthetic",
        if cfg!(target_feature = "avx2") {
            "target-cpu with AVX2+ baked in"
        } else {
            "baseline x86-64, runtime dispatch"
        },
        if b.has_full_pmu() {
            "perf_event (cycles + insns + branches + br_misses)"
        } else if b.has_cycles() {
            "perf_event (cycles only)"
        } else {
            "unavailable, reporting ns"
        },
        mb
    );
    let bytes = mb << 20;
    if which == "len" || which == "all" {
        axis_len(&mut b, dir, bytes, false);
    }
    if which == "len-nfd" || which == "all" {
        axis_len(&mut b, dir, bytes, true);
    }
    if which == "dirty" || which == "all" {
        axis_dirty(&mut b, dir, bytes);
    }
    if which == "raw" || which == "all" {
        axis_raw(&mut b, dir, bytes);
    }
    if which == "mixed" || which == "all" {
        axis_mixed(&mut b, dir, bytes);
    }
}
