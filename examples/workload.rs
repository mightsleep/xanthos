//! Benches shaped like real use instead of 64 MiB slabs: short calls, sparse dirt, raw text.
//!
//! ```text
//! cargo run --release --example workload -- ~/.cache/tok-corpus [len|len-nfd|dirty|raw|all] [--mb N]
//! ```
//!
//! The corpus directory holds `<lang>/wiki.txt`. Build without `target-cpu=native` to see what a
//! crates.io user gets (runtime dispatch); build with it to compare.
//!
//! - `len`: cost of one `nfc()` call on words, lines, 1 KiB and 16 KiB pieces.
//! - `len-nfd`: the same for `nfd()`.
//! - `dirty`: 16 KiB documents with a fraction of decomposable chars decomposed.
//! - `raw`: all four forms over the text as found, with the share of borrowed results.
//!
//! Every number is the median of 9 samples. `c/B` is user-space core cycles per input byte
//! (perf_event, immune to frequency scaling); when the counter is unavailable it is ns/B.
use std::borrow::Cow;
use std::fs::File;
use std::hint::black_box;
use std::io::Read;
use std::time::Instant;

use icu_normalizer::{ComposingNormalizer, DecomposingNormalizer, DecomposingNormalizerBorrowed};

// ---------------------------------------------------------------- cycle counter

struct Cycles(Option<File>);

impl Cycles {
    fn open() -> Self {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            use std::os::fd::FromRawFd;
            // perf_event_attr, PERF_ATTR_SIZE_VER0: type = HARDWARE, config = CPU_CYCLES,
            // flags = exclude_kernel | exclude_hv.
            let mut attr = [0u64; 8];
            attr[0] = 64u64 << 32;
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
                return Cycles(Some(unsafe { File::from_raw_fd(fd as i32) }));
            }
        }
        Cycles(None)
    }

    fn now(&mut self) -> u64 {
        let mut b = [0u8; 8];
        if let Some(f) = &mut self.0
            && f.read_exact(&mut b).is_ok()
        {
            return u64::from_le_bytes(b);
        }
        0
    }
}

struct Bench {
    cyc: Cycles,
}

#[derive(Clone, Copy)]
struct M {
    ns: f64,
    cycles: f64,
}

impl Bench {
    /// One sample is at least ~3 ms of `f`. Returns medians per single run of `f`.
    fn run<F: FnMut() -> usize>(&mut self, mut f: F) -> M {
        let t = Instant::now();
        black_box(f());
        let once = t.elapsed().as_secs_f64().max(1e-9);
        let reps = ((3e-3 / once).ceil() as usize).clamp(1, 100_000);
        let mut ns = [0f64; 9];
        let mut cy = [0f64; 9];
        for s in 0..9 {
            let c0 = self.cyc.now();
            let t = Instant::now();
            for _ in 0..reps {
                black_box(f());
            }
            let el = t.elapsed();
            let c1 = self.cyc.now();
            ns[s] = el.as_secs_f64() * 1e9 / reps as f64;
            cy[s] = (c1 - c0) as f64 / reps as f64;
        }
        ns.sort_by(f64::total_cmp);
        cy.sort_by(f64::total_cmp);
        M {
            ns: ns[4],
            cycles: cy[4],
        }
    }

    fn has_cycles(&self) -> bool {
        self.cyc.0.is_some()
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
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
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
        let w = words[(rng.next() % words.len() as u64) as usize];
        out.push_str(w);
        col += 1;
        if col >= 8 + (rng.next() % 40) as usize {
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
    // (name, ohm, ohm_into, ohm_is, icu, icu_to, tag of the fully converted input)
    let (name, f_ohm, f_into, f_is, f_icu, f_icu_to, other): (&str, Norm, Into, Is, Norm, Into, &str) = if to_nfd {
        (
            "nfd",
            &|s| ohm::nfd(s),
            &|s, o| ohm::nfd_into(s, o),
            &|s| ohm::is_nfd(s),
            &|s| nfd.normalize(s),
            &|s, o| nfd.normalize_to(s, o).unwrap(),
            "nfc",
        )
    } else {
        (
            "nfc",
            &|s| ohm::nfc(s),
            &|s, o| ohm::nfc_into(s, o),
            &|s| ohm::is_nfc(s),
            &|s| nfc.normalize(s),
            &|s, o| nfc.normalize_to(s, o).unwrap(),
            "nfd",
        )
    };
    let u = if b.has_cycles() { "cycles" } else { "ns" };
    println!("\n=== Length axis: {u} per call of {name}(), raw text and text fully converted to {other} ===");
    println!(
        "{:<4} {:<5} {:<4} {:>7} {:>7} | {:>8} {:>8} {:>8} {:>8} {:>8} | {:>7}",
        "lang", "unit", "in", "calls", "avg B", "ohm", "ohm_into", "ohm_is", "icu", "icu_to", "icu/ohm"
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
                let m_ohm = b.run(|| ps.iter().map(|p| f_ohm(black_box(p)).len()).sum());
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
                    c(m_ohm),
                    c(m_into),
                    c(m_is),
                    c(m_icu),
                    c(m_icu_to),
                    b.cost(m_icu) / b.cost(m_ohm)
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
        "lang", "p", "sites/KiB", "borrow", "ohm", "ohm_into", "icu", "icu_to", "icu/ohm", "GB/s"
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
            assert_eq!(ohm::nfc(&text), clean, "{lang} p={p}");
            let ps = pieces(&text, "16k");
            let total = text.len() as f64;
            let borrowed = ps.iter().filter(|d| matches!(ohm::nfc(d), Cow::Borrowed(_))).count();
            let mut buf = String::with_capacity(1 << 20);
            let m_ohm = b.run(|| ps.iter().map(|p| ohm::nfc(black_box(p)).len()).sum());
            let m_into = b.run(|| {
                ps.iter()
                    .map(|p| {
                        buf.clear();
                        ohm::nfc_into(black_box(p), &mut buf);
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
                c(m_ohm),
                c(m_into),
                c(m_icu),
                c(m_icu_to),
                b.cost(m_icu) / b.cost(m_ohm),
                total / m_ohm.ns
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
        ("nfc", &|s| ohm::nfc(s), &|s| i_nfc.normalize(s)),
        ("nfkc", &|s| ohm::nfkc(s), &|s| i_nfkc.normalize(s)),
        ("nfd", &|s| ohm::nfd(s), &|s| i_nfd.normalize(s)),
        ("nfkd", &|s| ohm::nfkd(s), &|s| i_nfkd.normalize(s)),
    ];
    let u = if b.has_cycles() { "c/B" } else { "ns/B" };
    println!(
        "\n=== Raw text as found (wiki dump with markup, nothing pre-normalized), per line and per 16 KiB ({u}) ==="
    );
    println!(
        "{:<4} {:<5} {:<5} {:>7} {:>9} | {:>7} {:>7} | {:>7} {:>7}",
        "lang", "form", "unit", "borrow", "grown B", "ohm", "icu", "icu/ohm", "GB/s"
    );
    for lang in LANGS {
        let raw = load(dir, lang, bytes);
        for (name, f_ohm, f_icu) in &forms {
            for unit in ["line", "16k"] {
                let ps = pieces(&raw, unit);
                let in_bytes: usize = ps.iter().map(|p| p.len()).sum();
                let mut borrowed = 0usize;
                let mut out_bytes = 0usize;
                for p in &ps {
                    let r = f_ohm(p);
                    assert_eq!(r, f_icu(p), "{lang} {name}");
                    borrowed += matches!(r, Cow::Borrowed(_)) as usize;
                    out_bytes += r.len();
                }
                let m_ohm = b.run(|| ps.iter().map(|p| f_ohm(black_box(p)).len()).sum());
                let m_icu = b.run(|| ps.iter().map(|p| f_icu(black_box(p)).len()).sum());
                println!(
                    "{:<4} {:<5} {:<5} {:>6.1}% {:>+8.2}% | {:>7.2} {:>7.2} | {:>6.1}x {:>7.2}",
                    lang,
                    name,
                    unit,
                    100.0 * borrowed as f64 / ps.len() as f64,
                    100.0 * (out_bytes as f64 - in_bytes as f64) / in_bytes as f64,
                    b.cost(m_ohm) / in_bytes as f64,
                    b.cost(m_icu) / in_bytes as f64,
                    b.cost(m_icu) / b.cost(m_ohm),
                    in_bytes as f64 / m_ohm.ns
                );
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args
        .get(1)
        .expect("usage: workload <corpus-dir> [len|len-nfd|dirty|raw|all] [--mb N]");
    let which = args.get(2).map(String::as_str).unwrap_or("all");
    let mb: usize = args
        .windows(2)
        .find(|w| w[0] == "--mb")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(2);
    let mut b = Bench { cyc: Cycles::open() };
    println!(
        "build: {} | cycles: {} | {} MiB per language | cs* is synthetic",
        if cfg!(target_feature = "avx2") {
            "target-cpu with AVX2+ baked in"
        } else {
            "baseline x86-64, runtime dispatch"
        },
        if b.has_cycles() {
            "perf_event"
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
}
