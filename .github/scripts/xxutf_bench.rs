use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

use icu_normalizer::{ComposingNormalizer, DecomposingNormalizer};

unsafe extern "C" {
    fn xxutf_normalize_utf8_nfc(input: *const u8, length: usize, out: *mut u8) -> usize;
    fn xxutf_normalize_utf8_nfd(input: *const u8, length: usize, out: *mut u8) -> usize;
    fn xxutf_normalize_utf8_nfkc(input: *const u8, length: usize, out: *mut u8) -> usize;
    fn xxutf_normalize_utf8_nfkd(input: *const u8, length: usize, out: *mut u8) -> usize;
}

fn bench_gbps<F: FnMut() -> usize>(bytes: usize, mut f: F) -> f64 {
    let t0 = Instant::now();
    black_box(f());
    let first = t0.elapsed();
    let samples = if first > Duration::from_millis(180) { 2 } else { 3 };
    let min_time = Duration::from_millis(120);
    let mut best = f64::INFINITY;
    for _ in 0..samples {
        let mut iters = 0usize;
        let start = Instant::now();
        while start.elapsed() < min_time || iters < 1 {
            black_box(f());
            iters += 1;
        }
        let secs = start.elapsed().as_secs_f64() / iters as f64;
        if secs < best {
            best = secs;
        }
    }
    (bytes as f64) / best / 1e9
}

fn tile_to_bytes(s: &str, target: usize) -> String {
    if s.len() >= target {
        let mut end = target;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        return s[..end].to_string();
    }
    let reps = (target + s.len() - 1) / s.len();
    let mut out = String::with_capacity(reps * s.len());
    for _ in 0..reps {
        out.push_str(s);
    }
    out
}

fn read_utf8(p: &Path) -> String {
    let raw = fs::read(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    match String::from_utf8(raw) {
        Ok(s) => s,
        Err(e) => {
            let n = e.utf8_error().valid_up_to();
            let mut b = e.into_bytes();
            b.truncate(n);
            String::from_utf8(b).unwrap()
        }
    }
}

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let corpus_dir = Path::new(args.get(1).map(String::as_str).unwrap_or("/tmp/xanthos-corpus"));
    let mb: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);
    let target_bytes = mb * 1024 * 1024;

    let icu_nfc = ComposingNormalizer::new_nfc();
    let icu_nfd = DecomposingNormalizer::new_nfd();
    let icu_nfkc = ComposingNormalizer::new_nfkc();
    let icu_nfkd = DecomposingNormalizer::new_nfkd();

    let mut xx_buf = vec![0u8; target_bytes * 4];
    let mut xan_buf = String::with_capacity(target_bytes * 4);
    let mut icu_buf = String::with_capacity(target_bytes * 4);

    let langs = ["en", "cs", "ru", "el", "vi", "ja", "ko", "zh", "ar", "he", "hi", "ta", "th", "ka", "fa"];

    println!("=== Already-NFC zero-copy ({mb} MiB, GB/s) ===");
    println!(
        "{:<5} | {:>8} {:>8} {:>8} {:>8} | {:>7} {:>7}",
        "lang", "xan", "swar", "xxutf", "icu", "xan/xx", "xan/icu"
    );
    for lang in langs {
        let path = corpus_dir.join(lang).join("wiki.txt");
        if !path.is_file() {
            continue;
        }
        let raw = tile_to_bytes(&read_utf8(&path), target_bytes);
        let nfc_s: String = icu_nfc.normalize(&raw).into_owned();
        let len = nfc_s.len();
        let b = nfc_s.as_bytes();
        let gx = bench_gbps(len, || xanthos::nfc(black_box(&nfc_s)).len());
        let gp = bench_gbps(len, || xanthos::nfc_portable(black_box(&nfc_s)).len());
        let gxx = bench_gbps(len, || unsafe {
            xxutf_normalize_utf8_nfc(black_box(b.as_ptr()), len, xx_buf.as_mut_ptr())
        });
        let gicu = bench_gbps(len, || icu_nfc.normalize(black_box(&nfc_s)).len());
        println!(
            "{:<5} | {:>8.2} {:>8.2} {:>8.2} {:>8.2} | {:>6.2}x {:>6.2}x",
            lang,
            gx,
            gp,
            gxx,
            gicu,
            gx / gxx,
            gx / gicu
        );
    }

    println!("\n=== Dirty NFD -> NFC & NFC -> NFD reused buffer ({mb} MiB, GB/s) ===");
    println!(
        "{:<5} | {:>7} {:>7} {:>7} {:>7} {:>6} | {:>7} {:>7} {:>7} {:>7} {:>6}",
        "lang", "c_xan", "c_swar", "c_xx", "c_icu", "c/xx", "d_xan", "d_swar", "d_xx", "d_icu", "d/xx"
    );
    for lang in langs {
        let path = corpus_dir.join(lang).join("wiki.txt");
        if !path.is_file() {
            continue;
        }
        let raw = tile_to_bytes(&read_utf8(&path), target_bytes);
        let nfc_s: String = icu_nfc.normalize(&raw).into_owned();
        let nfd_s: String = icu_nfd.normalize(&nfc_s).into_owned();
        if nfc_s == nfd_s {
            continue;
        }

        // Exact byte-for-byte verification vs ICU4X across all 4 forms.
        xan_buf.clear();
        xanthos::nfc_into(&nfd_s, &mut xan_buf);
        assert_eq!(xan_buf, nfc_s, "{lang} NFD->NFC mismatch");
        xan_buf.clear();
        xanthos::nfd_into(&nfc_s, &mut xan_buf);
        assert_eq!(xan_buf, nfd_s, "{lang} NFC->NFD mismatch");
        let nfkc_s: String = icu_nfkc.normalize(&raw).into_owned();
        let nfkd_s: String = icu_nfkd.normalize(&raw).into_owned();
        xan_buf.clear();
        xanthos::nfkc_into(&raw, &mut xan_buf);
        assert_eq!(xan_buf, nfkc_s, "{lang} raw->NFKC mismatch");
        xan_buf.clear();
        xanthos::nfkd_into(&raw, &mut xan_buf);
        assert_eq!(xan_buf, nfkd_s, "{lang} raw->NFKD mismatch");

        let c_len = nfd_s.len();
        let c_b = nfd_s.as_bytes();
        let cx = bench_gbps(c_len, || {
            xan_buf.clear();
            xanthos::nfc_into(black_box(&nfd_s), &mut xan_buf);
            xan_buf.len()
        });
        let cp = bench_gbps(c_len, || {
            xan_buf.clear();
            xanthos::nfc_into_portable(black_box(&nfd_s), &mut xan_buf);
            xan_buf.len()
        });
        let cxx = bench_gbps(c_len, || unsafe {
            xxutf_normalize_utf8_nfc(black_box(c_b.as_ptr()), c_len, xx_buf.as_mut_ptr())
        });
        let cicu = bench_gbps(c_len, || {
            icu_buf.clear();
            let _ = icu_nfc.normalize_to(black_box(&nfd_s), &mut icu_buf);
            icu_buf.len()
        });

        let d_len = nfc_s.len();
        let d_b = nfc_s.as_bytes();
        let dx = bench_gbps(d_len, || {
            xan_buf.clear();
            xanthos::nfd_into(black_box(&nfc_s), &mut xan_buf);
            xan_buf.len()
        });
        let dp = bench_gbps(d_len, || {
            xan_buf.clear();
            xanthos::nfd_into_portable(black_box(&nfc_s), &mut xan_buf);
            xan_buf.len()
        });
        let dxx = bench_gbps(d_len, || unsafe {
            xxutf_normalize_utf8_nfd(black_box(d_b.as_ptr()), d_len, xx_buf.as_mut_ptr())
        });
        let dicu = bench_gbps(d_len, || {
            icu_buf.clear();
            let _ = icu_nfd.normalize_to(black_box(&nfc_s), &mut icu_buf);
            icu_buf.len()
        });

        println!(
            "{:<5} | {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>5.1}x | {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>5.1}x",
            lang,
            cx,
            cp,
            cxx,
            cicu,
            cx / cxx,
            dx,
            dp,
            dxx,
            dicu,
            dx / dxx
        );
    }

    // Anti-predictor mixed 10-script (Lemire data-dependent index latency mode).
    let mix_langs = ["en", "cs", "ru", "ar", "hi", "ta", "th", "zh", "ja", "ko"];
    let mut raws = Vec::new();
    let mut nfcs = Vec::new();
    let mut nfds = Vec::new();
    let mut nfkcs = Vec::new();
    let mut nfkds = Vec::new();
    for lang in mix_langs {
        let raw = tile_to_bytes(&read_utf8(&corpus_dir.join(lang).join("wiki.txt")), 512 * 1024);
        nfcs.push(icu_nfc.normalize(&raw).into_owned());
        nfds.push(icu_nfd.normalize(&raw).into_owned());
        nfkcs.push(icu_nfkc.normalize(&raw).into_owned());
        nfkds.push(icu_nfkd.normalize(&raw).into_owned());
        raws.push(raw);
    }

    let make_deck = |srcs: &[&str], seed: u64| -> (Vec<String>, usize) {
        let mut rng = XorShift64(seed);
        let mut deck = Vec::with_capacity(8192);
        let mut total = 0usize;
        for _ in 0..8192 {
            let s = srcs[rng.range(srcs.len())];
            let target_len = 4 + rng.range(1020);
            let mut st = rng.range(s.len().saturating_sub(target_len + 8).max(1));
            while !s.is_char_boundary(st) {
                st += 1;
            }
            let mut en = (st + target_len).min(s.len());
            while en > st && !s.is_char_boundary(en) {
                en -= 1;
            }
            if en > st {
                total += en - st;
                deck.push(s[st..en].to_string());
            }
        }
        (deck, total)
    };

    let raw_refs: Vec<&str> = raws.iter().map(String::as_str).collect();
    let mut half_c: Vec<&str> = Vec::new();
    let mut half_d: Vec<&str> = Vec::new();
    let mut half_kc: Vec<&str> = Vec::new();
    let mut half_kd: Vec<&str> = Vec::new();
    for i in 0..mix_langs.len() {
        half_c.push(&nfcs[i]);
        half_c.push(&nfds[i]);
        half_d.push(&nfds[i]);
        half_d.push(&nfcs[i]);
        half_kc.push(&nfkcs[i]);
        half_kc.push(&nfkds[i]);
        half_kd.push(&nfkds[i]);
        half_kd.push(&nfkcs[i]);
    }

    let (deck_raw, tb_raw) = make_deck(&raw_refs, 0x1111_2222_3333_4444);
    let (deck_c50, tb_c50) = make_deck(&half_c, 0x2222_3333_4444_5555);
    let (deck_d50, tb_d50) = make_deck(&half_d, 0x3333_4444_5555_6666);
    let (deck_kc50, tb_kc50) = make_deck(&half_kc, 0x4444_5555_6666_7777);
    let (deck_kd50, tb_kd50) = make_deck(&half_kd, 0x5555_6666_7777_8888);

    let mut small_xx = [0u8; 8192];
    fn run_lat<F: FnMut(&str) -> usize>(deck: &[String], tb: usize, mut f: F) -> f64 {
        let n = deck.len();
        bench_gbps(tb, || {
            let mut idx = 0usize;
            let mut acc = 0usize;
            for _ in 0..n {
                let r = f(&deck[idx]);
                acc = acc.wrapping_add(r);
                idx = (idx + 1 + (r & 7)) % n;
            }
            acc
        })
    }

    println!("\n=== Anti-predictor mixed 10-script (Lemire lat mode, GB/s) ===");
    println!(
        "{:<14} {:>7} {:>7} | {:>7} {:>7} | {:>7} {:>7}",
        "workload", "xan", "swar", "xxutf", "icu", "xan/xx", "xan/icu"
    );

    type Case<'a> = (
        &'a str,
        &'a [String],
        usize,
        fn(&str) -> usize,
        fn(&str) -> usize,
        unsafe extern "C" fn(*const u8, usize, *mut u8) -> usize,
        Box<dyn Fn(&str) -> usize + 'a>,
    );
    let cases: [Case<'_>; 5] = [
        (
            "nfc raw",
            &deck_raw,
            tb_raw,
            |s| xanthos::nfc(s).len(),
            |s| xanthos::nfc_portable(s).len(),
            xxutf_normalize_utf8_nfc,
            Box::new(|s| icu_nfc.normalize(s).len()),
        ),
        (
            "nfc 50/50",
            &deck_c50,
            tb_c50,
            |s| xanthos::nfc(s).len(),
            |s| xanthos::nfc_portable(s).len(),
            xxutf_normalize_utf8_nfc,
            Box::new(|s| icu_nfc.normalize(s).len()),
        ),
        (
            "nfd 50/50",
            &deck_d50,
            tb_d50,
            |s| xanthos::nfd(s).len(),
            |s| xanthos::nfd_portable(s).len(),
            xxutf_normalize_utf8_nfd,
            Box::new(|s| icu_nfd.normalize(s).len()),
        ),
        (
            "nfkc 50/50",
            &deck_kc50,
            tb_kc50,
            |s| xanthos::nfkc(s).len(),
            |s| xanthos::nfkc_portable(s).len(),
            xxutf_normalize_utf8_nfkc,
            Box::new(|s| icu_nfkc.normalize(s).len()),
        ),
        (
            "nfkd 50/50",
            &deck_kd50,
            tb_kd50,
            |s| xanthos::nfkd(s).len(),
            |s| xanthos::nfkd_portable(s).len(),
            xxutf_normalize_utf8_nfkd,
            Box::new(|s| icu_nfkd.normalize(s).len()),
        ),
    ];
    for (name, deck, tb, fx, fp, fxx, ficu) in cases {
        let gx = run_lat(deck, tb, fx);
        let gp = run_lat(deck, tb, fp);
        let gxx = run_lat(deck, tb, |s| unsafe {
            fxx(s.as_ptr(), s.len(), small_xx.as_mut_ptr())
        });
        let gicu = run_lat(deck, tb, |s| ficu(s));
        println!(
            "{:<14} {:>7.2} {:>7.2} | {:>7.2} {:>7.2} | {:>6.2}x {:>6.2}x",
            name,
            gx,
            gp,
            gxx,
            gicu,
            gx / gxx,
            gx / gicu
        );
    }
}
