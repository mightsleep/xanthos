//! Self-contained A/B benchmark harness for comparing two `xanthos` commits on the same runner VM.
//! Emits machine-readable `METRIC\t<group>\t<name>\t<gbps>` lines to stdout.

use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

use icu_normalizer::{ComposingNormalizer, DecomposingNormalizer};

fn bench_gbps<F: FnMut() -> usize>(bytes: usize, mut f: F) -> f64 {
    let t0 = Instant::now();
    black_box(f());
    let first = t0.elapsed();
    let samples = if first > Duration::from_millis(120) { 2 } else { 3 };
    let min_time = Duration::from_millis(90);
    let mut best = f64::INFINITY;
    for _ in 0..samples {
        let mut iters = 0usize;
        let start = Instant::now();
        while start.elapsed() < min_time || iters < 2 {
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

fn emit(group: &str, name: &str, gbps: f64) {
    println!("METRIC\t{group}\t{name}\t{gbps:.4}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let corpus_dir = Path::new(args.get(1).map(String::as_str).unwrap_or("/tmp/xanthos-corpus"));
    let mb: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let target_bytes = mb * 1024 * 1024;

    let icu_nfc = ComposingNormalizer::new_nfc();
    let icu_nfd = DecomposingNormalizer::new_nfd();
    let icu_nfkc = ComposingNormalizer::new_nfkc();
    let icu_nfkd = DecomposingNormalizer::new_nfkd();

    let langs = [
        "en", "cs", "ru", "el", "vi", "ja", "ko", "zh", "ar", "he", "hi", "ta", "th", "ka", "fa",
    ];
    let nfkc_langs = ["en", "el", "ar", "he", "fa", "hi", "ta", "th", "ja", "ko"];
    let nfd_langs = ["en", "cs", "ar", "he", "hi", "ta", "th", "ko"];

    let mut nfc_data: Vec<(&str, String)> = Vec::new();
    let mut nfd_data: Vec<(&str, String)> = Vec::new();
    let mut raw_data: Vec<(&str, String)> = Vec::new();

    for lang in langs {
        let path = corpus_dir.join(lang).join("wiki.txt");
        if !path.is_file() {
            continue;
        }
        let raw = tile_to_bytes(&read_utf8(&path), target_bytes);
        let nfc_s = icu_nfc.normalize(&raw).into_owned();
        let nfd_s = icu_nfd.normalize(&nfc_s).into_owned();
        nfc_data.push((lang, nfc_s));
        nfd_data.push((lang, nfd_s));
        raw_data.push((lang, raw));
    }

    // 1. Clean zero-copy NFC across all 15 scripts
    for (lang, nfc_s) in &nfc_data {
        let res = xanthos::nfc(nfc_s);
        assert_eq!(res.as_ref(), nfc_s.as_str(), "{lang} clean NFC mismatch");
        let g = bench_gbps(nfc_s.len(), || xanthos::nfc(black_box(nfc_s)).len());
        emit("clean_nfc", lang, g);
    }

    // 2. Clean zero-copy NFKC across sticky + Stage-2 scripts
    for (lang, raw) in &raw_data {
        if !nfkc_langs.contains(lang) {
            continue;
        }
        let nfkc_s = icu_nfkc.normalize(raw).into_owned();
        let res = xanthos::nfkc(&nfkc_s);
        assert_eq!(res.as_ref(), nfkc_s.as_str(), "{lang} clean NFKC mismatch");
        let g = bench_gbps(nfkc_s.len(), || xanthos::nfkc(black_box(&nfkc_s)).len());
        emit("clean_nfkc", lang, g);
    }

    // 3. Clean zero-copy NFD across Stage-1 + filter_safe_nfd_marks scripts
    for (lang, nfd_s) in &nfd_data {
        if !nfd_langs.contains(lang) {
            continue;
        }
        let res = xanthos::nfd(nfd_s);
        assert_eq!(res.as_ref(), nfd_s.as_str(), "{lang} clean NFD mismatch");
        let g = bench_gbps(nfd_s.len(), || xanthos::nfd(black_box(nfd_s)).len());
        emit("clean_nfd", lang, g);
    }

    // 4. Dirty NFD -> NFC (reused buffer)
    let mut out = String::with_capacity(target_bytes * 2);
    for ((lang, nfc_s), (_, nfd_s)) in nfc_data.iter().zip(nfd_data.iter()) {
        if nfc_s == nfd_s {
            continue;
        }
        out.clear();
        xanthos::nfc_into(nfd_s, &mut out);
        assert_eq!(out, *nfc_s, "{lang} dirty NFD->NFC mismatch");
        let g = bench_gbps(nfd_s.len(), || {
            out.clear();
            xanthos::nfc_into(black_box(nfd_s), &mut out);
            out.len()
        });
        emit("dirty_nfd_to_nfc", lang, g);
    }

    // 5. Anti-predictor mixed 10-script (Lemire data-dependent latency mode)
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
    let mut half_c = Vec::new();
    let mut half_d = Vec::new();
    let mut half_kc = Vec::new();
    let mut half_kd = Vec::new();
    for i in 0..mix_langs.len() {
        half_c.push(nfcs[i].as_str());
        half_c.push(nfds[i].as_str());
        half_d.push(nfds[i].as_str());
        half_d.push(nfcs[i].as_str());
        half_kc.push(nfkcs[i].as_str());
        half_kc.push(nfkds[i].as_str());
        half_kd.push(nfkds[i].as_str());
        half_kd.push(nfkcs[i].as_str());
    }

    let (deck_raw, tb_raw) = make_deck(&raw_refs, 0x1111_2222_3333_4444);
    let (deck_c50, tb_c50) = make_deck(&half_c, 0x2222_3333_4444_5555);
    let (deck_d50, tb_d50) = make_deck(&half_d, 0x3333_4444_5555_6666);
    let (deck_kc50, tb_kc50) = make_deck(&half_kc, 0x4444_5555_6666_7777);
    let (deck_kd50, tb_kd50) = make_deck(&half_kd, 0x5555_6666_7777_8888);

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

    emit(
        "mixed_lat",
        "nfc_raw",
        run_lat(&deck_raw, tb_raw, |s| xanthos::nfc(s).len()),
    );
    emit(
        "mixed_lat",
        "nfc_50_50",
        run_lat(&deck_c50, tb_c50, |s| xanthos::nfc(s).len()),
    );
    emit(
        "mixed_lat",
        "nfd_50_50",
        run_lat(&deck_d50, tb_d50, |s| xanthos::nfd(s).len()),
    );
    emit(
        "mixed_lat",
        "nfkc_50_50",
        run_lat(&deck_kc50, tb_kc50, |s| xanthos::nfkc(s).len()),
    );
    emit(
        "mixed_lat",
        "nfkd_50_50",
        run_lat(&deck_kd50, tb_kd50, |s| xanthos::nfkd(s).len()),
    );
}
