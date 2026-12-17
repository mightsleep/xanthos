//! Benchmarks `xanthos::{nfc, nfd, nfkc, nfkd}` across all 3 dispatch levels (`avx512`, `avx2`, `port`)
//! against `icu_normalizer` and `unicode-normalization` (plus raw DRAM read/copy ceilings).
//!
//! Run with:
//! ```text
//! RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench
//! RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench -- --dir ~/.cache/tok-corpus
//! ```

use std::borrow::Cow;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

use icu_normalizer::{ComposingNormalizer, DecomposingNormalizer};
use unicode_normalization::UnicodeNormalization;

fn bench_gbps<F: FnMut() -> usize>(bytes: usize, mut f: F) -> f64 {
    let huge = bytes >= 32 * 1024 * 1024;
    let big = bytes >= 4 * 1024 * 1024;
    let warmups = if big { 1 } else { 3 };
    let samples = if big { 3 } else { 5 };
    let min_iters = if big { 1 } else { 5 };
    let min_time = Duration::from_millis(if huge { 150 } else { 120 });
    let t0 = Instant::now();
    for _ in 0..warmups {
        black_box(f());
    }
    // For very slow baselines on 64 MiB inputs (>200 ms per pass), 2 samples suffice.
    let samples = if huge && t0.elapsed() > Duration::from_millis(200) {
        2
    } else {
        samples
    };
    let mut best = f64::INFINITY;
    for _ in 0..samples {
        let mut iters = 0usize;
        let start = Instant::now();
        while start.elapsed() < min_time || iters < min_iters {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn raw_read_avx512(buf: &[u8]) -> usize {
    use std::arch::x86_64::*;
    let ptr = buf.as_ptr();
    let len = buf.len();
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let mut acc2 = _mm512_setzero_si512();
    let mut acc3 = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 256 <= len {
        acc0 = _mm512_or_si512(acc0, unsafe { _mm512_loadu_si512(ptr.add(i).cast()) });
        acc1 = _mm512_or_si512(acc1, unsafe { _mm512_loadu_si512(ptr.add(i + 64).cast()) });
        acc2 = _mm512_or_si512(acc2, unsafe { _mm512_loadu_si512(ptr.add(i + 128).cast()) });
        acc3 = _mm512_or_si512(acc3, unsafe { _mm512_loadu_si512(ptr.add(i + 192).cast()) });
        i += 256;
    }
    let acc = _mm512_or_si512(_mm512_or_si512(acc0, acc1), _mm512_or_si512(acc2, acc3));
    _mm_cvtsi128_si64(_mm512_castsi512_si128(acc)) as usize
}

fn measure_raw_read(buf: &[u8]) -> f64 {
    bench_gbps(buf.len(), || {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx512f") {
            return unsafe { raw_read_avx512(black_box(buf)) };
        }
        let mut acc = 0u64;
        let ptr = black_box(buf).as_ptr();
        let mut i = 0;
        while i + 32 <= buf.len() {
            unsafe {
                acc |= (ptr.add(i) as *const u64).read_unaligned();
                acc |= (ptr.add(i + 8) as *const u64).read_unaligned();
                acc |= (ptr.add(i + 16) as *const u64).read_unaligned();
                acc |= (ptr.add(i + 24) as *const u64).read_unaligned();
            }
            i += 32;
        }
        acc as usize
    })
}

fn measure_raw_copy(buf: &[u8]) -> f64 {
    let mut dst = vec![0u8; buf.len()];
    bench_gbps(buf.len(), || {
        dst.copy_from_slice(black_box(buf));
        black_box(dst[dst.len() - 1]) as usize
    })
}

fn measure_raw_alloc_copy(buf: &[u8]) -> f64 {
    bench_gbps(buf.len(), || {
        let mut dst = Vec::with_capacity(buf.len());
        dst.extend_from_slice(black_box(buf));
        dst.len()
    })
}

fn tile_to_bytes(s: &str, target_bytes: usize) -> String {
    if target_bytes == 0 || s.is_empty() || s.len() >= target_bytes {
        return s.to_string();
    }
    let reps = (target_bytes + s.len() - 1) / s.len();
    let mut out = String::with_capacity(reps * s.len());
    for _ in 0..reps {
        out.push_str(s);
    }
    out
}

fn read_utf8_file(p: &Path) -> String {
    let raw = fs::read(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    match String::from_utf8(raw) {
        Ok(s) => s,
        Err(e) => {
            let valid = e.utf8_error().valid_up_to();
            let mut bytes = e.into_bytes();
            if bytes.len() - valid <= 4 {
                bytes.truncate(valid);
                String::from_utf8(bytes).unwrap()
            } else {
                String::from_utf8_lossy(&bytes).into_owned()
            }
        }
    }
}

fn load_corpus(dir: &Path) -> Vec<(String, String)> {
    let mut files: Vec<(String, String)> = Vec::new();
    for entry in fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display())) {
        let p = entry.unwrap().path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("txt") {
            let name = p.file_stem().unwrap().to_string_lossy().into_owned();
            files.push((name, read_utf8_file(&p)));
        } else if p.is_dir() {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            let wiki = p.join("wiki.txt");
            if wiki.is_file() {
                files.push((name, read_utf8_file(&wiki)));
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let target_mb: usize = args
        .windows(2)
        .find(|w| w[0] == "--mb")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(0);
    let dir_arg: Option<String> = args.windows(2).find(|w| w[0] == "--dir").map(|w| w[1].clone());
    let into_only = args.iter().any(|a| a == "--into");
    let nfc_only = args.iter().any(|a| a == "--nfc-only");
    let skip_unorm = args.iter().any(|a| a == "--no-unorm");
    let target_bytes = target_mb * 1024 * 1024;

    let icu_nfc = ComposingNormalizer::new_nfc();
    let icu_nfd = DecomposingNormalizer::new_nfd();
    let icu_nfkc = ComposingNormalizer::new_nfkc();
    let icu_nfkd = DecomposingNormalizer::new_nfkd();

    let dir_path = dir_arg.as_deref().unwrap_or("../zwj/corpus");
    let files = load_corpus(Path::new(dir_path));

    let mut datasets: Vec<(String, String)> = Vec::new();
    if let Some((_, en_raw)) = files.iter().find(|(n, _)| n == "en") {
        let ascii: String = en_raw.bytes().filter(|b| *b < 0x80).map(|b| b as char).collect();
        datasets.push(("ascii".into(), ascii));
    }
    if dir_arg.is_none() {
        let latin1 = "Příliš žluťoučký kůň úpěl ďábelské ódy. Übermäßige Größe, café résumé naïve. ".repeat(4000);
        datasets.push(("latin1".into(), latin1));
    }
    datasets.extend(files);
    if target_bytes > 0 {
        println!("(Tiling each corpus dataset to >= {target_mb} MiB)");
        for (_, text) in &mut datasets {
            *text = tile_to_bytes(text, target_bytes);
        }
    }

    // Measure single-core hardware memory ceilings on the largest buffer in the corpus.
    let probe_bytes = datasets.iter().map(|(_, s)| s.len()).max().unwrap_or(64 * 1024 * 1024);
    let probe = vec![0x41u8; probe_bytes];
    let dram_read = measure_raw_read(&probe);
    let dram_copy = measure_raw_copy(&probe);
    let dram_alloc_copy = measure_raw_alloc_copy(&probe);
    drop(probe);
    println!(
        "Corpus: {dir_path} | Probe: {:.1} MiB | Raw read: {dram_read:.2} GB/s | Reused copy: {dram_copy:.2} GB/s | Fresh-alloc copy: {dram_alloc_copy:.2} GB/s\n",
        probe_bytes as f64 / (1024.0 * 1024.0)
    );

    if into_only {
        let mut scratch = String::with_capacity(probe_bytes * 2 + 64);
        println!(
            "=== NFD -> NFC reused buffer (`nfc_into` vs `icu::normalize_to`, GB/s, copy ceiling = {dram_copy:.2} GB/s) ==="
        );
        println!(
            "{:<8} {:>9} {:>8} {:>6} {:>8} {:>8} {:>8} {:>8}",
            "script", "bytes", "avx512", "%COPY", "avx2", "port", "icu_to", "512/icu"
        );
        for (name, raw) in &datasets {
            if name == "ascii" || name == "emoji" || name == "zh" || name == "th" {
                continue;
            }
            let nfd: String = icu_nfd.normalize(raw).into_owned();
            if nfd == *raw {
                continue;
            }
            let len = nfd.len();
            let g_wide = bench_gbps(len, || {
                scratch.clear();
                xanthos::nfc_into(black_box(&nfd), &mut scratch);
                scratch.len()
            });
            let g_avx2 = {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                {
                    bench_gbps(len, || {
                        scratch.clear();
                        xanthos::nfc_into_avx2(black_box(&nfd), &mut scratch);
                        scratch.len()
                    })
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
                {
                    0.0
                }
            };
            let g_port = bench_gbps(len, || {
                scratch.clear();
                xanthos::nfc_into_portable(black_box(&nfd), &mut scratch);
                scratch.len()
            });
            let icu_r = bench_gbps(len, || {
                scratch.clear();
                icu_nfc.normalize_to(black_box(&nfd), &mut scratch).unwrap();
                scratch.len()
            });
            println!(
                "{:<8} {:>9} {:>8.2} {:>5.0}% {:>8.2} {:>8.2} {:>8.2} {:>7.1}x",
                name,
                len,
                g_wide,
                100.0 * g_wide / dram_copy,
                g_avx2,
                g_port,
                icu_r,
                g_wide / icu_r
            );
        }

        println!(
            "\n=== NFC -> NFD reused buffer (`nfd_into` vs `icu::normalize_to`, GB/s, copy ceiling = {dram_copy:.2} GB/s) ==="
        );
        println!(
            "{:<8} {:>9} {:>8} {:>6} {:>8} {:>8} {:>8} {:>8}",
            "script", "bytes", "avx512", "%COPY", "avx2", "port", "icu_to", "512/icu"
        );
        for (name, raw) in &datasets {
            let nfc_s: String = icu_nfc.normalize(raw).into_owned();
            let nfd_s: String = icu_nfd.normalize(&nfc_s).into_owned();
            if nfc_s == nfd_s {
                continue;
            }
            let len = nfc_s.len();
            let g_wide = bench_gbps(len, || {
                scratch.clear();
                xanthos::nfd_into(black_box(&nfc_s), &mut scratch);
                scratch.len()
            });
            let g_avx2 = {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                {
                    bench_gbps(len, || {
                        scratch.clear();
                        xanthos::nfd_into_avx2(black_box(&nfc_s), &mut scratch);
                        scratch.len()
                    })
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
                {
                    0.0
                }
            };
            let g_port = bench_gbps(len, || {
                scratch.clear();
                xanthos::nfd_into_portable(black_box(&nfc_s), &mut scratch);
                scratch.len()
            });
            let icu_r = bench_gbps(len, || {
                scratch.clear();
                icu_nfd.normalize_to(black_box(&nfc_s), &mut scratch).unwrap();
                scratch.len()
            });
            println!(
                "{:<8} {:>9} {:>8.2} {:>5.0}% {:>8.2} {:>8.2} {:>8.2} {:>7.1}x",
                name,
                len,
                g_wide,
                100.0 * g_wide / dram_copy,
                g_avx2,
                g_port,
                icu_r,
                g_wide / icu_r
            );
        }
        return;
    }

    println!("=== Already-NFC corpus (GB/s, zero-alloc) ===");
    println!(
        "{:<8} {:>9} {:>8} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7}",
        "script", "bytes", "avx512", "%RAM", "avx2", "port", "icu_nfc", "unorm", "512/icu", "borrow"
    );
    for (name, raw) in &datasets {
        let text: String = icu_nfc.normalize(raw).into_owned();
        let len = text.len();
        let res = xanthos::nfc(&text);
        let borrowed = matches!(res, Cow::Borrowed(_));
        assert_eq!(res.as_ref(), text.as_str());

        let g_wide = bench_gbps(len, || xanthos::nfc(black_box(&text)).len());
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        let g_avx2 = bench_gbps(len, || xanthos::nfc_avx2(black_box(&text)).len());
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        let g_avx2 = 0.0;
        let g_port = bench_gbps(len, || xanthos::nfc_portable(black_box(&text)).len());
        let icu_r = bench_gbps(len, || icu_nfc.normalize(black_box(&text)).len());
        let unorm_r = if skip_unorm {
            0.0
        } else {
            bench_gbps(len, || black_box(&text).nfc().collect::<String>().len())
        };
        println!(
            "{:<8} {:>9} {:>8.2} {:>5.0}% {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>7.1}x {:>7}",
            name,
            len,
            g_wide,
            100.0 * g_wide / dram_read,
            g_avx2,
            g_port,
            icu_r,
            unorm_r,
            g_wide / icu_r,
            borrowed
        );
    }
    if nfc_only {
        return;
    }

    println!("\n=== NFD-decomposed -> NFC (dirty text, GB/s) ===");
    println!(
        "{:<8} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "script", "bytes", "avx512", "avx2", "port", "icu_nfc", "unorm", "512/icu", "512/un"
    );
    for (name, raw) in &datasets {
        if name == "ascii" || name == "emoji" || name == "zh" || name == "th" {
            continue;
        }
        let nfd: String = icu_nfd.normalize(raw).into_owned();
        if nfd == *raw {
            continue;
        }
        let len = nfd.len();
        let g_wide = bench_gbps(len, || xanthos::nfc(black_box(&nfd)).len());
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        let g_avx2 = bench_gbps(len, || xanthos::nfc_avx2(black_box(&nfd)).len());
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        let g_avx2 = 0.0;
        let g_port = bench_gbps(len, || xanthos::nfc_portable(black_box(&nfd)).len());
        let icu_r = bench_gbps(len, || icu_nfc.normalize(black_box(&nfd)).len());
        let unorm_r = if skip_unorm {
            0.0
        } else {
            bench_gbps(len, || black_box(&nfd).nfc().collect::<String>().len())
        };
        println!(
            "{:<8} {:>9} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>7.1}x {:>7.1}x",
            name,
            len,
            g_wide,
            g_avx2,
            g_port,
            icu_r,
            unorm_r,
            g_wide / icu_r,
            g_wide / unorm_r,
        );
    }

    println!("\n=== Already-NFD corpus (GB/s, zero-alloc) ===");
    println!(
        "{:<8} {:>9} {:>8} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7}",
        "script", "bytes", "avx512", "%RAM", "avx2", "port", "icu_nfd", "unorm", "512/icu", "borrow"
    );
    for (name, raw) in &datasets {
        let text: String = icu_nfd.normalize(raw).into_owned();
        let len = text.len();
        let res = xanthos::nfd(&text);
        let borrowed = matches!(res, Cow::Borrowed(_));
        assert_eq!(res.as_ref(), text.as_str());

        let g_wide = bench_gbps(len, || xanthos::nfd(black_box(&text)).len());
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        let g_avx2 = bench_gbps(len, || xanthos::nfd_avx2(black_box(&text)).len());
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        let g_avx2 = 0.0;
        let g_port = bench_gbps(len, || xanthos::nfd_portable(black_box(&text)).len());
        let icu_r = bench_gbps(len, || icu_nfd.normalize(black_box(&text)).len());
        let unorm_r = if skip_unorm {
            0.0
        } else {
            bench_gbps(len, || black_box(&text).nfd().collect::<String>().len())
        };
        println!(
            "{:<8} {:>9} {:>8.2} {:>5.0}% {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>7.1}x {:>7}",
            name,
            len,
            g_wide,
            100.0 * g_wide / dram_read,
            g_avx2,
            g_port,
            icu_r,
            unorm_r,
            g_wide / icu_r,
            borrowed
        );
    }

    println!("\n=== NFC -> NFD (dirty text, GB/s) ===");
    println!(
        "{:<8} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "script", "bytes", "avx512", "avx2", "port", "icu_nfd", "unorm", "512/icu", "512/un"
    );
    for (name, raw) in &datasets {
        let nfc_s: String = icu_nfc.normalize(raw).into_owned();
        let nfd_s: String = icu_nfd.normalize(&nfc_s).into_owned();
        if nfc_s == nfd_s {
            continue;
        }
        let len = nfc_s.len();
        let g_wide = bench_gbps(len, || xanthos::nfd(black_box(&nfc_s)).len());
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        let g_avx2 = bench_gbps(len, || xanthos::nfd_avx2(black_box(&nfc_s)).len());
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        let g_avx2 = 0.0;
        let g_port = bench_gbps(len, || xanthos::nfd_portable(black_box(&nfc_s)).len());
        let icu_r = bench_gbps(len, || icu_nfd.normalize(black_box(&nfc_s)).len());
        let unorm_r = if skip_unorm {
            0.0
        } else {
            bench_gbps(len, || black_box(&nfc_s).nfd().collect::<String>().len())
        };
        println!(
            "{:<8} {:>9} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>7.1}x {:>7.1}x",
            name,
            len,
            g_wide,
            g_avx2,
            g_port,
            icu_r,
            unorm_r,
            g_wide / icu_r,
            g_wide / unorm_r,
        );
    }

    println!("\n=== Already-NFKC corpus (GB/s, zero-alloc) ===");
    println!(
        "{:<8} {:>9} {:>8} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7}",
        "script", "bytes", "avx512", "%RAM", "avx2", "port", "icu_kc", "unorm", "512/icu", "borrow"
    );
    for (name, raw) in &datasets {
        let text: String = icu_nfkc.normalize(raw).into_owned();
        let len = text.len();
        let res = xanthos::nfkc(&text);
        let borrowed = matches!(res, Cow::Borrowed(_));
        assert_eq!(res.as_ref(), text.as_str());

        let g_wide = bench_gbps(len, || xanthos::nfkc(black_box(&text)).len());
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        let g_avx2 = bench_gbps(len, || xanthos::nfkc_avx2(black_box(&text)).len());
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        let g_avx2 = 0.0;
        let g_port = bench_gbps(len, || xanthos::nfkc_portable(black_box(&text)).len());
        let icu_r = bench_gbps(len, || icu_nfkc.normalize(black_box(&text)).len());
        let unorm_r = if skip_unorm {
            0.0
        } else {
            bench_gbps(len, || black_box(&text).nfkc().collect::<String>().len())
        };
        println!(
            "{:<8} {:>9} {:>8.2} {:>5.0}% {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>7.1}x {:>7}",
            name,
            len,
            g_wide,
            100.0 * g_wide / dram_read,
            g_avx2,
            g_port,
            icu_r,
            unorm_r,
            g_wide / icu_r,
            borrowed
        );
    }

    println!("\n=== Already-NFKD corpus (GB/s, zero-alloc) ===");
    println!(
        "{:<8} {:>9} {:>8} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7}",
        "script", "bytes", "avx512", "%RAM", "avx2", "port", "icu_kd", "unorm", "512/icu", "borrow"
    );
    for (name, raw) in &datasets {
        let text: String = icu_nfkd.normalize(raw).into_owned();
        let len = text.len();
        let res = xanthos::nfkd(&text);
        let borrowed = matches!(res, Cow::Borrowed(_));
        assert_eq!(res.as_ref(), text.as_str());

        let g_wide = bench_gbps(len, || xanthos::nfkd(black_box(&text)).len());
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        let g_avx2 = bench_gbps(len, || xanthos::nfkd_avx2(black_box(&text)).len());
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        let g_avx2 = 0.0;
        let g_port = bench_gbps(len, || xanthos::nfkd_portable(black_box(&text)).len());
        let icu_r = bench_gbps(len, || icu_nfkd.normalize(black_box(&text)).len());
        let unorm_r = if skip_unorm {
            0.0
        } else {
            bench_gbps(len, || black_box(&text).nfkd().collect::<String>().len())
        };
        println!(
            "{:<8} {:>9} {:>8.2} {:>5.0}% {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>7.1}x {:>7}",
            name,
            len,
            g_wide,
            100.0 * g_wide / dram_read,
            g_avx2,
            g_port,
            icu_r,
            unorm_r,
            g_wide / icu_r,
            borrowed
        );
    }
}
