//! Generates `src/tables.bin` from Unicode 18.0 UCD files in `ucd/`:
//!   - `ucd/UnicodeData.txt`
//!   - `ucd/CompositionExclusions.txt`
//!   - `ucd/DerivedNormalizationProps.txt`
//!
//! Covers all four UAX #15 normalization forms: NFC, NFD, NFKC, and NFKD.
//!
//! Run with:
//! ```text
//! cargo run --release --example tables
//! ```

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;

const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT; // 588
const S_COUNT: u32 = L_COUNT * N_COUNT; // 11172

fn is_hangul_syllable(c: u32) -> bool {
    c.wrapping_sub(S_BASE) < S_COUNT
}

fn hangul_decomp(c: u32) -> Vec<u32> {
    let s_index = c - S_BASE;
    let l = L_BASE + s_index / N_COUNT;
    let v = V_BASE + (s_index % N_COUNT) / T_COUNT;
    let t = s_index % T_COUNT;
    if t == 0 { vec![l, v] } else { vec![l, v, T_BASE + t] }
}

type FitResult = (BTreeMap<u8, u8>, [Option<(u8, u8)>; 128]);

/// Perfect hash fitter: maps `(lead, mid)` -> `(mid + offset[lead]) & 127` with zero collisions in 128 slots.
fn fit(by: &BTreeMap<u8, Vec<u8>>) -> FitResult {
    let mut entries: Vec<(u8, &[u8], u128)> = by
        .iter()
        .map(|(&l, ms)| {
            let mask = ms.iter().fold(0u128, |acc, &m| acc | (1u128 << (m as u32 & 127)));
            (l, ms.as_slice(), mask)
        })
        .collect();
    entries.sort_by_key(|e| std::cmp::Reverse(e.1.len()));

    // Exact DFS when few groups (e.g. NFKC/NFKD 3-byte leads: 5 groups!).
    if entries.len() <= 8 {
        fn dfs(idx: usize, used: u128, entries: &[(u8, &[u8], u128)], picked: &mut Vec<(usize, u8)>) -> bool {
            if idx == entries.len() {
                return true;
            }
            let mask = entries[idx].2;
            let max_d = if idx == 0 { 1 } else { 128 };
            for d in 0..max_d {
                let shifted = mask.rotate_left(d as u32);
                if used & shifted == 0 {
                    picked.push((idx, d as u8));
                    if dfs(idx + 1, used | shifted, entries, picked) {
                        return true;
                    }
                    picked.pop();
                }
            }
            false
        }
        let mut picked = Vec::with_capacity(entries.len());
        if dfs(0, 0, &entries, &mut picked) {
            let (mut slots, mut off) = ([None; 128], BTreeMap::new());
            for &(idx, d) in &picked {
                let (l, ms, _) = entries[idx];
                off.insert(l, d);
                for &m in ms {
                    slots[(m as usize + d as usize) & 127] = Some((l, m));
                }
            }
            return (off, slots);
        }
        let sizes: Vec<_> = entries.iter().map(|&(l, ms, _)| (l, ms.len())).collect();
        panic!(
            "exact DFS proved no 128-slot translation fit exists: total={}, groups={:02X?}",
            entries.iter().map(|e| e.1.len()).sum::<usize>(),
            sizes
        );
    }

    let mut order: Vec<(usize, u64, u8, usize)> = Vec::with_capacity(entries.len());
    let mut picked: Vec<(usize, u8)> = Vec::with_capacity(entries.len());
    for seed in 1..200_000u64 {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        order.clear();
        for (idx, &(l, ms, _)) in entries.iter().enumerate() {
            order.push((usize::MAX - ms.len(), rnd(), l, idx));
        }
        order.sort_unstable();
        let mut used = 0u128;
        picked.clear();
        let mut ok = true;
        for &(_, _, _, idx) in &order {
            let mask = entries[idx].2;
            let first = (rnd() % 128) as u8;
            let mut found = None;
            for step in 0..128u8 {
                let d = (first + step) & 127;
                let shifted = mask.rotate_left(d as u32);
                if used & shifted == 0 {
                    used |= shifted;
                    found = Some(d);
                    break;
                }
            }
            let Some(d) = found else {
                ok = false;
                break;
            };
            picked.push((idx, d));
        }
        if ok {
            let (mut slots, mut off) = ([None; 128], BTreeMap::new());
            for &(idx, d) in &picked {
                let (l, ms, _) = entries[idx];
                off.insert(l, d);
                for &m in ms {
                    slots[(m as usize + d as usize) & 127] = Some((l, m));
                }
            }
            return (off, slots);
        }
    }
    let mut sizes: Vec<_> = by.iter().map(|(&l, ms)| (l, ms.len())).collect();
    sizes.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    panic!(
        "the keys do not fit 128 slots: total={}, groups={:02X?}",
        by.values().map(|v| v.len()).sum::<usize>(),
        sizes
    );
}

fn interval_of(mask: u64) -> (u8, u8) {
    assert_ne!(mask, 0);
    let mut xs = [0u8; 64];
    let mut n = 0usize;
    let mut left = mask;
    while left != 0 {
        xs[n] = left.trailing_zeros() as u8;
        n += 1;
        left &= left - 1;
    }
    let gap = (0..n).max_by_key(|&i| (xs[(i + 1) % n] + 64 - xs[i]) % 64).unwrap();
    let first = xs[(gap + 1) % n];
    let span = (xs[gap] + 64 - first) % 64;
    let lo = 0x80 | first;
    let len = if first + span < 64 { span } else { span + 192 };
    (lo, len)
}

fn parse_range(s: &str) -> (u32, u32) {
    let s = s.trim();
    if let Some((a, b)) = s.split_once("..") {
        (u32::from_str_radix(a, 16).unwrap(), u32::from_str_radix(b, 16).unwrap())
    } else {
        let c = u32::from_str_radix(s, 16).unwrap();
        (c, c)
    }
}

fn utf8_key(c: usize) -> (u8, u8, u8) {
    if c < 0x800 {
        ((0xC0 | (c >> 6)) as u8, 0u8, (c & 63) as u8)
    } else if c < 0x10000 {
        ((0xE0 | (c >> 12)) as u8, ((c >> 6) & 63) as u8, (c & 63) as u8)
    } else {
        ((0xF0 | (c >> 18)) as u8, ((c >> 12) & 63) as u8, ((c >> 6) & 63) as u8)
    }
}

fn main() {
    let ud = fs::read_to_string("ucd/UnicodeData.txt").expect("read ucd/UnicodeData.txt");
    let ce = fs::read_to_string("ucd/CompositionExclusions.txt").expect("read ucd/CompositionExclusions.txt");
    let dnp = fs::read_to_string("ucd/DerivedNormalizationProps.txt").expect("read ucd/DerivedNormalizationProps.txt");

    // 1. Parse UnicodeData.txt: ccc, canonical decompositions, and compatibility decompositions.
    let mut ccc = vec![0u8; 0x11_0000];
    let mut raw_decomp: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut raw_compat: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut range_start: Option<u32> = None;
    for line in ud.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split(';').collect();
        let cp = u32::from_str_radix(f[0], 16).unwrap();
        let name = f[1];
        let c_ccc: u8 = f[3].parse().unwrap();
        if name.ends_with(", First>") {
            range_start = Some(cp);
            ccc[cp as usize] = c_ccc;
            continue;
        } else if name.ends_with(", Last>") {
            let start = range_start.take().unwrap();
            for c in start..=cp {
                ccc[c as usize] = c_ccc;
            }
            continue;
        }
        ccc[cp as usize] = c_ccc;
        let decomp = f[5].trim();
        if !decomp.is_empty() {
            let is_compat = decomp.starts_with('<');
            let rest = if is_compat {
                decomp.split_once('>').unwrap().1.trim()
            } else {
                decomp
            };
            let seq: Vec<u32> = rest
                .split_whitespace()
                .map(|hex| u32::from_str_radix(hex, 16).unwrap())
                .collect();
            if is_compat {
                raw_compat.insert(cp, seq);
            } else {
                assert!(!seq.is_empty() && seq.len() <= 2);
                raw_decomp.insert(cp, seq);
            }
        }
    }

    // 2. Parse CompositionExclusions.txt.
    let mut script_exclusions: HashSet<u32> = HashSet::new();
    for line in ce.lines() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let (a, b) = parse_range(line);
        for c in a..=b {
            script_exclusions.insert(c);
        }
    }

    // 3. Parse DerivedNormalizationProps.txt for NFC_QC, NFKC_QC, NFKD_QC, Full_Composition_Exclusion.
    // 0 = Yes, 1 = Maybe, 2 = No
    let mut nfc_qc = vec![0u8; 0x11_0000];
    let mut nfkc_qc = vec![0u8; 0x11_0000];
    let mut nfkd_qc = vec![0u8; 0x11_0000];
    let mut full_exclusions: HashSet<u32> = HashSet::new();
    for line in dnp.lines() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(';').map(|s| s.trim()).collect();
        if parts.len() < 2 {
            continue;
        }
        let (a, b) = parse_range(parts[0]);
        match parts[1] {
            "NFC_QC" => {
                let v = match parts[2] {
                    "M" => 1u8,
                    "N" => 2u8,
                    other => panic!("unexpected NFC_QC {other}"),
                };
                for c in a..=b {
                    nfc_qc[c as usize] = v;
                }
            }
            "NFKC_QC" => {
                let v = match parts[2] {
                    "M" => 1u8,
                    "N" => 2u8,
                    other => panic!("unexpected NFKC_QC {other}"),
                };
                for c in a..=b {
                    nfkc_qc[c as usize] = v;
                }
            }
            "NFKD_QC" => {
                let v = match parts[2] {
                    "N" => 2u8,
                    other => panic!("unexpected NFKD_QC {other}"),
                };
                for c in a..=b {
                    nfkd_qc[c as usize] = v;
                }
            }
            "Full_Composition_Exclusion" => {
                for c in a..=b {
                    full_exclusions.insert(c);
                }
            }
            _ => {}
        }
    }

    // Verify Full_Composition_Exclusion derivation.
    let mut derived_exclusions: HashSet<u32> = HashSet::new();
    for (&cp, seq) in &raw_decomp {
        if script_exclusions.contains(&cp) || seq.len() == 1 || ccc[seq[0] as usize] != 0 {
            derived_exclusions.insert(cp);
        }
    }
    assert_eq!(
        derived_exclusions, full_exclusions,
        "Full_Composition_Exclusion mismatch!"
    );

    // 4. Primary composition pairs (non-Hangul).
    let mut comp_pairs: Vec<(u32, u32, u32)> = Vec::new();
    let mut comp_first: HashSet<u32> = HashSet::new();
    let mut comp_second: HashSet<u32> = HashSet::new();
    for (&cp, seq) in &raw_decomp {
        if full_exclusions.contains(&cp) {
            continue;
        }
        assert_eq!(seq.len(), 2);
        assert_eq!(ccc[seq[0] as usize], 0);
        comp_pairs.push((seq[0], seq[1], cp));
        comp_first.insert(seq[0]);
        comp_second.insert(seq[1]);
    }
    comp_pairs.sort_unstable();
    println!(
        "Primary composition pairs (non-Hangul): {}, unique starters: {}, unique seconds: {}",
        comp_pairs.len(),
        comp_first.len(),
        comp_second.len()
    );

    // 5a. Fully flattened canonical NFD decompositions (non-Hangul).
    fn flatten_canon(cp: u32, raw: &HashMap<u32, Vec<u32>>, out: &mut Vec<u32>) {
        if let Some(seq) = raw.get(&cp) {
            for &c in seq {
                flatten_canon(c, raw, out);
            }
        } else {
            out.push(cp);
        }
    }
    let mut full_decomp: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut max_decomp_len = 0usize;
    let mut max_decomp_cp = 0u32;
    let mut total_decomp_chars = 0usize;
    for &cp in raw_decomp.keys() {
        let mut out = Vec::new();
        flatten_canon(cp, &raw_decomp, &mut out);
        for w in out.windows(2) {
            let ca = ccc[w[0] as usize];
            let cb = ccc[w[1] as usize];
            if ca != 0 && cb != 0 {
                assert!(ca <= cb, "raw NFD out of canonical order at U+{cp:04X}");
            }
        }
        max_decomp_len = max_decomp_len.max(out.len());
        max_decomp_cp = max_decomp_cp.max(cp);
        total_decomp_chars += out.len();
        full_decomp.insert(cp, out);
    }
    println!(
        "Canonical decompositions (non-Hangul): {}, chars: {}, max len: {}, max cp: U+{:04X}",
        full_decomp.len(),
        total_decomp_chars,
        max_decomp_len,
        max_decomp_cp
    );

    // 5b. Fully flattened compatibility NFKD decompositions (entries that differ from canonical NFD!).
    fn flatten_compat(cp: u32, canon: &HashMap<u32, Vec<u32>>, compat: &HashMap<u32, Vec<u32>>, out: &mut Vec<u32>) {
        if let Some(seq) = compat.get(&cp).or_else(|| canon.get(&cp)) {
            for &c in seq {
                if is_hangul_syllable(c) {
                    out.extend(hangul_decomp(c));
                } else {
                    flatten_compat(c, canon, compat, out);
                }
            }
        } else {
            out.push(cp);
        }
    }
    let mut full_compat: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut max_compat_len = 0usize;
    let mut max_compat_cp = 0u32;
    let mut total_compat_chars = 0usize;
    for c in 0..0x11_0000u32 {
        if is_hangul_syllable(c) {
            continue;
        }
        if raw_compat.contains_key(&c) || raw_decomp.contains_key(&c) {
            let mut kc = Vec::new();
            flatten_compat(c, &raw_decomp, &raw_compat, &mut kc);
            let differs_from_canon = match full_decomp.get(&c) {
                Some(nc) => nc != &kc,
                None => true,
            };
            if differs_from_canon {
                for w in kc.windows(2) {
                    let ca = ccc[w[0] as usize];
                    let cb = ccc[w[1] as usize];
                    if ca != 0 && cb != 0 {
                        assert!(ca <= cb, "raw NFKD out of canonical order at U+{c:04X}");
                    }
                }
                max_compat_len = max_compat_len.max(kc.len());
                max_compat_cp = max_compat_cp.max(c);
                total_compat_chars += kc.len();
                full_compat.insert(c, kc);
            }
        }
    }
    println!(
        "Compat decompositions (diff from canon): {}, chars: {}, max len: {}, max cp: U+{:04X}",
        full_compat.len(),
        total_compat_chars,
        max_compat_len,
        max_compat_cp
    );

    // 6. Hard-boundary invariant checks for NFC & NFKC over all 1,114,112 code points!
    for &b in &comp_second {
        assert_ne!(nfc_qc[b as usize], 0);
        assert_ne!(nfkc_qc[b as usize], 0);
    }
    for c in 0..0x11_0000u32 {
        if ccc[c as usize] == 0 && nfc_qc[c as usize] == 0 {
            let first = if is_hangul_syllable(c) {
                hangul_decomp(c)[0]
            } else if let Some(d) = full_decomp.get(&c) {
                d[0]
            } else {
                c
            };
            assert!(ccc[first as usize] == 0 && nfc_qc[first as usize] == 0 && !comp_second.contains(&first));
        }
        if ccc[c as usize] == 0 && nfkc_qc[c as usize] == 0 {
            let first = if is_hangul_syllable(c) {
                hangul_decomp(c)[0]
            } else if let Some(d) = full_compat.get(&c) {
                d[0]
            } else if let Some(d) = full_decomp.get(&c) {
                d[0]
            } else {
                c
            };
            assert!(ccc[first as usize] == 0 && nfkc_qc[first as usize] == 0 && !comp_second.contains(&first));
        }
        // Verify NFKD_QC agrees with `(is_hangul || canon_decomp || compat_decomp)`.
        let has_any_k = is_hangul_syllable(c) || full_decomp.contains_key(&c) || full_compat.contains_key(&c);
        assert_eq!(nfkd_qc[c as usize] != 0, has_any_k, "NFKD_QC mismatch at U+{c:04X}");
        // Verify: if `c` has `full_compat`, then `nfkc_qc[c] == 2 (No)`.
        if full_compat.contains_key(&c) {
            assert_eq!(nfkc_qc[c as usize], 2, "compat decomp U+{c:04X} has NFKC_QC != No");
        }
    }
    println!("All NFC & NFKC hard-boundary invariants PASSED!");

    // 7a. NFC calm filter (512 B: hot_lead[64], g[64], v[128], lo[128], len[128]).
    let can_compose_first = |c: u32| -> bool {
        if c.wrapping_sub(L_BASE) < L_COUNT {
            return true;
        }
        let s_idx = c.wrapping_sub(S_BASE);
        if s_idx < S_COUNT && s_idx.is_multiple_of(T_COUNT) {
            return true;
        }
        comp_first.contains(&c)
    };

    let mut hot_lead = [0u8; 64];
    let mut sets: BTreeMap<(u8, u8), u64> = BTreeMap::new();
    let mut max_interesting_cp = 0usize;
    for c in 0x80..0x11_0000usize {
        let danger = ccc[c] != 0 || nfc_qc[c] != 0;
        let has_d = is_hangul_syllable(c as u32)
            || full_decomp.contains_key(&(c as u32))
            || full_compat.contains_key(&(c as u32));
        if danger || has_d || can_compose_first(c as u32) || nfkc_qc[c] != 0 {
            max_interesting_cp = c;
        }
        if danger {
            let (lead, mid, next6) = utf8_key(c);
            hot_lead[(lead & 63) as usize] = 0xFF;
            *sets.entry((lead, mid)).or_insert(0) |= 1u64 << next6;
        }
    }
    let mut by: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
    for &(l, m) in sets.keys() {
        by.entry(l).or_default().push(m);
    }
    let (off, used) = fit(&by);
    let (mut g, mut v, mut lo, mut len) = ([0u8; 64], [0xFFu8; 128], [0u8; 128], [0u8; 128]);
    for (&l, &d) in &off {
        g[(l & 63) as usize] = d;
    }
    for (s, u) in used.iter().enumerate() {
        if let Some(k) = *u {
            v[s] = k.0;
            let (a, b) = interval_of(sets[&k]);
            lo[s] = a;
            len[s] = b;
        }
    }

    // 7b. NFD calm filter (excl. Hangul syllables `EA B0..ED 9E`): 127 keys -> 128 slots + exact 64b masks.
    let mut nfd_hot_lead = [0u8; 64];
    let mut nfd_sets: BTreeMap<(u8, u8), u64> = BTreeMap::new();
    let mut nfd_decomp_masks: BTreeMap<(u8, u8), u64> = BTreeMap::new();
    for (c, &cc) in ccc.iter().enumerate().skip(0x80) {
        if is_hangul_syllable(c as u32) {
            continue;
        }
        let has_d = full_decomp.contains_key(&(c as u32));
        if cc != 0 || has_d {
            let (lead, mid, next6) = utf8_key(c);
            nfd_hot_lead[(lead & 63) as usize] = 0xFF;
            *nfd_sets.entry((lead, mid)).or_insert(0) |= 1u64 << next6;
            if has_d {
                *nfd_decomp_masks.entry((lead, mid)).or_insert(0) |= 1u64 << next6;
            }
        }
    }
    for l in [0xEAu8, 0xEB, 0xEC, 0xED] {
        nfd_hot_lead[(l & 63) as usize] = 0xFF;
    }
    let mut nfd_by: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
    for &(l, m) in nfd_sets.keys() {
        nfd_by.entry(l).or_default().push(m);
    }
    let (nfd_off, nfd_used) = fit(&nfd_by);
    let (mut nfd_g, mut nfd_v, mut nfd_lo, mut nfd_len) = ([0u8; 64], [0xFFu8; 128], [0u8; 128], [0u8; 128]);
    let (mut nfd_hot_bits, mut nfd_decomp_bits) = ([0u64; 128], [0u64; 128]);
    for (&l, &d) in &nfd_off {
        nfd_g[(l & 63) as usize] = d;
    }
    for (s, u) in nfd_used.iter().enumerate() {
        if let Some(k) = *u {
            nfd_v[s] = k.0;
            let mask = nfd_sets[&k];
            let (a, b) = interval_of(mask);
            nfd_lo[s] = a;
            nfd_len[s] = b;
            nfd_hot_bits[s] = mask;
            nfd_decomp_bits[s] = if k.0 < 0xF0 {
                nfd_decomp_masks.get(&k).copied().unwrap_or(0)
            } else {
                mask
            };
        }
    }

    // 7c. NFKC calm filter:
    //   - `nfkc_hot_lead[64]`
    //   - 2-byte leads (`C0..DF`): direct 32-entry `nfkc_2b_lo_len[64]` (`lo == 0` = inactive!)
    //   - `E2`: direct 64-entry `nfkc_e2_lo[64]`, `nfkc_e2_len[64]` (`lo == 0` = inactive!) + exact `e2_80` u64 mask!
    //   - `EF`: direct rule `v1 >= 0xA4 && !(v1 == 0xB8 && v2 < 0x90)` (verified below!)
    //   - `F0 9F`: handled directly (`b2 - 0x84 <= 5 || b2 == 0xAF`) so standard emoji `F0 9F 8A..AE` stay calm!
    //   - `F0 != 9F`: direct 64-entry `nfkc_f0_lo[64]`, `nfkc_f0_len[64]` (`lo == 0` = inactive!)
    //   - Remaining 3-byte keys (`E0, E1, E3, EA`): ~89 keys -> 128-slot perfect hash!
    let mut nfkc_hot_lead = [0u8; 64];
    let mut nfkc_2b_masks = [0u64; 32];
    let mut nfkc_e2_masks = [0u64; 64];
    let mut nfkc_f0_masks = [0u64; 64];
    let mut nfkc_sets: BTreeMap<(u8, u8), u64> = BTreeMap::new();
    for c in 0x80..0x11_0000usize {
        if ccc[c] != 0 || nfkc_qc[c] != 0 {
            let (lead, mid, next6) = utf8_key(c);
            nfkc_hot_lead[(lead & 63) as usize] = 0xFF;
            if lead < 0xE0 {
                nfkc_2b_masks[(lead & 31) as usize] |= 1u64 << next6;
            } else if lead == 0xE2 {
                nfkc_e2_masks[mid as usize] |= 1u64 << next6;
            } else if lead == 0xEF {
                let b1 = 0x80 | mid;
                let b2 = 0x80 | next6;
                assert!(
                    b1 >= 0xA4 && !(b1 == 0xB8 && b2 < 0x90),
                    "EF rule violated at U+{c:04X} ({b1:02X} {b2:02X})"
                );
            } else if lead == 0xF0 {
                if mid == 0x1F {
                    let b2 = 0x80 | next6;
                    assert!(
                        (0x84..=0x89).contains(&b2) || b2 == 0xAF,
                        "F0 9F rule violated at U+{c:04X} (b2={b2:02X})"
                    );
                } else {
                    nfkc_f0_masks[mid as usize] |= 1u64 << next6;
                }
            } else {
                *nfkc_sets.entry((lead, mid)).or_insert(0) |= 1u64 << next6;
            }
        }
    }
    println!("NFKC 3-byte hash keys (excl. 2B, E2, EF, F0): {}", nfkc_sets.len());
    let mut nfkc_by: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
    for &(l, m) in nfkc_sets.keys() {
        nfkc_by.entry(l).or_default().push(m);
    }
    let (nfkc_off, nfkc_used) = fit(&nfkc_by);
    let (mut nfkc_g, mut nfkc_v, mut nfkc_lo, mut nfkc_len) = ([0u8; 64], [0xFFu8; 128], [0u8; 128], [0u8; 128]);
    let mut nfkc_hot_bits = [0u64; 128];
    let mut nfkc_2b_lo_len = [0u8; 64]; // [0..32] = lo (0 if inactive), [32..64] = len
    for i in 0..32 {
        if nfkc_2b_masks[i] != 0 {
            let (a, b) = interval_of(nfkc_2b_masks[i]);
            nfkc_2b_lo_len[i] = a;
            nfkc_2b_lo_len[32 + i] = b;
        }
    }
    let (mut nfkc_e2_lo, mut nfkc_e2_len) = ([0u8; 64], [0u8; 64]);
    for i in 0..64 {
        if nfkc_e2_masks[i] != 0 {
            let (a, b) = interval_of(nfkc_e2_masks[i]);
            nfkc_e2_lo[i] = a;
            nfkc_e2_len[i] = b;
        }
    }
    let (mut nfkc_f0_lo, mut nfkc_f0_len) = ([0u8; 64], [0u8; 64]);
    for i in 0..64 {
        if nfkc_f0_masks[i] != 0 {
            let (a, b) = interval_of(nfkc_f0_masks[i]);
            nfkc_f0_lo[i] = a;
            nfkc_f0_len[i] = b;
        }
    }
    for (&l, &d) in &nfkc_off {
        nfkc_g[(l & 63) as usize] = d;
    }
    for (s, u) in nfkc_used.iter().enumerate() {
        if let Some(k) = *u {
            nfkc_v[s] = k.0;
            let mask = nfkc_sets[&k];
            let (a, b) = interval_of(mask);
            nfkc_lo[s] = a;
            nfkc_len[s] = b;
            nfkc_hot_bits[s] = mask;
        }
    }
    println!(
        "NFKC 128-slot fit PASSED! (nfkc_e2_80_bits = 0x{:016X})",
        nfkc_e2_masks[0]
    );

    // 7d. NFKD calm filter:
    //   - `nfkd_hot_lead[64]` (incl. Hangul EA..ED)
    //   - 2-byte leads (`C0..DF`): direct 32-entry `nfkd_2b_lo_len[64]` + exact `nfkd_2b_hot_bits[32]`
    //   - `E2`: direct 64-entry `nfkd_e2_lo[64]`, `nfkd_e2_len[64]`
    //   - Hangul (`EA B0..ED 9E`), `EF`, `F0` (`F0 9F` direct + `nfkd_f0_lo/len[64]`)
    //   - Remaining 3-byte keys (`E0, E1, E3, EA`): <= 95 keys -> 128-slot perfect hash!
    let mut nfkd_hot_lead = [0u8; 64];
    let mut nfkd_2b_masks = [0u64; 32];
    let mut nfkd_2b_decomp = [0u64; 32];
    let mut nfkd_e2_masks = [0u64; 64];
    let mut nfkd_f0_masks = [0u64; 64];
    let mut nfkd_sets: BTreeMap<(u8, u8), u64> = BTreeMap::new();
    let mut nfkd_decomp_masks: BTreeMap<(u8, u8), u64> = BTreeMap::new();
    for (c, &cc) in ccc.iter().enumerate().skip(0x80) {
        if is_hangul_syllable(c as u32) {
            continue;
        }
        let has_d = full_decomp.contains_key(&(c as u32)) || full_compat.contains_key(&(c as u32));
        if cc != 0 || has_d {
            let (lead, mid, next6) = utf8_key(c);
            nfkd_hot_lead[(lead & 63) as usize] = 0xFF;
            if lead < 0xE0 {
                nfkd_2b_masks[(lead & 31) as usize] |= 1u64 << next6;
                if has_d {
                    nfkd_2b_decomp[(lead & 31) as usize] |= 1u64 << next6;
                }
            } else if lead == 0xE2 {
                nfkd_e2_masks[mid as usize] |= 1u64 << next6;
            } else if lead == 0xEF {
                let b1 = 0x80 | mid;
                let b2 = 0x80 | next6;
                assert!(
                    b1 >= 0xA4 && !(b1 == 0xB8 && b2 < 0x90),
                    "NFKD EF rule violated at U+{c:04X}"
                );
            } else if lead == 0xF0 {
                if mid == 0x1F {
                    let b2 = 0x80 | next6;
                    assert!(
                        (0x84..=0x89).contains(&b2) || b2 == 0xAF,
                        "NFKD F0 9F rule violated at U+{c:04X}"
                    );
                } else {
                    nfkd_f0_masks[mid as usize] |= 1u64 << next6;
                }
            } else {
                *nfkd_sets.entry((lead, mid)).or_insert(0) |= 1u64 << next6;
                if has_d {
                    *nfkd_decomp_masks.entry((lead, mid)).or_insert(0) |= 1u64 << next6;
                }
            }
        }
    }
    for l in [0xEAu8, 0xEB, 0xEC, 0xED] {
        nfkd_hot_lead[(l & 63) as usize] = 0xFF;
    }
    println!(
        "NFKD 3-byte hash keys (excl. 2B, Hangul, E2, EF, F0): {}",
        nfkd_sets.len()
    );
    let mut nfkd_by: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
    for &(l, m) in nfkd_sets.keys() {
        nfkd_by.entry(l).or_default().push(m);
    }
    let (nfkd_off, nfkd_used) = fit(&nfkd_by);
    let (mut nfkd_g, mut nfkd_v, mut nfkd_lo, mut nfkd_len) = ([0u8; 64], [0xFFu8; 128], [0u8; 128], [0u8; 128]);
    let (mut nfkd_hot_bits, mut nfkd_decomp_bits) = ([0u64; 128], [0u64; 128]);
    let mut nfkd_2b_lo_len = [0u8; 64];
    for i in 0..32 {
        if nfkd_2b_masks[i] != 0 {
            let (a, b) = interval_of(nfkd_2b_masks[i]);
            nfkd_2b_lo_len[i] = a;
            nfkd_2b_lo_len[32 + i] = b;
        }
    }
    let (mut nfkd_e2_lo, mut nfkd_e2_len) = ([0u8; 64], [0u8; 64]);
    for i in 0..64 {
        if nfkd_e2_masks[i] != 0 {
            let (a, b) = interval_of(nfkd_e2_masks[i]);
            nfkd_e2_lo[i] = a;
            nfkd_e2_len[i] = b;
        }
    }
    let (mut nfkd_f0_lo, mut nfkd_f0_len) = ([0u8; 64], [0u8; 64]);
    for i in 0..64 {
        if nfkd_f0_masks[i] != 0 {
            let (a, b) = interval_of(nfkd_f0_masks[i]);
            nfkd_f0_lo[i] = a;
            nfkd_f0_len[i] = b;
        }
    }
    for (&l, &d) in &nfkd_off {
        nfkd_g[(l & 63) as usize] = d;
    }
    for (s, u) in nfkd_used.iter().enumerate() {
        if let Some(k) = *u {
            nfkd_v[s] = k.0;
            let mask = nfkd_sets[&k];
            let (a, b) = interval_of(mask);
            nfkd_lo[s] = a;
            nfkd_len[s] = b;
            nfkd_hot_bits[s] = mask;
            nfkd_decomp_bits[s] = nfkd_decomp_masks.get(&k).copied().unwrap_or(0);
        }
    }
    println!(
        "NFKD 128-slot fit PASSED! (nfkd_e2_80_bits = 0x{:016X})",
        nfkd_e2_masks[0]
    );

    // Verify ALL FOUR calm filters (0 false negatives across all 1,114,112 code points!).
    for c in 0x80..0x11_0000usize {
        let Some(ch) = char::from_u32(c as u32) else { continue };
        let mut buf = [0u8; 4];
        let b = ch.encode_utf8(&mut buf).as_bytes();
        let hangul = is_hangul_syllable(c as u32);
        let hit_hangul =
            (b[0] == 0xEA && b[1] >= 0xB0) || b[0] == 0xEB || b[0] == 0xEC || (b[0] == 0xED && b[1] <= 0x9E);

        // NFC check
        if ccc[c] != 0 || nfc_qc[c] != 0 {
            assert_ne!(hot_lead[(b[0] & 63) as usize], 0);
            let s = if b[0] >= 0xE0 {
                (g[(b[0] & 63) as usize].wrapping_add(b[1]) & 127) as usize
            } else {
                (g[(b[0] & 63) as usize] & 127) as usize
            };
            let next = if b[0] >= 0xE0 { b[2] } else { b[1] };
            assert!(v[s] == b[0] && next.wrapping_sub(lo[s]) <= len[s]);
        }
        // NFD check
        let has_canon = hangul || full_decomp.contains_key(&(c as u32));
        if ccc[c] != 0 || has_canon {
            assert_ne!(nfd_hot_lead[(b[0] & 63) as usize], 0);
            let s = if b[0] >= 0xE0 {
                (nfd_g[(b[0] & 63) as usize].wrapping_add(b[1]) & 127) as usize
            } else {
                (nfd_g[(b[0] & 63) as usize] & 127) as usize
            };
            let next = if b[0] >= 0xE0 { b[2] } else { b[1] };
            assert!(hit_hangul || (nfd_v[s] == b[0] && next.wrapping_sub(nfd_lo[s]) <= nfd_len[s]));
        }
        // NFKC check
        if ccc[c] != 0 || nfkc_qc[c] != 0 {
            assert_ne!(nfkc_hot_lead[(b[0] & 63) as usize], 0);
            let hit_kc = if b[0] < 0xE0 {
                let i = (b[0] & 31) as usize;
                nfkc_2b_lo_len[i] != 0 && b[1].wrapping_sub(nfkc_2b_lo_len[i]) <= nfkc_2b_lo_len[32 + i]
            } else if b[0] == 0xE2 {
                let m = (b[1] & 63) as usize;
                nfkc_e2_lo[m] != 0 && b[2].wrapping_sub(nfkc_e2_lo[m]) <= nfkc_e2_len[m]
            } else if b[0] == 0xEF {
                b[1] >= 0xA4 && !(b[1] == 0xB8 && b[2] < 0x90)
            } else if b[0] == 0xF0 {
                if b[1] == 0x9F {
                    b[2].wrapping_sub(0x84) <= 5 || b[2] == 0xAF
                } else {
                    let m = (b[1] & 63) as usize;
                    nfkc_f0_lo[m] != 0 && b[2].wrapping_sub(nfkc_f0_lo[m]) <= nfkc_f0_len[m]
                }
            } else {
                let s = (nfkc_g[(b[0] & 63) as usize].wrapping_add(b[1]) & 127) as usize;
                nfkc_v[s] == b[0] && b[2].wrapping_sub(nfkc_lo[s]) <= nfkc_len[s]
            };
            assert!(hit_kc, "NFKC filter FN at U+{c:04X}");
        }
        // NFKD check
        let has_k = has_canon || full_compat.contains_key(&(c as u32));
        if ccc[c] != 0 || has_k {
            assert_ne!(nfkd_hot_lead[(b[0] & 63) as usize], 0);
            let hit_kd = if hit_hangul {
                true
            } else if b[0] < 0xE0 {
                let i = (b[0] & 31) as usize;
                nfkd_2b_lo_len[i] != 0 && b[1].wrapping_sub(nfkd_2b_lo_len[i]) <= nfkd_2b_lo_len[32 + i]
            } else if b[0] == 0xE2 {
                let m = (b[1] & 63) as usize;
                nfkd_e2_lo[m] != 0 && b[2].wrapping_sub(nfkd_e2_lo[m]) <= nfkd_e2_len[m]
            } else if b[0] == 0xEF {
                b[1] >= 0xA4 && !(b[1] == 0xB8 && b[2] < 0x90)
            } else if b[0] == 0xF0 {
                if b[1] == 0x9F {
                    b[2].wrapping_sub(0x84) <= 5 || b[2] == 0xAF
                } else {
                    let m = (b[1] & 63) as usize;
                    nfkd_f0_lo[m] != 0 && b[2].wrapping_sub(nfkd_f0_lo[m]) <= nfkd_f0_len[m]
                }
            } else {
                let s = (nfkd_g[(b[0] & 63) as usize].wrapping_add(b[1]) & 127) as usize;
                nfkd_v[s] == b[0] && b[2].wrapping_sub(nfkd_lo[s]) <= nfkd_len[s]
            };
            assert!(hit_kd, "NFKD filter FN at U+{c:04X}");
        }
    }
    println!("ALL FOUR calm filters (NFC, NFD, NFKC, NFKD) PASSED with 0 false negatives!");

    // 8. Unified 1-byte `prop_id` table!
    // Meta tuple: (ccc: u8, flags: u8) where:
    //   bits 0..2  = nfc_qc (0=Yes, 1=Maybe, 2=No)
    //   bit 2 (4)  = has_canon_decomp (non-Hangul OR Hangul)
    //   bit 3 (8)  = can_compose_first
    //   bit 4 (16) = has_compat_decomp (differs from canonical decomp -> implies nfkc_qc == No!)
    //   bit 5 (32) = nfkc_qc_diff_no (redundant check: nfkc_qc == 2 iff nfc_qc == 2 || has_compat_decomp!)
    // Let's assert that `nfkc_qc` is 100% determined by `(nfc_qc, has_compat_decomp)`!
    for c in 0..0x11_0000usize {
        let has_k = full_compat.contains_key(&(c as u32));
        let expected_nfkc_qc = if has_k { 2 } else { nfc_qc[c] };
        assert_eq!(
            nfkc_qc[c], expected_nfkc_qc,
            "NFKC_QC unexpected at U+{c:04X}: nfc={} k={}",
            nfc_qc[c], has_k
        );
    }
    println!("Verified: NFKC_QC == (if has_compat_decomp {{ No }} else {{ NFC_QC }}) for ALL 1,114,112 code points!");

    // Reserve calm prop_ids:
    //   0..=3: NFKC-calm AND NFC-calm (ccc=0, nfc_qc=0, !compat_d)
    //     0 = !canon_d, !comp_f  (universal inert!)
    //     1 = !canon_d,  comp_f
    //     2 =  canon_d, !comp_f
    //     3 =  canon_d,  comp_f
    //   4..=7: NFC-calm ONLY (ccc=0, nfc_qc=0, compat_d -> NFKC_QC=No!)
    //     4 = !canon_d, !comp_f, compat_d
    //     5 = !canon_d,  comp_f, compat_d
    //     6 =  canon_d, !comp_f, compat_d
    //     7 =  canon_d,  comp_f, compat_d
    //   >= 8: non-NFC-calm (`ccc != 0 || nfc_qc != Yes`)
    let mut meta: Vec<(u8, u8)> = vec![(0, 0), (0, 8), (0, 4), (0, 12), (0, 16), (0, 24), (0, 20), (0, 28)];
    let mut meta_map: HashMap<(u8, u8), u8> = HashMap::new();
    for (id, &k) in meta.iter().enumerate() {
        meta_map.insert(k, id as u8);
    }

    let prop_blocks = (max_interesting_cp >> 6) + 1;
    let mut all_props = vec![0u8; prop_blocks * 64];
    for c in 0..prop_blocks * 64 {
        let has_d = is_hangul_syllable(c as u32) || full_decomp.contains_key(&(c as u32));
        let has_k = full_compat.contains_key(&(c as u32));
        let comp_f = can_compose_first(c as u32);
        let flags = nfc_qc[c] | ((has_d as u8) << 2) | ((comp_f as u8) << 3) | ((has_k as u8) << 4);
        let key = (ccc[c], flags);
        let id = *meta_map.entry(key).or_insert_with(|| {
            let id = meta.len();
            assert!(id < 256, "more than 255 distinct meta tuples!");
            meta.push(key);
            id as u8
        });
        all_props[c] = id;
    }
    println!("Distinct (ccc, flags) tuples: {} (fits in u8!)", meta.len());

    let mut rows: Vec<[u8; 64]> = Vec::new();
    let mut row_map: HashMap<[u8; 64], u16> = HashMap::new();
    let mut block_idx: Vec<u16> = Vec::with_capacity(prop_blocks);
    for &row in all_props.as_chunks::<64>().0 {
        let idx = *row_map.entry(row).or_insert_with(|| {
            let idx = rows.len() as u16;
            rows.push(row);
            idx
        });
        block_idx.push(idx);
    }
    println!(
        "Property table: {} blocks, {} unique 64B rows -> {} B",
        prop_blocks,
        rows.len(),
        block_idx.len() * 2 + rows.len() * 64
    );

    // 9a. Canonical decomp hash table (4096 x u32) + decomp_pool.
    assert!(max_decomp_cp < (1 << 18) && max_decomp_len <= 4 && total_decomp_chars < (1 << 12));
    let mut decomp_pool: Vec<u32> = Vec::with_capacity(total_decomp_chars);
    let mut decomp_ht = vec![0u32; 4096];
    for (&cp, seq) in &full_decomp {
        let off = decomp_pool.len() as u32;
        decomp_pool.extend_from_slice(seq);
        let entry = (cp << 14) | (((seq.len() as u32 - 1) & 3) << 12) | off;
        let mut h = (cp.wrapping_mul(0x9E37_79B1) >> 20) as usize & 4095;
        while decomp_ht[h] != 0 {
            h = (h + 1) & 4095;
        }
        decomp_ht[h] = entry;
    }

    // 9b. Compat decomp hash table (8192 x u32) + compat_pool.
    // Entry: `(cp << 13) | off` (cp < 2^17 -> 17+13=30 bits!).
    // `compat_pool[off]` stores `(len << 24) | flags | first_cp`, followed by remaining `len - 1` scalar values!
    // Monoid flags in `compat_pool[off]`:
    // - bit 21 (`COMPAT_LEFT_RESET`): `ccc(first_cp) == 0 && NFC_QC(first_cp) == Yes` (cannot reorder left or
    //   compose with any preceding starter; hard left boundary for both NFKC and NFKD).
    // - bit 22 (`COMPAT_ALREADY_NFC`): `seq` is already in NFC (flattened, canonically ordered, and zero
    //   unblocked pairs compose under UAX #15 D117 including Hangul).
    const COMPAT_LEFT_RESET: u32 = 1 << 21;
    const COMPAT_ALREADY_NFC: u32 = 1 << 22;
    let comp_map: HashMap<(u32, u32), u32> = comp_pairs.iter().map(|&(a, b, c)| ((a, b), c)).collect();
    let compose_pair = |a: u32, b: u32| -> Option<u32> {
        let l_idx = a.wrapping_sub(L_BASE);
        if l_idx < L_COUNT {
            let v_idx = b.wrapping_sub(V_BASE);
            if v_idx < V_COUNT {
                return Some(S_BASE + (l_idx * V_COUNT + v_idx) * T_COUNT);
            }
        }
        let s_idx = a.wrapping_sub(S_BASE);
        if s_idx < S_COUNT && s_idx.is_multiple_of(T_COUNT) {
            let t_idx = b.wrapping_sub(T_BASE);
            if t_idx > 0 && t_idx < T_COUNT {
                return Some(a + t_idx);
            }
        }
        comp_map.get(&(a, b)).copied()
    };
    assert!(max_compat_cp < (1 << 17) && max_compat_len <= 31 && total_compat_chars < (1 << 13));
    let mut compat_pool: Vec<u32> = Vec::with_capacity(total_compat_chars);
    let mut compat_ht = vec![0u32; 8192];
    let mut max_k_probes = 0usize;
    let mut n_left_reset = 0usize;
    let mut n_already_nfc = 0usize;
    let mut n_both_monoid = 0usize;
    for (&cp, seq) in &full_compat {
        let off = compat_pool.len() as u32;
        assert!(!seq.is_empty() && seq[0] < (1 << 21));
        for &ch in seq {
            assert!(ch < (1 << 21));
            assert!(!is_hangul_syllable(ch) && !full_decomp.contains_key(&ch) && !full_compat.contains_key(&ch));
            assert_ne!(nfc_qc[ch as usize], 2, "compat target U+{ch:04X} has NFC_QC=N");
        }
        let left_reset = ccc[seq[0] as usize] == 0 && nfc_qc[seq[0] as usize] == 0;
        if left_reset {
            assert!(
                !comp_second.contains(&seq[0])
                    && seq[0].wrapping_sub(V_BASE) >= V_COUNT
                    && !(seq[0] > T_BASE && seq[0] < T_BASE + T_COUNT)
            );
            n_left_reset += 1;
        }
        let mut starter: Option<u32> = None;
        let mut last_ccc = 0u8;
        let mut already_nfc = true;
        for &ch in seq {
            let ch_ccc = ccc[ch as usize];
            if let Some(s) = starter {
                let unblocked = last_ccc == 0 || last_ccc < ch_ccc;
                if unblocked && compose_pair(s, ch).is_some() {
                    already_nfc = false;
                    break;
                }
            }
            if ch_ccc == 0 {
                starter = Some(ch);
                last_ccc = 0;
            } else {
                last_ccc = ch_ccc;
            }
        }
        if already_nfc {
            n_already_nfc += 1;
        }
        if left_reset && already_nfc {
            n_both_monoid += 1;
        }
        let mut word0 = ((seq.len() as u32) << 24) | seq[0];
        if left_reset {
            word0 |= COMPAT_LEFT_RESET;
        }
        if already_nfc {
            word0 |= COMPAT_ALREADY_NFC;
        }
        compat_pool.push(word0);
        for &ch in &seq[1..] {
            compat_pool.push(ch);
        }
        let entry = (cp << 13) | off;
        assert_ne!(entry, 0);
        let mut h = (cp.wrapping_mul(0x9E37_79B1) >> 19) as usize & 8191;
        let mut probes = 1;
        while compat_ht[h] != 0 {
            h = (h + 1) & 8191;
            probes += 1;
        }
        compat_ht[h] = entry;
        max_k_probes = max_k_probes.max(probes);
    }
    println!(
        "Compat decomp HT: 8192 x u32 ({} B) + pool {} x u32 ({} B), max probes = {}, left_reset = {}/{}, already_nfc = {}/{}, both = {}/{}",
        compat_ht.len() * 4,
        compat_pool.len(),
        compat_pool.len() * 4,
        max_k_probes,
        n_left_reset,
        full_compat.len(),
        n_already_nfc,
        full_compat.len(),
        n_both_monoid,
        full_compat.len()
    );

    // 10. Composition hash table (2048 x u64).
    let mut comp_ht = vec![0u64; 2048];
    for &(a, b, composed) in &comp_pairs {
        let entry = ((a as u64) << 42) | ((b as u64) << 21) | (composed as u64);
        let mut h = (((a.wrapping_mul(0x9E37_79B1)) ^ (b.wrapping_mul(0x85EB_CA77))) >> 21) as usize & 2047;
        while comp_ht[h] != 0 {
            h = (h + 1) & 2047;
        }
        comp_ht[h] = entry;
    }

    // 11. Serialize src/tables.bin (every SIMD section 64-byte aligned!).
    //   [0..512]       NFC filter: hot_lead[64], g[64], v[128], lo[128], len[128]
    //   [512..1024]    NFD filter: hot_lead[64], g[64], v[128], lo[128], len[128]
    //   [1024..2048]   NFD exact hot_bits: [u64; 128]
    //   [2048..3072]   NFD exact decomp_bits: [u64; 128]
    //   [3072..3904]   NFKC filter: hot_lead[64], g[64], v[128], lo[128], len[128], 2b_lo_len[64], e2_lo[64], e2_len[64], f0_lo[64], f0_len[64]
    //   [3904..4928]   NFKC exact hot_bits: [u64; 128]
    //   [4928..5184]   NFKC 2b_hot_bits: [u64; 32]
    //   [5184..6016]   NFKD filter: hot_lead[64], g[64], v[128], lo[128], len[128], 2b_lo_len[64], e2_lo[64], e2_len[64], f0_lo[64], f0_len[64]
    //   [6016..7040]   NFKD exact hot_bits: [u64; 128]
    //   [7040..8064]   NFKD exact decomp_bits: [u64; 128]
    //   [8064..8320]   NFKD 2b_hot_bits: [u64; 32]
    //   [8320..8576]   NFKD 2b_decomp_bits: [u64; 32]
    //   [8576..9088]   meta: [u16; 256]
    //   [9088..9104]   header: [u32; 4] = [prop_blocks, rows.len(), decomp_pool.len(), compat_pool.len()]
    //   [9104..]       decomp_ht[4096*4], comp_ht[2048*8], compat_ht[8192*4],
    //                  decomp_pool[..*4], compat_pool[..*4], block_idx[..*2], rows[..*64]
    let mut out: Vec<u8> = Vec::new();
    // NFC filter [0..512]
    out.extend_from_slice(&hot_lead);
    out.extend_from_slice(&g);
    out.extend_from_slice(&v);
    out.extend_from_slice(&lo);
    out.extend_from_slice(&len);
    assert_eq!(out.len(), 512);
    // NFD filter + masks [512..3072]
    out.extend_from_slice(&nfd_hot_lead);
    out.extend_from_slice(&nfd_g);
    out.extend_from_slice(&nfd_v);
    out.extend_from_slice(&nfd_lo);
    out.extend_from_slice(&nfd_len);
    for &m in &nfd_hot_bits {
        out.extend_from_slice(&m.to_le_bytes());
    }
    for &m in &nfd_decomp_bits {
        out.extend_from_slice(&m.to_le_bytes());
    }
    assert_eq!(out.len(), 3072);
    // NFKC filter + masks [3072..5184]
    out.extend_from_slice(&nfkc_hot_lead);
    out.extend_from_slice(&nfkc_g);
    out.extend_from_slice(&nfkc_v);
    out.extend_from_slice(&nfkc_lo);
    out.extend_from_slice(&nfkc_len);
    out.extend_from_slice(&nfkc_2b_lo_len);
    out.extend_from_slice(&nfkc_e2_lo);
    out.extend_from_slice(&nfkc_e2_len);
    out.extend_from_slice(&nfkc_f0_lo);
    out.extend_from_slice(&nfkc_f0_len);
    assert_eq!(out.len(), 3904);
    for &m in &nfkc_hot_bits {
        out.extend_from_slice(&m.to_le_bytes());
    }
    for &m in &nfkc_2b_masks {
        out.extend_from_slice(&m.to_le_bytes());
    }
    assert_eq!(out.len(), 5184);
    // NFKD filter + masks [5184..8576]
    out.extend_from_slice(&nfkd_hot_lead);
    out.extend_from_slice(&nfkd_g);
    out.extend_from_slice(&nfkd_v);
    out.extend_from_slice(&nfkd_lo);
    out.extend_from_slice(&nfkd_len);
    out.extend_from_slice(&nfkd_2b_lo_len);
    out.extend_from_slice(&nfkd_e2_lo);
    out.extend_from_slice(&nfkd_e2_len);
    out.extend_from_slice(&nfkd_f0_lo);
    out.extend_from_slice(&nfkd_f0_len);
    assert_eq!(out.len(), 6016);
    for &m in &nfkd_hot_bits {
        out.extend_from_slice(&m.to_le_bytes());
    }
    for &m in &nfkd_decomp_bits {
        out.extend_from_slice(&m.to_le_bytes());
    }
    for &m in &nfkd_2b_masks {
        out.extend_from_slice(&m.to_le_bytes());
    }
    for &m in &nfkd_2b_decomp {
        out.extend_from_slice(&m.to_le_bytes());
    }
    assert_eq!(out.len(), 8576);
    // meta [8576..9088]
    for i in 0..256 {
        let (c, f) = meta.get(i).copied().unwrap_or((0, 0));
        out.push(c);
        out.push(f);
    }
    assert_eq!(out.len(), 9088);
    // header [9088..9104]
    out.extend_from_slice(&(prop_blocks as u32).to_le_bytes());
    out.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    out.extend_from_slice(&(decomp_pool.len() as u32).to_le_bytes());
    out.extend_from_slice(&(compat_pool.len() as u32).to_le_bytes());
    assert_eq!(out.len(), 9104);

    for &e in &decomp_ht {
        out.extend_from_slice(&e.to_le_bytes());
    }
    for &e in &comp_ht {
        out.extend_from_slice(&e.to_le_bytes());
    }
    for &e in &compat_ht {
        out.extend_from_slice(&e.to_le_bytes());
    }
    for &c in &decomp_pool {
        out.extend_from_slice(&c.to_le_bytes());
    }
    for &c in &compat_pool {
        out.extend_from_slice(&c.to_le_bytes());
    }
    for &idx in &block_idx {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    for row in &rows {
        out.extend_from_slice(row);
    }

    fs::write("src/tables.bin", &out).expect("write src/tables.bin");
    println!(
        "Wrote src/tables.bin: {} bytes ({:.1} KiB)",
        out.len(),
        out.len() as f64 / 1024.0
    );
}
