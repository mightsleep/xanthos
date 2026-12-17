//! AVX-512 64-byte Stage-1/Stage-2 calm filters, safe-mark refiners, and sticky script loops.

use core::arch::x86_64::*;

use crate::tables::*;

#[derive(Copy, Clone)]
pub(super) struct Stage2Vecs {
    hot: __m512i,
    pub(super) g: __m512i,
    v_lo: __m512i,
    v_hi: __m512i,
    lo_lo: __m512i,
    lo_hi: __m512i,
    len_lo: __m512i,
    len_hi: __m512i,
}

impl Stage2Vecs {
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
    pub(super) fn load<const NFD: bool, const COMPAT: bool>() -> Self {
        let (hot_bits, off_g, off_v, off_lo, off_len) = match (NFD, COMPAT) {
            (false, false) => (HOT_BITS_NFC, OFF_G, OFF_V, OFF_LO, OFF_LEN),
            (true, false) => (HOT_BITS_NFD, OFF_NFD_G, OFF_NFD_V, OFF_NFD_LO, OFF_NFD_LEN),
            (false, true) => (HOT_BITS_NFKC, OFF_NFKC_G, OFF_NFKC_V, OFF_NFKC_LO, OFF_NFKC_LEN),
            (true, true) => (HOT_BITS_NFKD, OFF_NFKD_G, OFF_NFKD_V, OFF_NFKD_LO, OFF_NFKD_LEN),
        };
        // SAFETY: `DATA` is 64-byte aligned and offsets are within `BIN_LEN`.
        unsafe {
            let p = DATA.0.as_ptr();
            Self {
                hot: _mm512_set1_epi64(hot_bits as i64),
                g: _mm512_load_si512(p.add(off_g).cast()),
                v_lo: _mm512_load_si512(p.add(off_v).cast()),
                v_hi: _mm512_load_si512(p.add(off_v + 64).cast()),
                lo_lo: _mm512_load_si512(p.add(off_lo).cast()),
                lo_hi: _mm512_load_si512(p.add(off_lo + 64).cast()),
                len_lo: _mm512_load_si512(p.add(off_len).cast()),
                len_hi: _mm512_load_si512(p.add(off_len + 64).cast()),
            }
        }
    }
}

#[derive(Copy, Clone)]
pub(super) struct Stage2Hit {
    pub(super) raw: u64,
    pub(super) table: u64,
    pub(super) two_b: u64,
    long: u64,
    v0: __m512i,
    v1: __m512i,
    v2: __m512i,
}

impl Stage2Hit {
    #[inline(always)]
    fn empty(v0: __m512i) -> Self {
        Self {
            raw: 0,
            table: 0,
            two_b: 0,
            long: 0,
            v0,
            v1: v0,
            v2: v0,
        }
    }
}

#[derive(Copy, Clone)]
struct BitTest512 {
    next: __m512i,
}

impl BitTest512 {
    #[inline(always)]
    fn from_next(next: __m512i) -> Self {
        Self { next }
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bitalg")]
    fn test(self, lane_mask: u64, bits: u64) -> u64 {
        _mm512_mask_bitshuffle_epi64_mask(lane_mask, _mm512_set1_epi64(bits as i64), self.next)
    }

    /// Refines up to 3 distinct active keys in `rem` against `off_hot` (and optional `off_decomp`
    /// for pure-mark detection), returning `(false_positives, pure_marks)`.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bitalg")]
    fn refine_keys(
        self,
        mut rem: u64,
        key_vec: __m512i,
        off_hot: usize,
        off_decomp: Option<usize>,
        mut key_at: impl FnMut(usize) -> (u8, usize),
    ) -> (u64, u64) {
        let mut fp = 0u64;
        let mut pure = 0u64;
        for _ in 0..3 {
            let tz = rem.trailing_zeros() as usize;
            let (k_byte, idx) = key_at(tz);
            let ms = _mm512_mask_cmpeq_epi8_mask(rem, key_vec, _mm512_set1_epi8(k_byte as i8));
            let hot_s = self.test(ms, read_u64(off_hot + idx * 8));
            fp |= ms & !hot_s;
            if let Some(off_d) = off_decomp
                && hot_s != 0
            {
                let decomp_s = self.test(hot_s, read_u64(off_d + idx * 8));
                pure |= hot_s & !decomp_s;
            }
            rem ^= ms;
            if rem == 0 {
                break;
            }
        }
        (fp, pure)
    }
}

#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
fn hangul_syl_mask(v0: __m512i, v1: __m512i) -> u64 {
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    _mm512_cmple_epu8_mask(_mm512_sub_epi8(v0, b(0xEB)), b(1))
        | _mm512_mask_cmpge_epu8_mask(_mm512_cmpeq_epi8_mask(v0, b(0xEA)), v1, b(0xB0))
        | _mm512_mask_cmple_epu8_mask(_mm512_cmpeq_epi8_mask(v0, b(0xED)), v1, b(0x9E))
}

/// Strips calm interval false positives on `E0 A7` (Bengali), `E0 B7` (Sinhala), and `E1 80`
/// (Myanmar) in SIMD before `prev_adj`/`next_adj` lookaround runs.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
fn strip_e0_e1_nfc_fp(mut raw: u64, long: u64, v0: __m512i, v1: __m512i, v2: __m512i) -> u64 {
    let hit_l = raw & long;
    if hit_l == 0 {
        return raw;
    }
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let e0 = _mm512_mask_cmpeq_epi8_mask(hit_l, v0, b(0xE0));
    if e0 != 0 {
        let b7 = _mm512_mask_cmpeq_epi8_mask(e0, v1, b(0xB7));
        if b7 != 0 {
            let keep = _mm512_mask_cmpeq_epi8_mask(b7, v2, b(0x8A))
                | _mm512_mask_cmpeq_epi8_mask(b7, v2, b(0x8F))
                | _mm512_mask_cmpeq_epi8_mask(b7, v2, b(0x9F));
            raw &= !(b7 & !keep);
        }
        let a7 = _mm512_mask_cmpeq_epi8_mask(e0, v1, b(0xA7));
        if a7 != 0 {
            let keep = _mm512_mask_cmpeq_epi8_mask(a7, v2, b(0x8D))
                | _mm512_mask_cmpeq_epi8_mask(a7, v2, b(0x97))
                | _mm512_mask_cmpeq_epi8_mask(a7, v2, b(0x9C))
                | _mm512_mask_cmpeq_epi8_mask(a7, v2, b(0x9D))
                | _mm512_mask_cmpeq_epi8_mask(a7, v2, b(0x9F))
                | _mm512_mask_cmpeq_epi8_mask(a7, v2, b(0xBE));
            raw &= !(a7 & !keep);
        }
    }
    let e1 = _mm512_mask_cmpeq_epi8_mask(hit_l, v0, b(0xE1));
    if e1 != 0 {
        let m80 = _mm512_mask_cmpeq_epi8_mask(e1, v1, b(0x80));
        if m80 != 0 {
            let keep = _mm512_mask_cmpeq_epi8_mask(m80, v2, b(0xAE))
                | _mm512_mask_cmpeq_epi8_mask(m80, v2, b(0xB7))
                | _mm512_mask_cmple_epu8_mask(m80, _mm512_sub_epi8(v2, b(0xB9)), b(1));
            raw &= !(m80 & !keep);
        }
    }
    raw
}

/// Strips calm Thai/Lao vowels (`E0 {B8,BA} B4..B7`, `E0 BB 8C..9B`), Bengali/Sinhala/Myanmar
/// interval false positives, and CJK punctuation (`E3 80 81..A9`) from compat Stage-2 hits in SIMD.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
fn strip_thai_cjk_compat<const NFD: bool>(mut table_hit: u64, v0: __m512i, v1: __m512i, v2: __m512i) -> u64 {
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let e0 = _mm512_mask_cmpeq_epi8_mask(table_hit, v0, b(0xE0));
    if e0 != 0 {
        let tl_ev = _mm512_mask_cmpeq_epi8_mask(e0, _mm512_and_si512(v1, b(0xFD)), b(0xB8));
        if tl_ev != 0 {
            table_hit &= !_mm512_mask_cmple_epu8_mask(tl_ev, _mm512_sub_epi8(v2, b(0xB4)), b(3));
        }
        let lo_bb = _mm512_mask_cmpeq_epi8_mask(e0, v1, b(0xBB));
        if lo_bb != 0 {
            table_hit &= !_mm512_mask_cmple_epu8_mask(lo_bb, _mm512_sub_epi8(v2, b(0x8C)), b(0x0F));
        }
    }
    let e3_80 = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(table_hit, v0, b(0xE3)), v1, b(0x80));
    if e3_80 != 0 {
        table_hit &= !_mm512_mask_cmple_epu8_mask(e3_80, _mm512_sub_epi8(v2, b(0x81)), b(0x28));
    }
    if !NFD {
        table_hit = strip_e0_e1_nfc_fp(table_hit, table_hit, v0, v1, v2);
    }
    table_hit
}

/// Branchless Stage-2 128-slot `(lead, mid)` interval check for a single 64-byte NFC chunk.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn stage2_nfc_64(v0: __m512i, p: *const u8, e0: __m512i, tbl: &Stage2Vecs) -> Stage2Hit {
    // SAFETY: caller guarantees `p + 66 <= bytes.as_ptr() + bytes.len()`.
    let v1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
    let v2 = unsafe { _mm512_loadu_si512(p.add(2).cast()) };
    stage2_nfc_vecs(v0, v1, v2, e0, tbl)
}

/// [`stage2_nfc_64`] on already-loaded `(v0, v1, v2)` = bytes at `+0`, `+1`, `+2`.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(super) fn stage2_nfc_vecs(v0: __m512i, v1: __m512i, v2: __m512i, e0: __m512i, tbl: &Stage2Vecs) -> Stage2Hit {
    let long = _mm512_cmpge_epu8_mask(v0, e0);
    let off = _mm512_permutexvar_epi8(v0, tbl.g);
    let slot = _mm512_mask_add_epi8(off, long, off, v1);
    let owner = _mm512_permutex2var_epi8(tbl.v_lo, slot, tbl.v_hi);
    let lo = _mm512_permutex2var_epi8(tbl.lo_lo, slot, tbl.lo_hi);
    let len = _mm512_permutex2var_epi8(tbl.len_lo, slot, tbl.len_hi);
    let matched = _mm512_cmpeq_epi8_mask(owner, v0);
    let next = _mm512_mask_mov_epi8(v1, long, v2);
    let mut raw = _mm512_mask_cmple_epu8_mask(matched, _mm512_sub_epi8(next, lo), len);
    if (raw & long) != 0 {
        raw = strip_e0_e1_nfc_fp(raw, long, v0, v1, v2);
    }
    Stage2Hit {
        raw,
        table: 0,
        two_b: 0,
        long,
        v0,
        v1,
        v2,
    }
}

/// Stage-2 NFD check for a single 64-byte chunk: 128-slot table + Hangul range.
/// Splits `long == 0` (2-byte scripts like `ar`, `ru`, `latin1` skip `v2`, `mask_add`,
/// `mask_mov`, and Hangul checks) from `long != 0`.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn stage2_nfd_64(v0: __m512i, p: *const u8, e0: __m512i, tbl: &Stage2Vecs) -> Stage2Hit {
    // SAFETY: caller guarantees `p + 66 <= bytes.as_ptr() + bytes.len()`.
    let v1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
    stage2_nfd_vecs(v0, v1, e0, tbl, || unsafe { _mm512_loadu_si512(p.add(2).cast()) })
}

/// [`stage2_nfd_64`] on already-loaded `(v0, v1)` = bytes at `+0`, `+1`; `load_v2` supplies the
/// bytes at `+2` and runs only when a 3/4-byte lead is present.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(super) fn stage2_nfd_vecs(
    v0: __m512i,
    v1: __m512i,
    e0: __m512i,
    tbl: &Stage2Vecs,
    load_v2: impl FnOnce() -> __m512i,
) -> Stage2Hit {
    let long = _mm512_cmpge_epu8_mask(v0, e0);
    let off = _mm512_permutexvar_epi8(v0, tbl.g);
    if long == 0 {
        let owner = _mm512_permutex2var_epi8(tbl.v_lo, off, tbl.v_hi);
        let lo = _mm512_permutex2var_epi8(tbl.lo_lo, off, tbl.lo_hi);
        let len = _mm512_permutex2var_epi8(tbl.len_lo, off, tbl.len_hi);
        let matched = _mm512_cmpeq_epi8_mask(owner, v0);
        let table = _mm512_mask_cmple_epu8_mask(matched, _mm512_sub_epi8(v1, lo), len);
        return Stage2Hit {
            raw: table,
            table,
            two_b: 0,
            long: 0,
            v0,
            v1,
            v2: v0,
        };
    }
    let v2 = load_v2();
    let slot = _mm512_mask_add_epi8(off, long, off, v1);
    let owner = _mm512_permutex2var_epi8(tbl.v_lo, slot, tbl.v_hi);
    let lo = _mm512_permutex2var_epi8(tbl.lo_lo, slot, tbl.lo_hi);
    let len = _mm512_permutex2var_epi8(tbl.len_lo, slot, tbl.len_hi);
    let matched = _mm512_cmpeq_epi8_mask(owner, v0);
    let next = _mm512_mask_mov_epi8(v1, long, v2);
    let table = _mm512_mask_cmple_epu8_mask(matched, _mm512_sub_epi8(next, lo), len);
    let hangul = hangul_syl_mask(v0, v1);
    Stage2Hit {
        raw: table | hangul,
        table,
        two_b: 0,
        long,
        v0,
        v1,
        v2,
    }
}

/// Exact 2-byte UTF-8 (`C0..DF`) membership test against a 64B-aligned 256-byte bit table
/// (`[u64; 32]`: `C0..CF` in `[0..128]`, `D0..DF` in `[128..256]`) using at most 2× `vpermt2b`.
/// Zero false positives across all 2,048 two-byte code points (`U+0080..=U+07FF`).
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn exact_2b_bits(two_b: u64, v0: __m512i, v1: __m512i, off: usize) -> u64 {
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let hi16 = _mm512_mask_test_epi8_mask(two_b, v0, b(0x10));
    let lo16 = two_b ^ hi16;
    // `vpermt2b` ignores bit 7 of each index byte, so `ternarylogic::<0xCA>(0x78, v0 << 3, v1 >> 3)`
    // computes `((v0 & 0x0F) << 3) | ((v1 >> 3) & 0x07)` in a single instruction.
    let idx = _mm512_ternarylogic_epi32::<0xCA>(b(0x78), _mm512_slli_epi16::<3>(v0), _mm512_srli_epi16::<3>(v1));
    let x = 0x8040_2010_0804_0201u64 as i64;
    let bit_lut = _mm512_setr_epi64(x, 0, x, 0, x, 0, x, 0);
    let bmsk = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(v1, b(7)));
    // SAFETY: `off` is 64-byte aligned and `off + 256 <= BIN_LEN` (const-asserted in `tables.rs`).
    let ptr = unsafe { DATA.0.as_ptr().add(off) };
    let mut out = 0u64;
    if lo16 != 0 {
        let t0 = unsafe { _mm512_load_si512(ptr.cast()) };
        let t1 = unsafe { _mm512_load_si512(ptr.add(64).cast()) };
        let bval = _mm512_permutex2var_epi8(t0, idx, t1);
        out |= _mm512_mask_test_epi8_mask(lo16, bval, bmsk);
    }
    if hi16 != 0 {
        let t2 = unsafe { _mm512_load_si512(ptr.add(128).cast()) };
        let t3 = unsafe { _mm512_load_si512(ptr.add(192).cast()) };
        let bval = _mm512_permutex2var_epi8(t2, idx, t3);
        out |= _mm512_mask_test_epi8_mask(hi16, bval, bmsk);
    }
    out
}

/// Stage-2 NFKC (`NFD = false`) / NFKD (`NFD = true`) check for a single 64-byte chunk:
/// evaluates all 2-byte leads (`C0..DF`) with zero false positives via `vpermt2b`, skipping `v2`
/// and the 128-slot table completely on 2-byte scripts.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn stage2_compat_64<const NFD: bool>(
    v0: __m512i,
    p: *const u8,
    c0: __m512i,
    e0: __m512i,
    tbl: &Stage2Vecs,
) -> Stage2Hit {
    // SAFETY: caller guarantees `p + 66 <= bytes.as_ptr() + bytes.len()`.
    let v1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
    stage2_compat_vecs::<NFD>(v0, v1, c0, e0, tbl, || unsafe { _mm512_loadu_si512(p.add(2).cast()) })
}

/// [`stage2_compat_64`] on caller-supplied `(v0, v1)` and a lazy `v2` (loaded only when a 3/4-byte
/// lead is present), so both the streaming loop and the masked short path share it.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
pub(super) fn stage2_compat_vecs<const NFD: bool>(
    v0: __m512i,
    v1: __m512i,
    c0: __m512i,
    e0: __m512i,
    tbl: &Stage2Vecs,
    load_v2: impl FnOnce() -> __m512i,
) -> Stage2Hit {
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let off_e2_lo = if NFD { OFF_NFKD_E2_LO } else { OFF_NFKC_E2_LO };
    let off_e2_len = if NFD { OFF_NFKD_E2_LEN } else { OFF_NFKC_E2_LEN };
    let off_f0_lo = if NFD { OFF_NFKD_F0_LO } else { OFF_NFKC_F0_LO };
    let off_f0_len = if NFD { OFF_NFKD_F0_LEN } else { OFF_NFKC_F0_LEN };
    let off_2b_hot = if NFD {
        OFF_NFKD_2B_HOT_BITS
    } else {
        OFF_NFKC_2B_HOT_BITS
    };

    let long = _mm512_cmpge_epu8_mask(v0, e0);
    let two_b = _mm512_cmpge_epu8_mask(v0, c0) & !long;

    let mut v2 = v0;
    let mut table_hit = 0u64;
    let mut extra = 0u64;

    if long != 0 {
        v2 = load_v2();
        let m_e2 = _mm512_mask_cmpeq_epi8_mask(long, v0, b(0xE2));
        let m_ef = _mm512_mask_cmpeq_epi8_mask(long, v0, b(0xEF));
        let m_f0 = _mm512_mask_cmpeq_epi8_mask(long, v0, b(0xF0));
        let special = m_e2 | m_ef | m_f0;
        if (long ^ special) != 0 {
            let off = _mm512_permutexvar_epi8(v0, tbl.g);
            let slot = _mm512_add_epi8(off, v1);
            let owner = _mm512_permutex2var_epi8(tbl.v_lo, slot, tbl.v_hi);
            let lo = _mm512_permutex2var_epi8(tbl.lo_lo, slot, tbl.lo_hi);
            let len = _mm512_permutex2var_epi8(tbl.len_lo, slot, tbl.len_hi);
            let matched = _mm512_cmpeq_epi8_mask(owner, v0);
            table_hit = _mm512_mask_cmple_epu8_mask(matched, _mm512_sub_epi8(v2, lo), len);
            if table_hit != 0 {
                table_hit = strip_thai_cjk_compat::<NFD>(table_hit, v0, v1, v2);
            }
            if NFD {
                extra |= hangul_syl_mask(v0, v1);
            }
        }
        if special != 0 {
            if m_e2 != 0 {
                let e2_80 = _mm512_mask_cmpeq_epi8_mask(m_e2, v1, b(0x80));
                if e2_80 != 0 {
                    extra |= BitTest512::from_next(v2).test(e2_80, NFKC_E2_80_BITS);
                }
                let e2_other = m_e2 ^ e2_80;
                if e2_other != 0 {
                    let e2_lo = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(off_e2_lo).cast()) };
                    let e2_len = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(off_e2_len).cast()) };
                    extra |= _mm512_mask_cmple_epu8_mask(
                        e2_other,
                        _mm512_sub_epi8(v2, _mm512_permutexvar_epi8(v1, e2_lo)),
                        _mm512_permutexvar_epi8(v1, e2_len),
                    );
                }
            }
            if m_ef != 0 {
                let ge_a4 = _mm512_mask_cmpge_epu8_mask(m_ef, v1, b(0xA4));
                let vs = _mm512_mask_cmplt_epu8_mask(_mm512_mask_cmpeq_epi8_mask(ge_a4, v1, b(0xB8)), v2, b(0x90));
                extra |= ge_a4 & !vs;
            }
            if m_f0 != 0 {
                let f0_9f = _mm512_mask_cmpeq_epi8_mask(m_f0, v1, b(0x9F));
                extra |= _mm512_mask_cmple_epu8_mask(f0_9f, _mm512_sub_epi8(v2, b(0x84)), b(5))
                    | _mm512_mask_cmpeq_epi8_mask(f0_9f, v2, b(0xAF));
                let f0_other = m_f0 ^ f0_9f;
                if f0_other != 0 {
                    let f0_lo = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(off_f0_lo).cast()) };
                    let f0_len = unsafe { _mm512_load_si512(DATA.0.as_ptr().add(off_f0_len).cast()) };
                    extra |= _mm512_mask_cmple_epu8_mask(
                        f0_other,
                        _mm512_sub_epi8(v2, _mm512_permutexvar_epi8(v1, f0_lo)),
                        _mm512_permutexvar_epi8(v1, f0_len),
                    );
                }
            }
        }
    }

    let two_b_hit = if two_b != 0 {
        exact_2b_bits(two_b, v0, v1, off_2b_hot)
    } else {
        0
    };

    Stage2Hit {
        raw: table_hit | two_b_hit | extra,
        table: table_hit,
        two_b: two_b_hit,
        long,
        v0,
        v1,
        v2,
    }
}

#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn stage2_eval<const NFD: bool, const COMPAT: bool>(
    v0: __m512i,
    p: *const u8,
    c0: __m512i,
    e0: __m512i,
    tbl: &Stage2Vecs,
) -> Stage2Hit {
    match (NFD, COMPAT) {
        (false, false) => stage2_nfc_64(v0, p, e0, tbl),
        (true, false) => stage2_nfd_64(v0, p, e0, tbl),
        (_, true) => stage2_compat_64::<NFD>(v0, p, c0, e0, tbl),
    }
}

/// SIMD fast-clear for already-NFC `E0` & `E1` marks:
/// - All 9 Indic viramas (`E0 {A5,A7,A9,AB,AD,AF,B1,B3,B5} 8D`)
/// - 4 Indic `ā` vowel signs (`E0 {A6,AC,AE,B4} BE`)
/// - All 7 Indic nuktas (`E0 {A4,A6,A8,AA,AC,B0,B2} BC`) + Malayalam `E0 B4 {BB,BC}`
/// - Sinhala (`E0 B7 {8A,8F,9F}`)
/// - Thai (`E0 B8/B9`) & Lao (`E0 BA/BB`) isolated + 2-mark clusters
/// - Khmer COENG (`E1 9F 92`) & Myanmar (`E1 80 {B7,B9,BA}`) isolated + 2-mark clusters.
///
/// Reuses already-loaded `(v0, v1, v2)` and exits early as soon as active hits clear so each
/// script only pays for its own check.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn filter_safe_e0_hits(ptr: *const u8, base: usize, h: &Stage2Hit, hit: u64, prev_raw: u64, next_raw: u64) -> u64 {
    if base < 3 {
        return hit;
    }
    // SAFETY: `base >= 3` and `base + 64 <= bytes.len()`.
    filter_safe_e0_hits_with(h, hit, prev_raw, next_raw, || unsafe {
        let p = ptr.add(base);
        (
            _mm512_loadu_si512(p.sub(3).cast()),
            _mm512_loadu_si512(p.sub(2).cast()),
            _mm512_loadu_si512(p.sub(1).cast()),
        )
    })
}

/// [`filter_safe_e0_hits`] with the lookbehind (bytes at `-3`, `-2`, `-1`) supplied by `load_prev`,
/// which runs only when an `E0` or `E1` hit exists. A lookbehind lane of `0` reads as ASCII, which
/// is what the start of a string needs: a lone mark there has nothing to compose or reorder with.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(super) fn filter_safe_e0_hits_with(
    h: &Stage2Hit,
    hit: u64,
    prev_raw: u64,
    next_raw: u64,
    load_prev: impl FnOnce() -> (__m512i, __m512i, __m512i),
) -> u64 {
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let e0_hit = _mm512_mask_cmpeq_epi8_mask(hit, h.v0, b(0xE0));
    let e1_hit = _mm512_mask_cmpeq_epi8_mask(hit, h.v0, b(0xE1));
    if (e0_hit | e1_hit) == 0 {
        return hit;
    }

    let (pm3, pm2, pm1) = load_prev();

    let prev_adj = (hit << 2) | (hit << 3) | (hit << 4) | (prev_raw >> 62) | (prev_raw >> 61) | (prev_raw >> 60);
    let next_adj = (hit >> 3) | (next_raw << 61);
    let mut rem_all = hit;

    if e0_hit != 0 {
        let start_ok = e0_hit & !prev_adj;
        let iso = start_ok & !next_adj;
        let prev_ascii = _mm512_mask_cmplt_epu8_mask(start_ok, pm1, b(0x80));
        let prev_e0 = _mm512_mask_cmpeq_epi8_mask(start_ok, pm3, b(0xE0));
        let mut rem_e0 = e0_hit;

        // 1. All 9 Indic viramas `E0 {A5,A7,A9,AB,AD,AF,B1,B3,B5} 8D` (`ccc=9, qc=Yes, !decomp`).
        let ind_v = _mm512_mask_test_epi8_mask(
            _mm512_mask_cmple_epu8_mask(
                _mm512_mask_cmpeq_epi8_mask(iso, h.v2, b(0x8D)),
                _mm512_sub_epi8(h.v1, b(0xA5)),
                b(0x10),
            ),
            h.v1,
            b(1),
        );
        if ind_v != 0 {
            let same_even = _mm512_mask_cmpeq_epi8_mask(prev_e0 & ind_v, pm2, _mm512_sub_epi8(h.v1, b(1)));
            let pa4 = _mm512_mask_cmpeq_epi8_mask(same_even, pm2, b(0xA4));
            let pae = _mm512_mask_cmpeq_epi8_mask(same_even, pm2, b(0xAE));
            let bad_d = if (pa4 | pae) != 0 {
                _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xA9))
                    | _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xB1))
                    | _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xB4))
                    | _mm512_mask_cmpeq_epi8_mask(pae, pm1, b(0x94))
            } else {
                0
            };
            rem_e0 &= !(ind_v & (prev_ascii | (same_even & !bad_d)));
        }

        // 2. 4 Indic `ā` vowel signs `E0 {A6,AC,AE,B4} BE` (`ccc=0, QC_MAYBE`).
        if rem_e0 != 0 {
            let v2_be = _mm512_mask_cmpeq_epi8_mask(iso & rem_e0, h.v2, b(0xBE));
            if v2_be != 0 {
                let ind_aa = _mm512_mask_cmpeq_epi8_mask(v2_be, h.v1, b(0xA6))
                    | _mm512_mask_cmpeq_epi8_mask(v2_be, h.v1, b(0xAC))
                    | _mm512_mask_cmpeq_epi8_mask(v2_be, h.v1, b(0xAE))
                    | _mm512_mask_cmpeq_epi8_mask(v2_be, h.v1, b(0xB4));
                if ind_aa != 0 {
                    let same_even = _mm512_mask_cmpeq_epi8_mask(prev_e0 & ind_aa, pm2, h.v1);
                    let pae = _mm512_mask_cmpeq_epi8_mask(same_even, pm2, b(0xAE));
                    let bad_ta = if pae != 0 {
                        _mm512_mask_cmpeq_epi8_mask(pae, pm1, b(0x92)) | _mm512_mask_cmpeq_epi8_mask(pae, pm1, b(0x94))
                    } else {
                        0
                    };
                    rem_e0 &= !(ind_aa & (prev_ascii | (same_even & !bad_ta)));
                }
            }
        }

        // 3. All 7 Indic nuktas (`E0 {A4..B2} BC`) + Malayalam `E0 B4 {BB,BC}`.
        if rem_e0 != 0 {
            let even_ind = _mm512_mask_cmple_epu8_mask(iso & rem_e0, _mm512_sub_epi8(h.v1, b(0xA4)), b(0x10))
                & !_mm512_mask_test_epi8_mask(iso & rem_e0, h.v1, b(1));
            let ind_nk = _mm512_mask_cmpeq_epi8_mask(even_ind, h.v2, b(0xBC))
                | _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(even_ind, h.v1, b(0xB4)), h.v2, b(0xBB));
            if ind_nk != 0 {
                let same_even = _mm512_mask_cmpeq_epi8_mask(prev_e0 & ind_nk, pm2, h.v1);
                let pa4 = _mm512_mask_cmpeq_epi8_mask(same_even, pm2, b(0xA4));
                let bad_hi = if pa4 != 0 {
                    _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xA8))
                        | _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xA9))
                        | _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xB0))
                        | _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xB1))
                        | _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xB3))
                        | _mm512_mask_cmpeq_epi8_mask(pa4, pm1, b(0xB4))
                } else {
                    0
                };
                rem_e0 &= !(ind_nk & (prev_ascii | (same_even & !bad_hi)));
            }
        }

        // 3b. Bengali 2-mark clusters `E0 A6 BC` (nukta, ccc=7, f=0) + `E0 A6 BE` (`ā`, ccc=0) or `E0 A7 8D` (virama, ccc=9)
        //     after any calm `E0 A6` consonant (all have `pid == 0`) or ASCII (e.g. `য়া`, `ড়া`, `য়্`).
        if rem_e0 != 0 {
            let bn_nk = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(rem_e0, h.v1, b(0xA6)), h.v2, b(0xBC));
            if bn_nk != 0 {
                let bn_next =
                    _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(rem_e0, h.v1, b(0xA6)), h.v2, b(0xBE))
                        | _mm512_mask_cmpeq_epi8_mask(
                            _mm512_mask_cmpeq_epi8_mask(rem_e0, h.v1, b(0xA7)),
                            h.v2,
                            b(0x8D),
                        );
                let prev_a6 = prev_ascii | _mm512_mask_cmpeq_epi8_mask(prev_e0 & bn_nk, pm2, b(0xA6));
                let pair = bn_nk & start_ok & prev_a6 & (bn_next >> 3) & !(hit >> 6) & 0x03FF_FFFF_FFFF_FFFFu64;
                rem_e0 &= !(pair | (pair << 3));
            }
        }

        // 4. Sinhala `E0 B7 {8A,8F,9F}` after inert `E0 B6 xx` or ASCII.
        if rem_e0 != 0 {
            let b7 = _mm512_mask_cmpeq_epi8_mask(iso & rem_e0, h.v1, b(0xB7));
            if b7 != 0 {
                let si_m = _mm512_mask_cmpeq_epi8_mask(b7, h.v2, b(0x8A))
                    | _mm512_mask_cmpeq_epi8_mask(b7, h.v2, b(0x8F))
                    | _mm512_mask_cmpeq_epi8_mask(b7, h.v2, b(0x9F));
                if si_m != 0 {
                    let prev_b6 = _mm512_mask_cmpeq_epi8_mask(prev_e0 & si_m, pm2, b(0xB6));
                    rem_e0 &= !(si_m & (prev_ascii | prev_b6));
                }
            }
        }

        // 5. Thai (`E0 B8/B9`) & Lao (`E0 BA/BB`): isolated marks and ordered 2-mark clusters.
        if rem_e0 != 0 {
            let v1_m = _mm512_and_si512(h.v1, b(0xFD));
            let tl_lo = _mm512_mask_cmple_epu8_mask(
                _mm512_mask_cmpeq_epi8_mask(rem_e0, v1_m, b(0xB8)),
                _mm512_sub_epi8(h.v2, b(0xB8)),
                b(2),
            );
            let tl_hi = _mm512_mask_cmple_epu8_mask(
                _mm512_mask_cmpeq_epi8_mask(rem_e0, v1_m, b(0xB9)),
                _mm512_sub_epi8(h.v2, b(0x88)),
                b(3),
            );
            if (tl_lo | tl_hi) != 0 {
                let prev_tl = prev_ascii
                    | _mm512_mask_cmpeq_epi8_mask(
                        prev_e0,
                        _mm512_and_si512(pm2, b(0xFE)),
                        _mm512_and_si512(h.v1, b(0xFE)),
                    );
                let mut ok_tl = (tl_lo | tl_hi) & iso & prev_tl;
                let is_lao = _mm512_mask_test_epi8_mask(tl_lo | tl_hi, h.v1, b(2));
                let th_pair = (tl_lo & !is_lao)
                    & start_ok
                    & prev_tl
                    & ((tl_hi & !is_lao) >> 3)
                    & !(hit >> 6)
                    & 0x03FF_FFFF_FFFF_FFFFu64;
                let lo_pair = (tl_lo & is_lao)
                    & start_ok
                    & prev_tl
                    & ((tl_hi & is_lao) >> 3)
                    & !(hit >> 6)
                    & 0x03FF_FFFF_FFFF_FFFFu64;
                let pair = th_pair | lo_pair;
                ok_tl |= pair | (pair << 3);
                rem_e0 &= !ok_tl;
            }
        }

        rem_all = (rem_all & !e0_hit) | rem_e0;
    }

    if e1_hit != 0 {
        let start_ok = e1_hit & !prev_adj;
        let iso = start_ok & !next_adj;
        let prev_ascii = _mm512_mask_cmplt_epu8_mask(start_ok, pm1, b(0x80));
        let prev_e1 = _mm512_mask_cmpeq_epi8_mask(start_ok, pm3, b(0xE1));
        let mut rem_e1 = e1_hit;

        // 6. Khmer COENG `E1 9F 92` (`ccc=9, qc=Yes`) after inert `E1 {9E,9F}` or ASCII.
        let km = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(iso, h.v1, b(0x9F)), h.v2, b(0x92));
        if km != 0 {
            let prev_km = _mm512_mask_cmpeq_epi8_mask(prev_e1 & km, _mm512_and_si512(pm2, b(0xFE)), b(0x9E));
            rem_e1 &= !(km & (prev_ascii | prev_km));
        }

        // 7. Myanmar `E1 80 {B7,B9,BA}` (`ccc=7/9, qc=Yes`): isolated + ordered 2-mark clusters.
        if rem_e1 != 0 {
            let m80 = _mm512_mask_cmpeq_epi8_mask(rem_e1, h.v1, b(0x80));
            let my_lo = _mm512_mask_cmpeq_epi8_mask(m80, h.v2, b(0xB7));
            let my_hi = _mm512_mask_cmple_epu8_mask(m80, _mm512_sub_epi8(h.v2, b(0xB9)), b(1));
            let my_any = my_lo | my_hi;
            if my_any != 0 {
                let p80 = _mm512_mask_cmpeq_epi8_mask(prev_e1 & my_any, pm2, b(0x80));
                let p81 = _mm512_mask_cmpeq_epi8_mask(prev_e1 & my_any, pm2, b(0x81));
                let prev_my = prev_ascii | (p80 & !_mm512_mask_cmpeq_epi8_mask(p80, pm1, b(0xA6))) | p81;
                let mut ok_my = my_any & iso & prev_my;
                let pair = my_any & start_ok & prev_my & (my_hi >> 3) & !(hit >> 6) & 0x03FF_FFFF_FFFF_FFFFu64;
                ok_my |= pair | (pair << 3);
                rem_e1 &= !ok_my;
            }
        }

        rem_all = (rem_all & !e1_hit) | rem_e1;
    }

    rem_all
}

/// Exact SIMD NFD (`COMPAT = false`) / NFKD (`COMPAT = true`) hit refiner & isolated-mark filter:
/// 1. Refines active table slots (and 2-byte leads for NFKD) against exact 64-bit `hot`/`decomp`
///    bitmasks, eliminating 100% of interval false positives.
/// 2. Identifies pure `!has_decomp` marks (`ccc > 0`) and clears isolated marks (with ASCII
///    lookbehind) as well as 2-mark Thai clusters `(0E38..0E3A)+(0E48..0E4B)`.
///
/// Returns `(remaining_hit_for_scalar, exact_real_hit_for_prev_real)`.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn filter_safe_nfd_like_hits<const COMPAT: bool>(
    ptr: *const u8,
    base: usize,
    g_vec: __m512i,
    h: &Stage2Hit,
    prev_real: u64,
    next_raw: u64,
) -> (u64, u64) {
    filter_safe_nfd_like_hits_with::<COMPAT>(ptr, base, g_vec, h, prev_real, next_raw, || {
        // SAFETY: `base >= 1` and `base + 63 <= bytes.len()`.
        (base >= 1).then(|| unsafe { _mm512_loadu_si512(ptr.add(base - 1).cast()) })
    })
}

/// Inline 3-byte table refiner for NFKD (`h.table` -> `(false_positives, pure_marks)`).
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn refine_nfkd_table(p: *const u8, g_vec: __m512i, v0: __m512i, v1: __m512i, v2: __m512i, rem: u64) -> (u64, u64) {
    let slot7 = _mm512_and_si512(
        _mm512_add_epi8(_mm512_permutexvar_epi8(v0, g_vec), v1),
        _mm512_set1_epi8(0x7F),
    );
    BitTest512::from_next(v2).refine_keys(rem, slot7, OFF_NFKD_HOT_BITS, Some(OFF_NFKD_DECOMP_BITS), |tz| unsafe {
        let b0 = *p.add(tz);
        let g = *DATA.0.get_unchecked(OFF_NFKD_G + (b0 & 63) as usize);
        let s = g.wrapping_add(*p.add(tz + 1)) & 127;
        (s, s as usize)
    })
}

/// Inline 3-byte table refiner for NFKC (`rem_t` -> `false_positives`).
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn refine_nfkc_table(p: *const u8, g_vec: __m512i, v0: __m512i, v1: __m512i, v2: __m512i, rem_t: u64) -> u64 {
    let slot7 = _mm512_and_si512(
        _mm512_add_epi8(_mm512_permutexvar_epi8(v0, g_vec), v1),
        _mm512_set1_epi8(0x7F),
    );
    BitTest512::from_next(v2)
        .refine_keys(rem_t, slot7, OFF_NFKC_HOT_BITS, None, |tz| unsafe {
            let b0 = *p.add(tz);
            let g = *DATA.0.get_unchecked(OFF_NFKC_G + (b0 & 63) as usize);
            let s = g.wrapping_add(*p.add(tz + 1)) & 127;
            (s, s as usize)
        })
        .0
}

/// [`filter_safe_nfd_like_hits`] with the 1-byte lookbehind supplied by `load_pm1`, which runs only
/// when a pure mark survives refinement; `None` keeps every mark adjacent to a preceding hit. The
/// hit bytes themselves are still read through `ptr.add(base + i)`.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
pub(super) fn filter_safe_nfd_like_hits_with<const COMPAT: bool>(
    ptr: *const u8,
    base: usize,
    g_vec: __m512i,
    h: &Stage2Hit,
    prev_real: u64,
    next_raw: u64,
    load_pm1: impl FnOnce() -> Option<__m512i>,
) -> (u64, u64) {
    if (h.table | h.two_b) == 0 {
        return (h.raw, h.raw);
    }
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let mut real_hit = h.raw;
    let mut pure_mark = 0u64;

    if !COMPAT {
        let off = _mm512_permutexvar_epi8(h.v0, g_vec);
        let (slot7, next) = if h.long == 0 {
            (_mm512_and_si512(off, b(0x7F)), h.v1)
        } else {
            (
                _mm512_and_si512(_mm512_mask_add_epi8(off, h.long, off, h.v1), b(0x7F)),
                _mm512_mask_mov_epi8(h.v1, h.long, h.v2),
            )
        };
        let (fp, pm) = BitTest512::from_next(next).refine_keys(
            h.table,
            slot7,
            OFF_NFD_HOT_BITS,
            Some(OFF_NFD_DECOMP_BITS),
            |tz| unsafe {
                let b0 = *ptr.add(base + tz);
                let g = *DATA.0.get_unchecked(OFF_NFD_G + (b0 & 63) as usize);
                let s = if b0 >= 0xE0 {
                    g.wrapping_add(*ptr.add(base + tz + 1)) & 127
                } else {
                    g & 127
                };
                (s, s as usize)
            },
        );
        real_hit &= !fp;
        pure_mark |= pm;
    } else {
        if h.table != 0 {
            let (fp, pm) = refine_nfkd_table(unsafe { ptr.add(base) }, g_vec, h.v0, h.v1, h.v2, h.table);
            real_hit &= !fp;
            pure_mark |= pm;
        }
        if h.two_b != 0 {
            // `h.two_b` is already exact (0 false positives from `exact_2b_bits`); pure marks are
            // exactly the lanes in `h.two_b` whose `OFF_NFKD_2B_DECOMP_BITS` bit is 0.
            pure_mark |= h.two_b & !exact_2b_bits(h.two_b, h.v0, h.v1, OFF_NFKD_2B_DECOMP_BITS);
        }
    }

    if real_hit == 0 {
        return (0, 0);
    }
    if pure_mark == 0 {
        return (real_hit, real_hit);
    }

    let mut prev_adj =
        (real_hit << 2) | (real_hit << 3) | (real_hit << 4) | (prev_real >> 62) | (prev_real >> 61) | (prev_real >> 60);
    if let Some(pm1) = load_pm1() {
        // If `bytes[base + i - 1] < 0x80`, the preceding char is 1-byte ASCII (NFD-calm!),
        // so `i` cannot be adjacent to a preceding hit (critical for `a + 030C + i + 0301`).
        let prev_ascii = _mm512_mask_cmplt_epu8_mask(pure_mark, pm1, b(0x80));
        prev_adj &= !prev_ascii;
    }
    let next_adj_3 = (real_hit >> 3) | (next_raw << 61);
    let next_adj_2 = (real_hit >> 2) | (next_raw << 62);
    let next_adj = (next_adj_3 & h.long) | (next_adj_2 & !h.long);
    let start_ok = pure_mark & !prev_adj;
    let mut safe = start_ok & !next_adj;

    // 2-mark Thai (`E0 B8/B9`), Lao (`E0 BA/BB`), and Myanmar (`E1 80 {B7,B9,BA}`) clusters.
    let rem_pure = pure_mark & !safe;
    if rem_pure != 0 && (rem_pure & h.long) != 0 {
        let e0_rem = _mm512_mask_cmpeq_epi8_mask(rem_pure, h.v0, b(0xE0));
        if e0_rem != 0 {
            let v1_m = _mm512_and_si512(h.v1, b(0xFD));
            let tl_lo = _mm512_mask_cmple_epu8_mask(
                _mm512_mask_cmpeq_epi8_mask(e0_rem, v1_m, b(0xB8)),
                _mm512_sub_epi8(h.v2, b(0xB8)),
                b(2),
            );
            let tl_hi = _mm512_mask_cmple_epu8_mask(
                _mm512_mask_cmpeq_epi8_mask(e0_rem, v1_m, b(0xB9)),
                _mm512_sub_epi8(h.v2, b(0x88)),
                b(3),
            );
            let is_lao = _mm512_mask_test_epi8_mask(tl_lo | tl_hi, h.v1, b(2));
            let th_pair =
                (tl_lo & !is_lao) & start_ok & ((tl_hi & !is_lao) >> 3) & !(real_hit >> 6) & 0x03FF_FFFF_FFFF_FFFFu64;
            let lo_pair =
                (tl_lo & is_lao) & start_ok & ((tl_hi & is_lao) >> 3) & !(real_hit >> 6) & 0x03FF_FFFF_FFFF_FFFFu64;
            let pair = th_pair | lo_pair;
            safe |= pair | (pair << 3);
        }
        let e1_rem = _mm512_mask_cmpeq_epi8_mask(rem_pure, h.v0, b(0xE1));
        if e1_rem != 0 {
            let m80 = _mm512_mask_cmpeq_epi8_mask(e1_rem, h.v1, b(0x80));
            let my_lo = _mm512_mask_cmpeq_epi8_mask(m80, h.v2, b(0xB7));
            let my_hi = _mm512_mask_cmple_epu8_mask(m80, _mm512_sub_epi8(h.v2, b(0xB9)), b(1));
            let pair = (my_lo | my_hi) & start_ok & (my_hi >> 3) & !(real_hit >> 6) & 0x03FF_FFFF_FFFF_FFFFu64;
            safe |= pair | (pair << 3);
        }
    }

    (real_hit & !safe, real_hit)
}

/// Exact SIMD NFKC hit refiner + safe-`E0` mark filter:
/// 1. Runs `filter_safe_e0_hits` first when `(raw & long) != 0` so `hi`/`ta` clear immediately.
/// 2. Eliminates 100% of interval false positives against `nfkc_hot_bits` / `nfkc_2b_hot_bits`,
///    and re-runs `filter_safe_e0_hits` if an `E0` false positive was removed.
///
/// Returns `(remaining_hit_for_scalar, exact_real_hit_for_prev_real)`.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn filter_safe_nfkc_hits(
    ptr: *const u8,
    base: usize,
    g_vec: __m512i,
    h: &Stage2Hit,
    prev_real: u64,
    next_raw: u64,
) -> (u64, u64) {
    let p = unsafe { ptr.add(base) };
    filter_safe_nfkc_hits_with(p, g_vec, h, prev_real, next_raw, base >= 3, || unsafe {
        (
            _mm512_loadu_si512(p.sub(3).cast()),
            _mm512_loadu_si512(p.sub(2).cast()),
            _mm512_loadu_si512(p.sub(1).cast()),
        )
    })
}

/// [`filter_safe_nfkc_hits`] with the 1..=3-byte lookbehind supplied by `load_prev`, shared by
/// both the 64-byte streaming loop and [`short_is_nfkc`].
///
/// 2-byte leads (`h.two_b`) are already exact from `exact_2b_bits`, so only 3-byte table hits
/// (`rem_t`) ever need refinement (`refine_nfkc_table`).
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
pub(super) fn filter_safe_nfkc_hits_with(
    p: *const u8,
    g_vec: __m512i,
    h: &Stage2Hit,
    prev_real: u64,
    next_raw: u64,
    can_filter_e0: bool,
    load_prev: impl Fn() -> (__m512i, __m512i, __m512i),
) -> (u64, u64) {
    let mut rem = if can_filter_e0 && (h.raw & h.long) != 0 {
        let f = filter_safe_e0_hits_with(h, h.raw, prev_real, next_raw, &load_prev);
        if f == 0 {
            return (0, h.raw);
        }
        f
    } else {
        h.raw
    };

    let mut real_hit = h.raw;
    let rem_t = h.table & rem;
    if rem_t != 0 {
        let fp = refine_nfkc_table(p, g_vec, h.v0, h.v1, h.v2, rem_t);
        if fp != 0 {
            real_hit &= !fp;
            rem &= !fp;
            if rem == 0 {
                return (0, real_hit);
            }
            if can_filter_e0 && (fp & h.long) != 0 && (rem & h.long) != 0 {
                rem = filter_safe_e0_hits_with(h, real_hit, prev_real, next_raw, &load_prev);
            }
        }
    }
    (rem, real_hit)
}

#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
fn stage2_refine<const NFD: bool, const COMPAT: bool>(
    ptr: *const u8,
    base: usize,
    g_vec: __m512i,
    h: &Stage2Hit,
    prev_real: u64,
    next_raw: u64,
) -> (u64, u64) {
    match (NFD, COMPAT) {
        (false, false) => (filter_safe_e0_hits(ptr, base, h, h.raw, prev_real, next_raw), h.raw),
        (true, _) => filter_safe_nfd_like_hits::<COMPAT>(ptr, base, g_vec, h, prev_real, next_raw),
        (false, true) => filter_safe_nfkc_hits(ptr, base, g_vec, h, prev_real, next_raw),
    }
}

/// Scans forward from `*base` through calm 64-byte chunks for NFC/NFD/NFKC/NFKD, keeping all 8
/// table vectors in ZMM registers:
/// - 128 B/iter pure ASCII loop (`ascii`, `en`)
/// - 128 B/iter Stage-1 calm-lead loop (`latin1`, `ru`, `zh`, Hangul `EB..ED`)
/// - 128 B/iter sticky Korean loop (`E1 84..87` Jamo for NFD/NFKD, `EA B0..BF` syllables for NFKC)
/// - 128 B/iter branchless Stage-2 loop with in-place safe-hit filtering.
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
pub(super) fn find_next_hit<const NFD: bool, const COMPAT: bool>(bytes: &[u8], base: &mut usize, limit: usize) -> u64 {
    let tbl = Stage2Vecs::load::<NFD, COMPAT>();
    let c0 = _mm512_set1_epi8(0xC0u8 as i8);
    let e0 = _mm512_set1_epi8(0xE0u8 as i8);
    let ptr = bytes.as_ptr();
    let mut b = *base;
    let mut prev_real = !0u64;

    while b <= limit {
        if b + 64 <= limit {
            // 1. Sticky 128 B/iter pure ASCII loop.
            let mut v0 = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
            let mut v1 = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
            if _mm512_movepi8_mask(_mm512_or_si512(v0, v1)) == 0 {
                prev_real = 0;
                b += 128;
                while b + 64 <= limit {
                    v0 = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                    v1 = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                    if _mm512_movepi8_mask(_mm512_or_si512(v0, v1)) != 0 {
                        break;
                    }
                    b += 128;
                }
                if b + 64 > limit {
                    continue;
                }
            }

            // 2. Reuse already-loaded `(v0, v1)` for Stage-1 calm-lead loop.
            let l0 = _mm512_cmpge_epu8_mask(v0, c0);
            let l1 = _mm512_cmpge_epu8_mask(v1, c0);
            let m0 = _mm512_mask_bitshuffle_epi64_mask(l0, tbl.hot, v0);
            let m1 = _mm512_mask_bitshuffle_epi64_mask(l1, tbl.hot, v1);
            if (m0 | m1) == 0 {
                prev_real = 0;
                b += 128;
                while b + 64 <= limit {
                    let a = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                    let c = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                    let la = _mm512_cmpge_epu8_mask(a, c0);
                    let lc = _mm512_cmpge_epu8_mask(c, c0);
                    let ha = _mm512_mask_bitshuffle_epi64_mask(la, tbl.hot, a);
                    let hc = _mm512_mask_bitshuffle_epi64_mask(lc, tbl.hot, c);
                    if (ha | hc) != 0 {
                        if ha == 0 {
                            b += 64;
                        }
                        break;
                    }
                    b += 128;
                    if (la | lc) == 0 {
                        break;
                    }
                }
                continue;
            }

            // 2b. Sticky 128 B/iter Korean (`E1 84..87` for NFD/NFKD; `EA B0..BF` for NFKC) and
            //     Japanese (`E3 80..83` + Kanji `E4..E9` + `E3 82 99/9A` for NFD/NFKD) fast loops.
            if NFD {
                let e1 = _mm512_set1_epi8(0xE1u8 as i8);
                if _mm512_mask_cmpneq_epi8_mask(m0, v0, e1) == 0 && _mm512_mask_cmpneq_epi8_mask(m1, v1, e1) == 0 {
                    let fc = _mm512_set1_epi8(0xFCu8 as i8);
                    let b84 = _mm512_set1_epi8(0x84u8 as i8);
                    let v0_1 = unsafe { _mm512_loadu_si512(ptr.add(b + 1).cast()) };
                    let v1_1 = unsafe { _mm512_loadu_si512(ptr.add(b + 65).cast()) };
                    if (_mm512_mask_cmpneq_epi8_mask(m0, _mm512_and_si512(v0_1, fc), b84)
                        | _mm512_mask_cmpneq_epi8_mask(m1, _mm512_and_si512(v1_1, fc), b84))
                        == 0
                    {
                        prev_real = 0;
                        b += 128;
                        while b + 64 <= limit {
                            let a = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                            let c = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                            let la = _mm512_cmpge_epu8_mask(a, c0);
                            let lc = _mm512_cmpge_epu8_mask(c, c0);
                            let ha = _mm512_mask_bitshuffle_epi64_mask(la, tbl.hot, a);
                            let hc = _mm512_mask_bitshuffle_epi64_mask(lc, tbl.hot, c);
                            if (_mm512_mask_cmpneq_epi8_mask(ha, a, e1) | _mm512_mask_cmpneq_epi8_mask(hc, c, e1)) != 0
                            {
                                break;
                            }
                            let a1 = unsafe { _mm512_loadu_si512(ptr.add(b + 1).cast()) };
                            let c1 = unsafe { _mm512_loadu_si512(ptr.add(b + 65).cast()) };
                            if (_mm512_mask_cmpneq_epi8_mask(ha, _mm512_and_si512(a1, fc), b84)
                                | _mm512_mask_cmpneq_epi8_mask(hc, _mm512_and_si512(c1, fc), b84))
                                != 0
                            {
                                break;
                            }
                            b += 128;
                            if (la | lc) == 0 {
                                break;
                            }
                        }
                        continue;
                    }
                }
                let e3 = _mm512_set1_epi8(0xE3u8 as i8);
                let ef = _mm512_set1_epi8(0xEFu8 as i8);
                let only_ja_leads = |v: __m512i, hm: u64| -> (u64, u64, u64) {
                    let me3 = _mm512_mask_cmpeq_epi8_mask(hm, v, e3);
                    let mef = if !COMPAT {
                        _mm512_mask_cmpeq_epi8_mask(hm, v, ef)
                    } else {
                        0
                    };
                    (me3, mef, hm ^ me3 ^ mef)
                };
                let (e3_0, ef_0, oth_0) = only_ja_leads(v0, m0);
                let (e3_1, ef_1, oth_1) = only_ja_leads(v1, m1);
                if (oth_0 | oth_1) == 0 {
                    let e3_tbl = unsafe { _mm512_load_si512(E3_NFD_NONCALM_ZMM.0.as_ptr().cast()) };
                    let x = 0x8040_2010_0804_0201u64 as i64;
                    let bit_lut = _mm512_setr_epi64(x, 0, x, 0, x, 0, x, 0);
                    let bv = |v: u8| _mm512_set1_epi8(v as i8);
                    let b80 = bv(0x80);
                    let b82 = bv(0x82);
                    let b99 = bv(0x99);
                    let bb9 = bv(0xB9);
                    let b03 = bv(3);
                    let b07 = bv(7);
                    let b18 = bv(0x18);
                    let compat_off = bv(if COMPAT { 32 } else { 0 });
                    let check_ja = |me3: u64, mef: u64, p: *const u8| -> Option<u64> {
                        if (me3 | mef) == 0 {
                            return Some(0);
                        }
                        let a1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
                        if !COMPAT && mef != 0 && _mm512_mask_cmplt_epu8_mask(mef, a1, bb9) != 0 {
                            return None;
                        }
                        if me3 == 0 {
                            return Some(0);
                        }
                        let sub = _mm512_sub_epi8(a1, b80);
                        if _mm512_mask_cmpgt_epu8_mask(me3, sub, b03) != 0 {
                            return None;
                        }
                        let a2 = unsafe { _mm512_loadu_si512(p.add(2).cast()) };
                        let hi = _mm512_and_si512(_mm512_slli_epi16(sub, 3), b18);
                        let lo = _mm512_and_si512(_mm512_srli_epi16(a2, 3), b07);
                        let idx = _mm512_or_si512(_mm512_or_si512(hi, lo), compat_off);
                        let bval = _mm512_permutexvar_epi8(idx, e3_tbl);
                        let bmsk = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(a2, b07));
                        if _mm512_mask_test_epi8_mask(me3, bval, bmsk) != 0 {
                            return None;
                        }
                        let m82 = _mm512_mask_cmpeq_epi8_mask(me3, a1, b82);
                        Some(_mm512_mask_cmple_epu8_mask(m82, _mm512_sub_epi8(a2, b99), bv(1)))
                    };
                    if let Some(mk0) = check_ja(e3_0, ef_0, unsafe { ptr.add(b) })
                        && (b == 0 || (mk0 & (prev_real >> 61)) == 0)
                        && let Some(mk1) = check_ja(e3_1, ef_1, unsafe { ptr.add(b + 64) })
                    {
                        prev_real = 0;
                        b += if (mk1 >> 61) == 0 { 128 } else { 64 };
                        while b + 64 <= limit {
                            let p0 = unsafe { ptr.add(b) };
                            let p1 = unsafe { ptr.add(b + 64) };
                            let a = unsafe { _mm512_loadu_si512(p0.cast()) };
                            let c = unsafe { _mm512_loadu_si512(p1.cast()) };
                            let la = _mm512_cmpge_epu8_mask(a, c0);
                            let lc = _mm512_cmpge_epu8_mask(c, c0);
                            let ha = _mm512_mask_bitshuffle_epi64_mask(la, tbl.hot, a);
                            let hc = _mm512_mask_bitshuffle_epi64_mask(lc, tbl.hot, c);
                            let (ea, efa, oa) = only_ja_leads(a, ha);
                            if oa != 0 {
                                break;
                            }
                            let Some(ma) = check_ja(ea, efa, p0) else {
                                break;
                            };
                            let (ec, efc, oc) = only_ja_leads(c, hc);
                            if oc != 0 {
                                if (ma >> 61) == 0 {
                                    b += 64;
                                }
                                break;
                            }
                            let Some(mc) = check_ja(ec, efc, p1) else {
                                if (ma >> 61) == 0 {
                                    b += 64;
                                }
                                break;
                            };
                            b += if (mc >> 61) == 0 { 128 } else { 64 };
                            if (la | lc) == 0 {
                                break;
                            }
                        }
                        continue;
                    }
                }
                // Sticky branchless 128 B/iter Latin (`CC` + calm `C3`) / Cyrillic (`D0`/`D1` + `CC`)
                // NFD/NFKD loop carrying `prev_cc` across boundaries so clean text always steps 128 B/iter.
                let cc = _mm512_set1_epi8(0xCCu8 as i8);
                let c3 = _mm512_set1_epi8(0xC3u8 as i8);
                let d0 = _mm512_set1_epi8(0xD0u8 as i8);
                let d1 = _mm512_set1_epi8(0xD1u8 as i8);
                let c2 = _mm512_set1_epi8(0xC2u8 as i8);
                let split_lat_ru = |v: __m512i, hm: u64| -> (u64, u64, u64, u64, u64, u64) {
                    let mcc = _mm512_mask_cmpeq_epi8_mask(hm, v, cc);
                    let mc3 = _mm512_mask_cmpeq_epi8_mask(hm, v, c3);
                    let md0 = _mm512_mask_cmpeq_epi8_mask(hm, v, d0);
                    let md1 = _mm512_mask_cmpeq_epi8_mask(hm, v, d1);
                    let mc2 = if COMPAT {
                        _mm512_mask_cmpeq_epi8_mask(hm, v, c2)
                    } else {
                        0
                    };
                    (mcc, mc3, md0, md1, mc2, hm ^ mcc ^ mc3 ^ md0 ^ md1 ^ mc2)
                };
                let (cc0, c3_0, d0_0, d1_0, c2_0, oth0) = split_lat_ru(v0, m0);
                let (cc1, c3_1, d0_1, d1_1, c2_1, oth1) = split_lat_ru(v1, m1);
                if (oth0 | oth1 | (cc0 & (cc0 << 2)) | (cc1 & (cc1 << 2)) | ((cc0 >> 62) & cc1)) == 0
                    && (b == 0 || (cc0 & ((prev_real >> 62) | (prev_real >> 61) | (prev_real >> 60))) == 0)
                {
                    let mark_c3 = unsafe { _mm512_load_si512(LATIN_NFD_MARK[0].0.as_ptr().cast()) };
                    let bv = |v: u8| _mm512_set1_epi8(v as i8);
                    let b90 = bv(0x90);
                    let b99 = bv(0x99);
                    let bdf = bv(0xDF);
                    let ba0 = bv(0xA0);
                    let bab = bv(0xAB);
                    let bbb = bv(0xBB);
                    let bff = bv(0xFF);
                    let check_tails = |mc3: u64, md0: u64, md1: u64, mc2: u64, p: *const u8| -> u64 {
                        let a1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
                        let mut bad = _mm512_mask_test_epi8_mask(mc3, _mm512_permutexvar_epi8(a1, mark_c3), bff);
                        bad |= _mm512_mask_cmplt_epu8_mask(md0, a1, b90)
                            | _mm512_mask_cmpeq_epi8_mask(md0, _mm512_and_si512(a1, bdf), b99);
                        bad |= _mm512_mask_cmpge_epu8_mask(md1, a1, b90);
                        if COMPAT {
                            let ge = _mm512_mask_cmpge_epu8_mask(mc2, a1, ba0);
                            bad |= ge
                                & !(_mm512_mask_cmpeq_epi8_mask(ge, a1, bab)
                                    | _mm512_mask_cmpeq_epi8_mask(ge, a1, bbb));
                        }
                        bad
                    };
                    if (check_tails(c3_0, d0_0, d1_0, c2_0, unsafe { ptr.add(b) })
                        | check_tails(c3_1, d0_1, d1_1, c2_1, unsafe { ptr.add(b + 64) }))
                        == 0
                    {
                        prev_real = 0;
                        let mut prev_cc = cc1 >> 62;
                        b += 128;
                        while b + 64 <= limit {
                            let p0 = unsafe { ptr.add(b) };
                            let p1 = unsafe { ptr.add(b + 64) };
                            let a = unsafe { _mm512_loadu_si512(p0.cast()) };
                            let c = unsafe { _mm512_loadu_si512(p1.cast()) };
                            let la = _mm512_cmpge_epu8_mask(a, c0);
                            let lc = _mm512_cmpge_epu8_mask(c, c0);
                            let ha = _mm512_mask_bitshuffle_epi64_mask(la, tbl.hot, a);
                            let hc = _mm512_mask_bitshuffle_epi64_mask(lc, tbl.hot, c);
                            let (cca, c3a, d0a, d1a, c2a, oa) = split_lat_ru(a, ha);
                            let (ccc, c3c, d0c, d1c, c2c, oc) = split_lat_ru(c, hc);
                            let ba = oa | (cca & (cca << 2)) | check_tails(c3a, d0a, d1a, c2a, p0);
                            let bc = oc | (ccc & (ccc << 2)) | check_tails(c3c, d0c, d1c, c2c, p1);
                            if (ba | bc | (prev_cc & cca) | ((cca >> 62) & ccc)) != 0 {
                                if (ba | (prev_cc & cca)) != 0 {
                                    if prev_cc != 0 {
                                        b -= 64;
                                    }
                                } else if (cca >> 62) == 0 {
                                    b += 64;
                                }
                                prev_cc = 0;
                                break;
                            }
                            prev_cc = ccc >> 62;
                            b += 128;
                            if (la | lc) == 0 {
                                break;
                            }
                        }
                        if prev_cc != 0 {
                            b -= 64;
                        }
                        continue;
                    }
                }
            } else if COMPAT {
                // Sticky 128 B/iter universal 2-byte half-plane loop (`C0..CF` = U+0080..03FF or
                // `D0..DF` = U+0400..07FF): hoists one 128B exact `vpermt2b` bit table in 2 ZMMs
                // so Latin/Ext-A, Greek, Cyrillic, Hebrew, Arabic all scan at 128 B/iter with 0 FP!
                let f0 = _mm512_set1_epi8(0xF0u8 as i8);
                let first_lead = if m0 != 0 {
                    unsafe { *ptr.add(b + m0.trailing_zeros() as usize) }
                } else {
                    unsafe { *ptr.add(b + 64 + m1.trailing_zeros() as usize) }
                };
                if first_lead < 0xE0 {
                    let half_hi = _mm512_set1_epi8((first_lead & 0xF0) as i8);
                    if (_mm512_mask_cmpneq_epi8_mask(l0, _mm512_and_si512(v0, f0), half_hi)
                        | _mm512_mask_cmpneq_epi8_mask(l1, _mm512_and_si512(v1, f0), half_hi))
                        == 0
                    {
                        let base_off = OFF_NFKC_2B_HOT_BITS + if (first_lead & 0x10) != 0 { 128 } else { 0 };
                        let tp = unsafe { DATA.0.as_ptr().add(base_off) };
                        let t0 = unsafe { _mm512_load_si512(tp.cast()) };
                        let t1 = unsafe { _mm512_load_si512(tp.add(64).cast()) };
                        let c78 = _mm512_set1_epi8(0x78);
                        let c07 = _mm512_set1_epi8(7);
                        let x = 0x8040_2010_0804_0201u64 as i64;
                        let bit_lut = _mm512_setr_epi64(x, 0, x, 0, x, 0, x, 0);
                        let check_2b = |v: __m512i, v_1: __m512i, leads: u64| -> u64 {
                            let idx = _mm512_ternarylogic_epi32::<0xCA>(
                                c78,
                                _mm512_slli_epi16::<3>(v),
                                _mm512_srli_epi16::<3>(v_1),
                            );
                            let bval = _mm512_permutex2var_epi8(t0, idx, t1);
                            let bmsk = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(v_1, c07));
                            _mm512_mask_test_epi8_mask(leads, bval, bmsk)
                        };
                        let v0_1 = unsafe { _mm512_loadu_si512(ptr.add(b + 1).cast()) };
                        let v1_1 = unsafe { _mm512_loadu_si512(ptr.add(b + 65).cast()) };
                        // Sticky 128 B/iter 2-byte half-plane loop (`C0..CF` or `D0..DF`), bridging
                        // lone calm `E2 80` punctuation without breaking out to the general Stage-2 loop.
                        if (check_2b(v0, v0_1, l0) | check_2b(v1, v1_1, l1)) == 0 {
                            prev_real = 0;
                            b += 128;
                            while b + 64 <= limit {
                                let p0 = unsafe { ptr.add(b) };
                                let p1 = unsafe { ptr.add(b + 64) };
                                let a = unsafe { _mm512_loadu_si512(p0.cast()) };
                                let c = unsafe { _mm512_loadu_si512(p1.cast()) };
                                let la = _mm512_cmpge_epu8_mask(a, c0);
                                let lc = _mm512_cmpge_epu8_mask(c, c0);
                                let ba = _mm512_mask_cmpneq_epi8_mask(la, _mm512_and_si512(a, f0), half_hi);
                                let bc = _mm512_mask_cmpneq_epi8_mask(lc, _mm512_and_si512(c, f0), half_hi);
                                let a1 = unsafe { _mm512_loadu_si512(p0.add(1).cast()) };
                                let c1 = unsafe { _mm512_loadu_si512(p1.add(1).cast()) };
                                if (ba | bc) != 0 {
                                    let e2 = _mm512_set1_epi8(0xE2u8 as i8);
                                    let b80 = _mm512_set1_epi8(0x80u8 as i8);
                                    if (_mm512_mask_cmpneq_epi8_mask(ba, a, e2)
                                        | _mm512_mask_cmpneq_epi8_mask(bc, c, e2)
                                        | _mm512_mask_cmpneq_epi8_mask(ba, a1, b80)
                                        | _mm512_mask_cmpneq_epi8_mask(bc, c1, b80))
                                        != 0
                                    {
                                        break;
                                    }
                                    let a2 = unsafe { _mm512_loadu_si512(p0.add(2).cast()) };
                                    let c2 = unsafe { _mm512_loadu_si512(p1.add(2).cast()) };
                                    if (BitTest512::from_next(a2).test(ba, NFKC_E2_80_BITS)
                                        | BitTest512::from_next(c2).test(bc, NFKC_E2_80_BITS)
                                        | check_2b(a, a1, la ^ ba)
                                        | check_2b(c, c1, lc ^ bc))
                                        != 0
                                    {
                                        break;
                                    }
                                    b += 128;
                                    continue;
                                }
                                if (check_2b(a, a1, la) | check_2b(c, c1, lc)) != 0 {
                                    break;
                                }
                                b += 128;
                                if (la | lc) == 0 {
                                    break;
                                }
                            }
                            continue;
                        }
                    }
                }
                let ea = _mm512_set1_epi8(0xEAu8 as i8);
                if _mm512_mask_cmpneq_epi8_mask(m0, v0, ea) == 0 && _mm512_mask_cmpneq_epi8_mask(m1, v1, ea) == 0 {
                    let bb0 = _mm512_set1_epi8(0xB0u8 as i8);
                    let v0_1 = unsafe { _mm512_loadu_si512(ptr.add(b + 1).cast()) };
                    let v1_1 = unsafe { _mm512_loadu_si512(ptr.add(b + 65).cast()) };
                    if (_mm512_mask_cmplt_epu8_mask(m0, v0_1, bb0) | _mm512_mask_cmplt_epu8_mask(m1, v1_1, bb0)) == 0 {
                        prev_real = 0;
                        b += 128;
                        while b + 64 <= limit {
                            let a = unsafe { _mm512_loadu_si512(ptr.add(b).cast()) };
                            let c = unsafe { _mm512_loadu_si512(ptr.add(b + 64).cast()) };
                            let la = _mm512_cmpge_epu8_mask(a, c0);
                            let lc = _mm512_cmpge_epu8_mask(c, c0);
                            let ha = _mm512_mask_bitshuffle_epi64_mask(la, tbl.hot, a);
                            let hc = _mm512_mask_bitshuffle_epi64_mask(lc, tbl.hot, c);
                            if (_mm512_mask_cmpneq_epi8_mask(ha, a, ea) | _mm512_mask_cmpneq_epi8_mask(hc, c, ea)) != 0
                            {
                                break;
                            }
                            let a1 = unsafe { _mm512_loadu_si512(ptr.add(b + 1).cast()) };
                            let c1 = unsafe { _mm512_loadu_si512(ptr.add(b + 65).cast()) };
                            if (_mm512_mask_cmplt_epu8_mask(ha, a1, bb0) | _mm512_mask_cmplt_epu8_mask(hc, c1, bb0))
                                != 0
                            {
                                break;
                            }
                            b += 128;
                            if (la | lc) == 0 {
                                break;
                            }
                        }
                        continue;
                    }
                }
            }

            // 3. Hot lead present in `(v0, v1)`: run branchless Stage 2 directly on `(v0, v1)`.
            let s0 = if m0 != 0 {
                stage2_eval::<NFD, COMPAT>(v0, unsafe { ptr.add(b) }, c0, e0, &tbl)
            } else {
                Stage2Hit::empty(v0)
            };
            let s1 = if m1 != 0 {
                stage2_eval::<NFD, COMPAT>(v1, unsafe { ptr.add(b + 64) }, c0, e0, &tbl)
            } else {
                Stage2Hit::empty(v1)
            };
            let real0 = if s0.raw != 0 {
                let (f0, r0) = stage2_refine::<NFD, COMPAT>(ptr, b, tbl.g, &s0, prev_real, s1.raw);
                if f0 != 0 {
                    *base = b;
                    return f0;
                }
                r0
            } else {
                0
            };
            if s1.raw != 0 {
                let (f1, r1) = stage2_refine::<NFD, COMPAT>(ptr, b + 64, tbl.g, &s1, real0, !0u64);
                if f1 != 0 {
                    if (f1 & 0x1FFF_FFFF_FFFF_FFFFu64) == 0 && b + 128 <= limit {
                        prev_real = real0;
                        b += 64;
                    } else {
                        *base = b + 64;
                        return f1;
                    }
                } else {
                    prev_real = r1;
                    b += 128;
                }
            } else {
                prev_real = 0;
                b += 128;
            }

            // Stay in the 128 B/iter branchless Stage-2 loop whenever both chunks were hot (or had hits).
            if (m0 != 0 && m1 != 0) || (s0.raw | s1.raw) != 0 {
                while b + 64 <= limit {
                    let p0 = unsafe { ptr.add(b) };
                    let p1 = unsafe { ptr.add(b + 64) };
                    let a = unsafe { _mm512_loadu_si512(p0.cast()) };
                    let c = unsafe { _mm512_loadu_si512(p1.cast()) };
                    let x0 = stage2_eval::<NFD, COMPAT>(a, p0, c0, e0, &tbl);
                    let x1 = stage2_eval::<NFD, COMPAT>(c, p1, c0, e0, &tbl);
                    if (x0.raw | x1.raw) == 0 {
                        prev_real = 0;
                        b += 128;
                        if _mm512_movepi8_mask(_mm512_or_si512(a, c)) == 0
                            || (COMPAT && !NFD && (x0.long | x1.long) == 0)
                        {
                            break;
                        }
                        continue;
                    }
                    let r0 = if x0.raw != 0 {
                        let (f0, r0) = stage2_refine::<NFD, COMPAT>(ptr, b, tbl.g, &x0, prev_real, x1.raw);
                        if f0 != 0 {
                            *base = b;
                            return f0;
                        }
                        r0
                    } else {
                        0
                    };
                    if x1.raw != 0 {
                        let (f1, r1) = stage2_refine::<NFD, COMPAT>(ptr, b + 64, tbl.g, &x1, r0, !0u64);
                        if f1 != 0 {
                            if (f1 & 0x1FFF_FFFF_FFFF_FFFFu64) == 0 && b + 128 <= limit {
                                prev_real = r0;
                                b += 64;
                                continue;
                            }
                            *base = b + 64;
                            return f1;
                        }
                        prev_real = r1;
                    } else {
                        prev_real = 0;
                    }
                    b += 128;
                    // Don't stay trapped in slow Stage-2 `refine_keys` on Japanese, Latin, or
                    // Cyrillic NFD/NFKD after a lone punctuation char: bounce back to the sticky loops!
                    if NFD {
                        let b_e3 = _mm512_set1_epi8(0xE3u8 as i8);
                        let b_cc = _mm512_set1_epi8(0xCCu8 as i8);
                        let b_d0 = _mm512_set1_epi8(0xD0u8 as i8);
                        if (_mm512_cmpeq_epi8_mask(a, b_e3)
                            | _mm512_cmpeq_epi8_mask(c, b_e3)
                            | _mm512_cmpeq_epi8_mask(a, b_cc)
                            | _mm512_cmpeq_epi8_mask(c, b_cc)
                            | _mm512_cmpeq_epi8_mask(a, b_d0)
                            | _mm512_cmpeq_epi8_mask(c, b_d0))
                            != 0
                        {
                            break;
                        }
                    }
                }
            }
            continue;
        }

        // Final single 64-byte chunk (`b <= limit < b + 64`).
        let p = unsafe { ptr.add(b) };
        let v0 = unsafe { _mm512_loadu_si512(p.cast()) };
        let s = stage2_eval::<NFD, COMPAT>(v0, p, c0, e0, &tbl);
        if s.raw != 0 {
            let (f, r) = stage2_refine::<NFD, COMPAT>(ptr, b, tbl.g, &s, prev_real, !0u64);
            if f != 0 {
                *base = b;
                return f;
            }
            prev_real = r;
        } else {
            prev_real = 0;
        }
        b += 64;
    }

    *base = b;
    0
}
