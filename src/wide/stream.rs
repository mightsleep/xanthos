//! Fixed-stride AVX-512 Kana, Fullwidth ASCII, and Latin `NFC <-> NFD/NFKD` streaming kernels.

use core::arch::x86_64::*;

use super::hangul::HANGUL_NFD_SH1;
use crate::dirty::*;
use crate::tables::*;

/// Japanese Kana `NFD -> NFC/NFKC` streaming kernel (AVX-512 VBMI2 `vpcompressb`):
/// processes 60 B blocks of ASCII, Kanji (`E4..E9`), calm `E3` (+ `EF >= B9` for NFC), and
/// algebraic `Kana + E3 82 99/9A` pairs in-place via `vpaddb` + `vpcompressb`.
///
/// # Safety
/// Caller must guarantee `AVX-512F/BW/VL/VBMI/BITALG/VBMI2 + POPCNT`, `*idx >= 3`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vbmi2,popcnt")]
pub(crate) unsafe fn stream_kana_nfc_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const LANES_60: u64 = (1u64 << 60) - 1;
    const LANES_61: u64 = (1u64 << 61) - 1;
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    let dak_base_vec = _mm512_set1_epi64((KANA_DAKUTEN_64 >> 1) as i64);
    let han_base_vec = _mm512_set1_epi64((KANA_HANDAKUTEN_64 >> 2) as i64);

    let mut d = dst.dst;
    let mut end = dst.end;

    while i + 66 <= len {
        if (end as usize - d as usize) < 80 {
            dst.dst = d;
            dst.grow(80);
            d = dst.dst;
            end = dst.end;
        }
        let p = unsafe { ptr.add(i) };
        let v0 = unsafe { _mm512_loadu_si512(p.cast()) };
        let v1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
        let v2 = unsafe { _mm512_loadu_si512(p.add(2).cast()) };

        let is_e3 = _mm512_cmpeq_epi8_mask(v0, b(0xE3));
        let e3_82 = _mm512_mask_cmpeq_epi8_mask(is_e3, v1, b(0x82));
        let m_dak_all = _mm512_mask_cmpeq_epi8_mask(e3_82, v2, b(0x99)) & LANES_61;
        let m_han_all = _mm512_mask_cmpeq_epi8_mask(e3_82, v2, b(0x9A)) & LANES_61;
        let m_mark_all = m_dak_all | m_han_all;

        let leads = _mm512_cmpge_epu8_mask(v0, b(0xC0)) & LANES_60;
        let calm_kanji = _mm512_mask_cmple_epu8_mask(leads, _mm512_sub_epi8(v0, b(0xE4)), b(5));
        let ef_calm = if !COMPAT {
            _mm512_mask_cmpge_epu8_mask(_mm512_mask_cmpeq_epi8_mask(leads, v0, b(0xEF)), v1, b(0xB9))
        } else {
            0
        };
        let e3_leads = leads & is_e3;
        let (ef_fw, sp_3000) = if COMPAT {
            let is_ef = _mm512_mask_cmpeq_epi8_mask(leads, v0, b(0xEF));
            let is_bc = _mm512_mask_cmpge_epu8_mask(_mm512_mask_cmpeq_epi8_mask(is_ef, v1, b(0xBC)), v2, b(0x81));
            let is_bd = _mm512_mask_cmple_epu8_mask(_mm512_mask_cmpeq_epi8_mask(is_ef, v1, b(0xBD)), v2, b(0x9E));
            let sp = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(e3_leads, v1, b(0x80)), v2, b(0x80));
            (is_bc | is_bd, sp)
        } else {
            (0, 0)
        };
        let fw_all = ef_fw | sp_3000;
        let e3_calm = if !COMPAT {
            let e3_bad80 = _mm512_mask_cmple_epu8_mask(
                _mm512_mask_cmpeq_epi8_mask(e3_leads, v1, b(0x80)),
                _mm512_sub_epi8(v2, b(0xAA)),
                b(5),
            );
            e3_leads & !e3_bad80 & !m_mark_all
        } else {
            let p80 = _mm512_mask_cmple_epu8_mask(
                _mm512_mask_cmpeq_epi8_mask(e3_leads, v1, b(0x80)),
                _mm512_sub_epi8(v2, b(0x81)),
                b(0x28),
            );
            let p81 = _mm512_mask_cmpeq_epi8_mask(e3_leads, v1, b(0x81));
            let p82 = _mm512_mask_cmpgt_epu8_mask(e3_82 & e3_leads, _mm512_sub_epi8(v2, b(0x99)), b(6));
            let p83 = _mm512_mask_cmpneq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(e3_leads, v1, b(0x83)), v2, b(0xBF));
            let p90 = _mm512_mask_cmpge_epu8_mask(e3_leads, v1, b(0x90));
            p80 | p81 | p82 | p83 | p90
        };
        if (leads & !calm_kanji & !ef_calm & !e3_calm & !m_mark_all & !fw_all) != 0 {
            break;
        }

        if (m_mark_all | fw_all) == 0 {
            unsafe { _mm512_storeu_si512(d.cast(), v0) };
            d = unsafe { d.add(60) };
            i += 60;
            continue;
        }

        if (m_mark_all & 7) != 0 || (m_mark_all & (m_mark_all << 3)) != 0 {
            break;
        }
        let mut stride = if (m_mark_all & (7u64 << 58)) != 0 {
            55 + (m_mark_all >> 58).trailing_zeros() as usize
        } else {
            60
        };
        if COMPAT && (fw_all & (3u64 << (stride - 2))) != 0 {
            stride = (stride - 2) + ((fw_all >> (stride - 2)) & 3).trailing_zeros() as usize;
        }
        if (m_mark_all & (3u64 << (stride - 2))) != 0 {
            break;
        }
        let win = (1u64 << stride) - 1;
        let m_dak = m_dak_all & win;
        let m_han = m_han_all & win;
        let m_mark = m_dak | m_han;
        let fw = fw_all & win;
        if (m_mark | fw) == 0 {
            unsafe { _mm512_storeu_si512(d.cast(), v0) };
            d = unsafe { d.add(stride) };
            i += stride;
            continue;
        }

        let mut out = v0;
        let mut drop = 0u64;
        if m_mark != 0 {
            // Verify all `m_mark` lanes compose algebraically with `[k-3..k]`.
            let vm3 = unsafe { _mm512_loadu_si512(p.sub(3).cast()) };
            let vm2 = unsafe { _mm512_loadu_si512(p.sub(2).cast()) };
            let vm1 = unsafe { _mm512_loadu_si512(p.sub(1).cast()) };
            let prev_e3 = _mm512_mask_cmpeq_epi8_mask(m_mark, vm3, b(0xE3));
            let is_81 = _mm512_mask_cmpeq_epi8_mask(prev_e3, vm2, b(0x81));
            let is_82 = _mm512_mask_cmpeq_epi8_mask(prev_e3, vm2, b(0x82));
            let is_83 = _mm512_mask_cmpeq_epi8_mask(prev_e3, vm2, b(0x83));
            let ge_a0 = _mm512_mask_cmpge_epu8_mask(is_82 | is_83, vm1, b(0xA0));
            let is_kana_64 = is_81 | (is_82 & ge_a0) | (is_83 & !ge_a0);
            let h = _mm512_xor_si512(vm1, _mm512_slli_epi16::<4>(_mm512_and_si512(vm2, b(2))));
            let ok_dak = _mm512_mask_bitshuffle_epi64_mask(is_kana_64 & m_dak, dak_base_vec, h);
            let ok_han = if m_han != 0 {
                _mm512_mask_bitshuffle_epi64_mask(is_kana_64 & m_han, han_base_vec, h)
            } else {
                0
            };
            if (ok_dak | ok_han) != m_mark {
                break;
            }

            let m_ta = _mm512_mask_cmpeq_epi8_mask(is_82 & m_dak, vm1, b(0xBF));
            out = _mm512_mask_add_epi8(out, m_dak >> 1, out, b(1));
            if m_han != 0 {
                out = _mm512_mask_add_epi8(out, m_han >> 1, out, b(2));
            }
            if m_ta != 0 {
                out = _mm512_mask_add_epi8(out, m_ta >> 2, out, b(1));
                out = _mm512_mask_sub_epi8(out, m_ta >> 1, out, b(0x40));
            }
            drop |= m_mark | (m_mark << 1) | (m_mark << 2);
        }
        if COMPAT && fw != 0 {
            // Contract Fullwidth ASCII (`EF BC 81..BF` / `EF BD 80..9E`) and `U+3000` (`E3 80 80`)
            // from 3 B -> 1 B ASCII in parallel via `vpcompressb`.
            let ef_w = ef_fw & win;
            let sp_w = sp_3000 & win;
            if ef_w != 0 {
                let hi = _mm512_and_si512(_mm512_slli_epi16::<6>(v1), b(0x40));
                let lo = _mm512_and_si512(v2, b(0x3F));
                let ascii = _mm512_add_epi8(_mm512_or_si512(hi, lo), b(0x20));
                out = _mm512_mask_mov_epi8(out, ef_w, ascii);
            }
            if sp_w != 0 {
                out = _mm512_mask_mov_epi8(out, sp_w, b(0x20));
            }
            drop |= (fw << 1) | (fw << 2);
        }
        let keep = win & !drop;
        unsafe { _mm512_mask_compressstoreu_epi8(d.cast(), keep, out) };
        d = unsafe { d.add(keep.count_ones() as usize) };
        i += stride;
    }

    (i, d) = unsafe { kana_nfc_exit_retract::<COMPAT>(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

const KANA_NFD_STRIDE: usize = 60;
const KANA_NFD_LANES: u64 = ((1u64 << 60) - 1) << 2;

const fn kana_nfd_seg_idx(seg: usize) -> [u8; 64] {
    let mut a = [0u8; 64];
    let mut j = 0usize;
    while j < 60 {
        let src = 2 + 30 * seg + j / 2;
        a[j] = if j % 2 == 0 { src as u8 } else { (64 + src) as u8 };
        j += 1;
    }
    a
}
static KANA_NFD_IDX: [[u8; 64]; 2] = [kana_nfd_seg_idx(0), kana_nfd_seg_idx(1)];

/// Japanese Kana `NFC -> NFD/NFKD` streaming kernel (AVX-512 VBMI2):
/// classifies 60 B blocks of Stage-1 calm bytes (ASCII, Kanji `E4..E9`, calm Latin/CJK/emoji),
/// calm `E2 80/94..9F` punctuation, `EF >= B9`, calm `E3 80..83`, and algebraic voiced Kana via
/// `vpermb`, then expands all voiced Kana `3 B -> 6 B` (and in `COMPAT`, contracts Fullwidth ASCII
/// / `U+3000` `3 B -> 1 B`) branchlessly through 2× `vpermt2b + pdep + vpcompressb` with zero
/// scalar copy loops.
///
/// # Safety
/// Caller must guarantee `AVX-512 BITALG + VBMI2 + BMI2 + POPCNT`, `*idx >= 2`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vbmi2,bmi2,popcnt")]
pub(crate) unsafe fn stream_kana_nfd_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 2 {
        return;
    }

    let hot_bits = _mm512_set1_epi64((if COMPAT { HOT_BITS_NFKD } else { HOT_BITS_NFD }) as i64);
    let noncalm_tbl = unsafe { _mm512_load_si512(E3_NFD_NONCALM_ZMM.0.as_ptr().cast()) };
    let voiced_tbl = unsafe { _mm512_load_si512(E3_KANA_ALG_VOICED_ZMM.0.as_ptr().cast()) };
    let sh1 = unsafe { _mm512_loadu_si512(HANGUL_NFD_SH1.as_ptr().cast()) };
    let sh2 = unsafe { _mm512_loadu_si512(LATIN_NFD_SH2.as_ptr().cast()) };
    let seg_idx0 = unsafe { _mm512_loadu_si512(KANA_NFD_IDX[0].as_ptr().cast()) };
    let seg_idx1 = unsafe { _mm512_loadu_si512(KANA_NFD_IDX[1].as_ptr().cast()) };
    let x = 0x8040_2010_0804_0201u64 as i64;
    let bit_lut = _mm512_setr_epi64(x, 0, x, 0, x, 0, x, 0);

    let b = |v: u8| _mm512_set1_epi8(v as i8);
    let compat_off = b(if COMPAT { 32 } else { 0 });
    let c_c0 = b(0xC0);
    let c_e2 = b(0xE2);
    let c_e3 = b(0xE3);
    let c_ef = b(0xEF);
    let c_80 = b(0x80);
    let c_82 = b(0x82);
    let c_83 = b(0x83);
    let c_01 = b(1);
    let c_02 = b(2);
    let c_07 = b(7);
    let c_18 = b(0x18);
    let c_20 = b(0x20);
    let c_3f = b(0x3F);

    let mut d = dst.dst;
    let mut end = dst.end;

    while i + 64 <= len {
        if (end as usize - d as usize) < 144 {
            dst.dst = d;
            dst.grow(144);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `2 <= i` and `i + 64 <= len`, so `i-2..i+64` are all in bounds.
        let p = unsafe { ptr.add(i - 2) };
        let (b0, b1, b2) = unsafe {
            (
                _mm512_loadu_si512(p.cast()),
                _mm512_loadu_si512(p.add(1).cast()),
                _mm512_loadu_si512(p.add(2).cast()),
            )
        };

        let ascii = !_mm512_movepi8_mask(b0);
        let leads = _mm512_cmpge_epu8_mask(b0, c_c0);
        let copyable = !ascii & !_mm512_mask_bitshuffle_epi64_mask(leads, hot_bits, b0);

        let e2_calm = if !COMPAT {
            let is_e2 = _mm512_mask_cmpeq_epi8_mask(leads, b0, c_e2);
            if is_e2 != 0 {
                let p80 = _mm512_mask_cmpge_epu8_mask(_mm512_mask_cmpeq_epi8_mask(is_e2, b1, c_80), b2, c_82);
                let p94 = _mm512_mask_cmple_epu8_mask(is_e2, _mm512_sub_epi8(b1, b(0x94)), b(11));
                p80 | p94
            } else {
                0
            }
        } else {
            0
        };
        let ef_calm = if !COMPAT {
            _mm512_mask_cmpge_epu8_mask(_mm512_mask_cmpeq_epi8_mask(leads, b0, c_ef), b1, b(0xB9))
        } else {
            0
        };
        let ef_fw = if COMPAT {
            let is_ef = _mm512_mask_cmpeq_epi8_mask(leads, b0, c_ef);
            if is_ef != 0 {
                let is_bc = _mm512_mask_cmpge_epu8_mask(_mm512_mask_cmpeq_epi8_mask(is_ef, b1, b(0xBC)), b2, b(0x81));
                let is_bd = _mm512_mask_cmple_epu8_mask(_mm512_mask_cmpeq_epi8_mask(is_ef, b1, b(0xBD)), b2, b(0x9E));
                is_bc | is_bd
            } else {
                0
            }
        } else {
            0
        };

        let e3 = _mm512_mask_cmpeq_epi8_mask(leads, b0, c_e3);
        let mut e3_ok = 0u64;
        let mut voiced = 0u64;
        let mut han = 0u64;
        let mut sp_3000 = 0u64;
        if e3 != 0 {
            let e3_cjk_a = _mm512_mask_cmpge_epu8_mask(e3, b1, b(0x90));
            let e3_chk = e3 ^ e3_cjk_a;
            e3_ok = e3_cjk_a;
            if e3_chk != 0 {
                let sub = _mm512_sub_epi8(b1, c_80);
                let in_80_83 = _mm512_mask_cmple_epu8_mask(e3_chk, sub, b(3));
                let marks = _mm512_mask_cmple_epu8_mask(
                    _mm512_mask_cmpeq_epi8_mask(in_80_83, b1, c_82),
                    _mm512_sub_epi8(b2, b(0x99)),
                    c_01,
                );
                if COMPAT {
                    sp_3000 = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(in_80_83, b1, c_80), b2, c_80);
                }
                let idx_v = _mm512_or_si512(
                    _mm512_and_si512(_mm512_slli_epi16::<3>(sub), c_18),
                    _mm512_and_si512(_mm512_srli_epi16::<3>(b2), c_07),
                );
                let bmsk = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(b2, c_07));
                let noncalm = _mm512_mask_test_epi8_mask(
                    in_80_83,
                    _mm512_permutexvar_epi8(_mm512_or_si512(idx_v, compat_off), noncalm_tbl),
                    bmsk,
                );
                voiced = _mm512_mask_test_epi8_mask(in_80_83, _mm512_permutexvar_epi8(idx_v, voiced_tbl), bmsk);
                if voiced != 0 {
                    han = _mm512_mask_test_epi8_mask(
                        voiced,
                        _mm512_permutexvar_epi8(_mm512_or_si512(idx_v, c_20), voiced_tbl),
                        bmsk,
                    );
                }
                e3_ok |= in_80_83 & !marks & (!noncalm | voiced | sp_3000);
            }
        }

        let fw = ef_fw | sp_3000;
        let bad = !(ascii | copyable | e2_calm | ef_calm | ef_fw | e3_ok) & KANA_NFD_LANES;
        let own = if bad == 0 {
            KANA_NFD_LANES
        } else {
            KANA_NFD_LANES & ((1u64 << bad.trailing_zeros()) - 1)
        };

        let active_v = (voiced | (voiced << 1) | (voiced << 2)) & own;
        let active_fw = if COMPAT { (fw | (fw << 1) | (fw << 2)) & own } else { 0 };

        if bad == 0 && (active_v | active_fw) == 0 {
            // Clean 60 B block (no voiced Kana, no fullwidth contraction): single 64 B direct store!
            unsafe { _mm512_storeu_si512(d.cast(), b2) };
            d = unsafe { d.add(KANA_NFD_STRIDE) };
            i += KANA_NFD_STRIDE;
            continue;
        }

        let mut even_v = b0;
        let mut odd_v = b1;
        if active_v != 0 {
            let is_da = _mm512_mask_cmpeq_epi8_mask(voiced, b1, c_83) & _mm512_mask_cmpeq_epi8_mask(voiced, b2, c_80);
            let delta = _mm512_mask_blend_epi8(han, c_01, c_02);
            let o1 = _mm512_mask_blend_epi8(is_da, b1, c_82);
            let o2 = _mm512_mask_blend_epi8(is_da, _mm512_sub_epi8(b2, delta), b(0xBF));
            let mark = _mm512_mask_blend_epi8(han, b(0x99), b(0x9A));
            even_v = _mm512_mask_mov_epi8(even_v, voiced << 1, _mm512_permutexvar_epi8(sh1, o2));
            even_v = _mm512_mask_mov_epi8(even_v, voiced << 2, c_82);
            odd_v = _mm512_mask_mov_epi8(o1, voiced << 1, c_e3);
            odd_v = _mm512_mask_mov_epi8(odd_v, voiced << 2, _mm512_permutexvar_epi8(sh2, mark));
        }
        if COMPAT && active_fw != 0 {
            let hi = _mm512_and_si512(_mm512_slli_epi16::<6>(b1), b(0x40));
            let lo = _mm512_and_si512(b2, c_3f);
            let fw_ascii = _mm512_add_epi8(_mm512_or_si512(hi, lo), c_20);
            even_v = _mm512_mask_mov_epi8(even_v, ef_fw, fw_ascii);
            even_v = _mm512_mask_mov_epi8(even_v, sp_3000, c_20);
        }

        let keep_even = if COMPAT { own & !((fw << 1) | (fw << 2)) } else { own };
        let keep_odd = active_v;

        for (seg, sidx) in [(0usize, seg_idx0), (1usize, seg_idx1)] {
            let sh = 2 + 30 * seg;
            let m_ev = (keep_even >> sh) & 0x3FFF_FFFF;
            let m_od = (keep_odd >> sh) & 0x3FFF_FFFF;
            let keep = _pdep_u64(m_ev, 0x5555_5555_5555_5555) | _pdep_u64(m_od, 0xAAAA_AAAA_AAAA_AAAA);
            let o = _mm512_permutex2var_epi8(even_v, sidx, odd_v);
            unsafe {
                _mm512_storeu_si512(d.cast(), _mm512_maskz_compress_epi8(keep, o));
                d = d.add(keep.count_ones() as usize);
            }
        }

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 2;
            break;
        }
        i += KANA_NFD_STRIDE;
    }

    (i, d) = unsafe { kana_nfd_exit_retract::<COMPAT>(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

const LATIN_NFD_STRIDE: usize = 60;
const LATIN_NFD_LANES: u64 = ((1u64 << 60) - 1) << 2;

const fn latin_nfd_seg_idx(seg: usize) -> [u8; 64] {
    let mut a = [0u8; 64];
    let mut j = 0usize;
    while j < 60 {
        a[j] = if j % 2 == 0 { (2 + 30 * seg + j / 2) as u8 } else { 64 };
        j += 1;
    }
    a
}
static LATIN_NFD_IDX: [[u8; 64]; 2] = [latin_nfd_seg_idx(0), latin_nfd_seg_idx(1)];

static LATIN_NFD_SH2: [u8; 64] = {
    let mut a = [0u8; 64];
    let mut j = 2usize;
    while j < 64 {
        a[j] = (j - 2) as u8;
        j += 1;
    }
    a
};

/// Fixed-stride AVX-512 VBMI2 Latin + Vietnamese (`C3..C5`, `C6` `Ơ/ơ/Ư/ư`, and all 90
/// `U+1EA0..=U+1EF9` `E1 BA/BB`) `NFC -> NFD/NFKD` streaming kernel: 60 B/iter, expanding
/// 2B Latin/horn (`2 B -> 3 B`), 3B 1-mark Vietnamese (`3 B -> 3 B`), and 3B 2-mark Vietnamese
/// (`3 B -> 5 B`) through the exact same `vpermt2b(p0, sidx, c_cc) + pdep + vpcompressb` pipeline!
///
/// # Safety
/// Caller must guarantee `AVX-512 BITALG + VBMI2 + BMI2 + POPCNT`, `*idx >= 2`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vbmi2,bmi2,popcnt")]
pub(crate) unsafe fn stream_latin_nfd_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 2 {
        return;
    }

    let hot_bits = _mm512_set1_epi64((if COMPAT { HOT_BITS_NFKD } else { HOT_BITS_NFD }) as i64);
    let sh1 = unsafe { _mm512_loadu_si512(HANGUL_NFD_SH1.as_ptr().cast()) };
    let sh2 = unsafe { _mm512_loadu_si512(LATIN_NFD_SH2.as_ptr().cast()) };
    let base_c3 = unsafe { _mm512_load_si512(LATIN_NFD_BASE[0].0.as_ptr().cast()) };
    let base_c4 = unsafe { _mm512_load_si512(LATIN_NFD_BASE[1].0.as_ptr().cast()) };
    let base_c5 = unsafe { _mm512_load_si512(LATIN_NFD_BASE[2].0.as_ptr().cast()) };
    let mark_c3 = unsafe { _mm512_load_si512(LATIN_NFD_MARK[0].0.as_ptr().cast()) };
    let mark_c4 = unsafe { _mm512_load_si512(LATIN_NFD_MARK[1].0.as_ptr().cast()) };
    let mark_c5 = unsafe { _mm512_load_si512(LATIN_NFD_MARK[2].0.as_ptr().cast()) };
    let seg_idx0 = unsafe { _mm512_loadu_si512(LATIN_NFD_IDX[0].as_ptr().cast()) };
    let seg_idx1 = unsafe { _mm512_loadu_si512(LATIN_NFD_IDX[1].as_ptr().cast()) };

    let bv = |x: u8| _mm512_set1_epi8(x as i8);
    let c_c0 = bv(0xC0);
    let c_c3 = bv(0xC3);
    let c_c4 = bv(0xC4);
    let c_c6 = bv(0xC6);
    let c_e1 = bv(0xE1);
    let c_ba = bv(0xBA);
    let c_fe = bv(0xFE);
    let c_1f = bv(0x1F);
    let c_20 = bv(0x20);
    let c_3f = bv(0x3F);
    let c_40 = bv(0x40);
    let c_cc = bv(0xCC);
    let c_01 = bv(1);

    let mut d = dst.dst;
    let mut end = dst.end;
    while i + 64 <= len {
        if (end as usize - d as usize) < 144 {
            dst.dst = d;
            dst.grow(144);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `2 <= i` and `i + 64 <= len`, so `i-2..i+64` are all in bounds.
        let p = unsafe { ptr.add(i - 2) };
        let (b0, b1) = unsafe { (_mm512_loadu_si512(p.cast()), _mm512_loadu_si512(p.add(1).cast())) };

        let ascii = !_mm512_movepi8_mask(b0);
        if (ascii & LATIN_NFD_LANES) == LATIN_NFD_LANES && (ascii & 3) == 3 {
            // Pure ASCII 60 B block (and previous 2 bytes were ASCII, so no straddling char):
            // single direct 64 B store without permutes or `pdep`.
            unsafe {
                _mm512_storeu_si512(d.cast(), _mm512_loadu_si512(p.add(2).cast()));
                d = d.add(LATIN_NFD_STRIDE);
            }
            i += LATIN_NFD_STRIDE;
            continue;
        }
        let m_c3 = _mm512_cmpeq_epi8_mask(b0, c_c3);
        let m_c45 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(b0, c_fe), c_c4);
        let m_lat = m_c3 | m_c45;
        let leads = _mm512_cmpge_epu8_mask(b0, c_c0);
        let copyable = !ascii & !_mm512_mask_bitshuffle_epi64_mask(leads, hot_bits, b0);

        // Vietnamese `E1 BA A0..E1 BB B9` (90 chars) and `C6 A0/A1/AF/B0` (`Ơ ơ Ư ư`, 4 chars).
        // `b2` is only loaded when an `E1 BA/BB` lead pair actually appears (zero cost on European Latin).
        let m_e1 = _mm512_cmpeq_epi8_mask(b0, c_e1);
        let m_vi_b1 = if m_e1 != 0 {
            _mm512_mask_cmpeq_epi8_mask(m_e1, _mm512_and_si512(b1, c_fe), c_ba)
        } else {
            0
        };
        let (b2, vi_idx, m_vi) = if m_vi_b1 != 0 {
            let b2 = unsafe { _mm512_loadu_si512(p.add(2).cast()) };
            let vi_idx = _mm512_sub_epi8(
                _mm512_or_si512(
                    _mm512_and_si512(_mm512_slli_epi16::<5>(b1), c_20),
                    _mm512_and_si512(_mm512_srli_epi16::<1>(b2), c_1f),
                ),
                bv(16),
            );
            let m_vi = _mm512_mask_cmplt_epu8_mask(m_vi_b1, vi_idx, bv(45));
            (b2, vi_idx, m_vi)
        } else {
            (_mm512_setzero_si512(), _mm512_setzero_si512(), 0)
        };
        let m_c6 = _mm512_cmpeq_epi8_mask(b0, c_c6);
        let (m_horn_o, m_horn_u) = if m_c6 != 0 {
            (
                _mm512_mask_cmpeq_epi8_mask(m_c6, _mm512_and_si512(b1, c_fe), bv(0xA0)),
                _mm512_mask_cmpeq_epi8_mask(m_c6, b1, bv(0xAF)) | _mm512_mask_cmpeq_epi8_mask(m_c6, b1, bv(0xB0)),
            )
        } else {
            (0, 0)
        };
        let m_horn = m_horn_o | m_horn_u;

        let idx45 = _mm512_or_si512(
            _mm512_and_si512(b1, c_3f),
            _mm512_and_si512(_mm512_slli_epi16::<6>(b0), c_40),
        );
        let base = _mm512_mask_permutexvar_epi8(_mm512_permutex2var_epi8(base_c4, idx45, base_c5), m_c3, b1, base_c3);
        let mark = _mm512_mask_permutexvar_epi8(_mm512_permutex2var_epi8(mark_c4, idx45, mark_c5), m_c3, b1, mark_c3);
        let is_dec = m_lat & _mm512_movepi8_mask(mark);
        let bad_compat = if COMPAT {
            _mm512_mask_cmpeq_epi8_mask(m_lat, mark, c_01)
        } else {
            0
        };
        let bad = !(ascii | copyable | (m_lat & !bad_compat) | m_vi | m_horn) & LATIN_NFD_LANES;
        let own = if bad == 0 {
            LATIN_NFD_LANES
        } else {
            LATIN_NFD_LANES & ((1u64 << bad.trailing_zeros()) - 1)
        };

        let mark_sh1 = _mm512_permutexvar_epi8(sh1, mark);
        let mut p0 = _mm512_mask_mov_epi8(_mm512_mask_mov_epi8(b0, is_dec, base), is_dec << 1, mark_sh1);
        let mut insert_cc = is_dec;

        if m_vi != 0 {
            let vi_base_tbl = unsafe { _mm512_load_si512(VIET_NFD_BASE.0.as_ptr().cast()) };
            let vi_m1_tbl = unsafe { _mm512_load_si512(VIET_NFD_M1.0.as_ptr().cast()) };
            let vi_m2_tbl = unsafe { _mm512_load_si512(VIET_NFD_M2.0.as_ptr().cast()) };
            let vi_base = _mm512_or_si512(
                _mm512_permutexvar_epi8(vi_idx, vi_base_tbl),
                _mm512_and_si512(_mm512_slli_epi16::<5>(b2), c_20),
            );
            let vi_m1 = _mm512_permutexvar_epi8(vi_idx, vi_m1_tbl);
            let vi_m2 = _mm512_permutexvar_epi8(vi_idx, vi_m2_tbl);
            let is_vi5 = _mm512_mask_cmpneq_epi8_mask(m_vi, vi_m1, c_cc);
            p0 = _mm512_mask_mov_epi8(p0, m_vi, vi_base);
            p0 = _mm512_mask_mov_epi8(p0, m_vi << 1, _mm512_permutexvar_epi8(sh1, vi_m1));
            p0 = _mm512_mask_mov_epi8(p0, m_vi << 2, _mm512_permutexvar_epi8(sh2, vi_m2));
            insert_cc |= is_vi5 | (is_vi5 << 1);
        }
        if m_horn != 0 {
            let o_ch = _mm512_mask_blend_epi8(_mm512_test_epi8_mask(b1, c_01), bv(b'O'), bv(b'o'));
            let u_ch = _mm512_mask_blend_epi8(_mm512_cmpeq_epi8_mask(b1, bv(0xB0)), bv(b'U'), bv(b'u'));
            let horn_base = _mm512_mask_blend_epi8(m_horn_u, o_ch, u_ch);
            p0 = _mm512_mask_mov_epi8(p0, m_horn, horn_base);
            p0 = _mm512_mask_mov_epi8(p0, m_horn << 1, bv(0x9B));
            insert_cc |= m_horn;
        }

        for (seg, sidx) in [(0usize, seg_idx0), (1usize, seg_idx1)] {
            let sh = 2 + 30 * seg;
            let m_own = (own >> sh) & 0x3FFF_FFFF;
            let m_dec = ((insert_cc & own) >> sh) & 0x3FFF_FFFF;
            let keep = _pdep_u64(m_own, 0x5555_5555_5555_5555) | _pdep_u64(m_dec, 0xAAAA_AAAA_AAAA_AAAA);
            let o = _mm512_permutex2var_epi8(p0, sidx, c_cc);
            unsafe {
                _mm512_storeu_si512(d.cast(), _mm512_maskz_compress_epi8(keep, o));
                d = d.add(keep.count_ones() as usize);
            }
        }

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 2;
            break;
        }
        i += LATIN_NFD_STRIDE;
    }

    (i, d) = unsafe { latin_nfd_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

const LATIN_NFC_STRIDE: usize = 56;
const LATIN_NFC_OWN: u64 = ((1u64 << 56) - 1) << 2;
const LATIN_NFC_CAND: u64 = ((1u64 << 58) - 1) << 1;

static LATIN_NFC_SH_DN1: [u8; 64] = {
    let mut a = [0u8; 64];
    let mut j = 0usize;
    while j < 64 {
        a[j] = if j < 63 { (j + 1) as u8 } else { 63 };
        j += 1;
    }
    a
};

/// Zero-gather fixed-stride AVX-512 VBMI2 Latin + Vietnamese (`ASCII + CC [ + CC ] -> C3..C6 / E1 BA..BB`)
/// `NFD -> NFC/NFKC` streaming kernel: 56 B/iter using the 128-slot displacement perfect hash for all
/// 99 one-mark pairs (`3 B -> 2 B` or `3 B -> 3 B`) plus the algebraic 2-mark Vietnamese path
/// (`5 B -> 3 B` for all 60 syllables in `U+1EA4..=U+1EF1`), contracting through one `vpcompressb`.
///
/// # Safety
/// Caller must guarantee `AVX-512 BITALG + VBMI2 + POPCNT`, `*idx >= 3`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vbmi2,popcnt")]
pub(crate) unsafe fn stream_latin_nfc_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 3 || i >= len || unsafe { *ptr.add(i) } == 0xCC {
        return;
    }

    let hot_bits = _mm512_set1_epi64((if COMPAT { HOT_BITS_NFKC } else { HOT_BITS_NFC }) as i64);
    let g_vec = unsafe { _mm512_load_si512(LATIN_NFC_G.0.as_ptr().cast()) };
    let ver_lo = unsafe { _mm512_load_si512(LATIN_NFC_VER.0.as_ptr().cast()) };
    let ver_hi = unsafe { _mm512_load_si512(LATIN_NFC_VER.0.as_ptr().add(64).cast()) };
    let o0_lo = unsafe { _mm512_load_si512(LATIN_NFC_O0.0.as_ptr().cast()) };
    let o0_hi = unsafe { _mm512_load_si512(LATIN_NFC_O0.0.as_ptr().add(64).cast()) };
    let o1_lo = unsafe { _mm512_load_si512(LATIN_NFC_O1.0.as_ptr().cast()) };
    let o1_hi = unsafe { _mm512_load_si512(LATIN_NFC_O1.0.as_ptr().add(64).cast()) };
    let sh_dn1 = unsafe { _mm512_loadu_si512(LATIN_NFC_SH_DN1.as_ptr().cast()) };
    let sh_up1 = unsafe { _mm512_loadu_si512(HANGUL_NFD_SH1.as_ptr().cast()) };

    let bv = |x: u8| _mm512_set1_epi8(x as i8);
    let c_c0 = bv(0xC0);
    let c_cc = bv(0xCC);
    let c_df = bv(0xDF);
    let c_41 = bv(0x41);
    let c_1a = bv(26);
    let c_1f = bv(0x1F);
    let c_20 = bv(0x20);
    let c_3f = bv(0x3F);
    let c_40 = bv(0x40);
    let c_7f = bv(0x7F);
    let c_80 = bv(0x80);
    let c_c3 = bv(0xC3);
    let c_e1 = bv(0xE1);
    let c_ba = bv(0xBA);
    let c_01 = bv(1);

    let mut d = dst.dst;
    let mut end = dst.end;
    while i + 65 <= len {
        if (end as usize - d as usize) < 64 {
            dst.dst = d;
            dst.grow(64);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `3 <= i` and `i + 65 <= len`, so `i-3..i+65` are all in bounds.
        let p = unsafe { ptr.add(i - 3) };
        let (pm1, v, p1) = unsafe {
            (
                _mm512_loadu_si512(p.cast()),
                _mm512_loadu_si512(p.add(1).cast()),
                _mm512_loadu_si512(p.add(2).cast()),
            )
        };

        let ascii = !_mm512_movepi8_mask(v);
        let is_cc = _mm512_cmpeq_epi8_mask(v, c_cc);
        let leads = _mm512_cmpge_epu8_mask(v, c_c0);
        let copyable = !ascii & !_mm512_mask_bitshuffle_epi64_mask(leads, hot_bits, v);
        let prev_alpha = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(_mm512_and_si512(pm1, c_df), c_41), c_1a);
        let is_lower = _mm512_test_epi8_mask(pm1, c_20);

        // 128-slot perfect displacement hash across all 64 lanes simultaneously (zero gather!).
        let g = _mm512_permutexvar_epi8(p1, g_vec);
        let slot = _mm512_and_si512(_mm512_add_epi8(g, _mm512_and_si512(pm1, c_1f)), c_7f);
        let vm = _mm512_permutex2var_epi8(ver_lo, slot, ver_hi);
        let m_idx = _mm512_and_si512(p1, c_3f);
        let forbid = _mm512_mask_blend_epi8(is_lower, c_80, c_40);
        let ver_ok = _mm512_cmpeq_epi8_mask(_mm512_and_si512(vm, c_3f), m_idx) & !_mm512_test_epi8_mask(vm, forbid);

        let bad_all = !(ascii | copyable | is_cc);
        let m_cc2_raw = is_cc & (is_cc >> 2);
        let is_cc1 = is_cc & !m_cc2_raw & !(m_cc2_raw << 2);

        let (bad_cc2, m_comp2_raw, v2_b1, v2_b2) = if m_cc2_raw != 0 {
            let p3 = unsafe { _mm512_loadu_si512(p.add(4).cast()) };
            let c_a3 = bv(0xA3);
            let c_9b = bv(0x9B);
            let is_dot1 = _mm512_mask_cmpeq_epi8_mask(m_cc2_raw, p1, c_a3);
            let is_horn1 = _mm512_mask_cmpeq_epi8_mask(m_cc2_raw, p1, c_9b);
            let bad_ord = _mm512_mask_cmpeq_epi8_mask(is_dot1, p3, c_9b)
                | _mm512_mask_cmpeq_epi8_mask(m_cc2_raw & !is_dot1 & !is_horn1, p3, c_a3);
            let shape = _mm512_mask_blend_epi8(is_dot1, p1, p3);
            let tone = _mm512_mask_blend_epi8(is_dot1, p3, p1);
            let vid = _mm512_permutexvar_epi8(_mm512_and_si512(pm1, c_1f), unsafe {
                _mm512_load_si512(VIET_VOWEL_ID.0.as_ptr().cast())
            });
            let sid = _mm512_permutexvar_epi8(_mm512_and_si512(shape, c_3f), unsafe {
                _mm512_load_si512(VIET_SHAPE_ID.0.as_ptr().cast())
            });
            let toff = _mm512_permutexvar_epi8(_mm512_and_si512(tone, c_3f), unsafe {
                _mm512_load_si512(VIET_TONE_OFF.0.as_ptr().cast())
            });
            let key = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi16::<2>(sid), bv(0x0C)), vid);
            let bu = _mm512_permutexvar_epi8(key, unsafe { _mm512_load_si512(VIET_2M_BASE_U.0.as_ptr().cast()) });
            let any_inv = _mm512_movepi8_mask(_mm512_or_si512(_mm512_or_si512(vid, sid), _mm512_or_si512(toff, bu)));
            let ok_2m = m_cc2_raw & prev_alpha & !bad_ord & !any_inv;
            let u = _mm512_add_epi8(_mm512_add_epi8(bu, toff), _mm512_maskz_mov_epi8(is_lower, c_01));
            let b1 = _mm512_mask_add_epi8(c_ba, _mm512_cmpge_epu8_mask(u, c_40), c_ba, c_01);
            let b2 = _mm512_or_si512(_mm512_and_si512(u, c_3f), c_80);
            let bad2 = m_cc2_raw & (!ok_2m | (is_cc >> 4) | (m_cc2_raw << 2) | (bad_all >> 4));
            (bad2, m_cc2_raw & !bad2, b1, b2)
        } else {
            (0, 0, _mm512_setzero_si512(), _mm512_setzero_si512())
        };

        let bad_cc1 = is_cc1 & (!prev_alpha | !ver_ok | (bad_all >> 2));
        let bad_cc = bad_cc1 | bad_cc2;
        let bad = (bad_all | bad_cc | (bad_cc >> 1)) & LATIN_NFC_OWN;

        let mut own = if bad == 0 {
            LATIN_NFC_OWN
        } else {
            LATIN_NFC_OWN & ((1u64 << bad.trailing_zeros()) - 1)
        };
        let mut stride_adv = LATIN_NFC_STRIDE;
        // Never split a 5-byte 2-mark Vietnamese cluster (`[k-1..=k+3]`) across the end of `own` (lane 57).
        let straddle2 = m_comp2_raw & (0x1Fu64 << 55);
        if bad == 0 && straddle2 != 0 {
            let cut = 55 + (straddle2 >> 55).trailing_zeros() as usize - 1;
            if cut <= 57 {
                own = LATIN_NFC_OWN & ((1u64 << cut) - 1);
                stride_adv = cut - 2;
            }
        }
        let m_comp1 = (is_cc1 & !bad_cc1) & LATIN_NFC_CAND;
        let m_comp2 = m_comp2_raw & own;

        let o0 = _mm512_permutex2var_epi8(o0_lo, slot, o0_hi);
        let o1_u = _mm512_permutex2var_epi8(o1_lo, slot, o1_hi);
        let is_c3 = _mm512_cmpeq_epi8_mask(o0, c_c3);
        let is_1m_3b = m_comp1 & _mm512_cmplt_epu8_mask(o0, c_c0);
        let m_comp1_2b = m_comp1 & !is_1m_3b;
        let delta = _mm512_mask_blend_epi8(is_c3, c_01, c_20);
        let o1 = _mm512_mask_add_epi8(o1_u, is_lower, o1_u, delta);
        let o0_dn1 = _mm512_permutexvar_epi8(sh_dn1, o0);

        let mut out = _mm512_mask_mov_epi8(_mm512_mask_mov_epi8(v, m_comp1_2b >> 1, o0_dn1), m_comp1_2b, o1);
        let mut drop = m_comp1_2b << 1;

        if is_1m_3b != 0 {
            out = _mm512_mask_mov_epi8(out, is_1m_3b >> 1, c_e1);
            out = _mm512_mask_mov_epi8(out, is_1m_3b, o0);
            out = _mm512_mask_mov_epi8(out, is_1m_3b << 1, _mm512_permutexvar_epi8(sh_up1, o1));
        }
        if m_comp2 != 0 {
            out = _mm512_mask_mov_epi8(out, m_comp2 >> 1, c_e1);
            out = _mm512_mask_mov_epi8(out, m_comp2, v2_b1);
            out = _mm512_mask_mov_epi8(out, m_comp2 << 1, _mm512_permutexvar_epi8(sh_up1, v2_b2));
            drop |= (m_comp2 << 2) | (m_comp2 << 3);
        }

        let keep = own & !drop;
        unsafe {
            _mm512_storeu_si512(d.cast(), _mm512_maskz_compress_epi8(keep, out));
            d = d.add(keep.count_ones() as usize);
        }

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 2;
            break;
        }
        i += stride_adv;
    }

    (i, d) = unsafe { latin_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

const GREEK_NFD_STRIDE: usize = 60;
const GREEK_NFD_LANES: u64 = ((1u64 << 60) - 1) << 1;

const fn greek_nfd_seg_idx(seg: usize) -> [u8; 64] {
    let mut a = [0u8; 64];
    let mut j = 0usize;
    while j < 60 {
        let src = 1 + 30 * seg + j / 2;
        a[j] = if j % 2 == 0 { src as u8 } else { (64 + src) as u8 };
        j += 1;
    }
    a
}
static GREEK_NFD_IDX: [[u8; 64]; 2] = [greek_nfd_seg_idx(0), greek_nfd_seg_idx(1)];

static GREEK_NFC_SH_DN2: [u8; 64] = {
    let mut a = [0u8; 64];
    let mut j = 0usize;
    while j < 64 {
        a[j] = if j < 62 { (j + 2) as u8 } else { 63 };
        j += 1;
    }
    a
};

/// Fixed-stride AVX-512 VBMI2 Greek (`CE/CF` = `U+0380..=U+03FF`) `NFC -> NFD/NFKD` streaming
/// kernel: 60 B/iter, expanding every simple accented Greek vowel `2 B -> 4 B`
/// (`[out_b0, base_b1, 0xCC, 0x81/0x88]`) via 2× `vpermt2b + pdep + vpcompressb`.
///
/// # Safety
/// Caller must guarantee `AVX-512 BITALG + VBMI2 + BMI2 + POPCNT`, `*idx >= 1`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vbmi2,bmi2,popcnt")]
pub(crate) unsafe fn stream_greek_nfd_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 1 {
        return;
    }

    let hot_bits = _mm512_set1_epi64((if COMPAT { HOT_BITS_NFKD } else { HOT_BITS_NFD }) as i64);
    let sh1 = unsafe { _mm512_loadu_si512(HANGUL_NFD_SH1.as_ptr().cast()) };
    let meta_lo = unsafe { _mm512_load_si512(GREEK_NFD_META.0.as_ptr().cast()) };
    let meta_hi = unsafe { _mm512_load_si512(GREEK_NFD_META.0.as_ptr().add(64).cast()) };
    let b1_lo = unsafe { _mm512_load_si512(GREEK_NFD_B1.0.as_ptr().cast()) };
    let b1_hi = unsafe { _mm512_load_si512(GREEK_NFD_B1.0.as_ptr().add(64).cast()) };
    let seg_idx0 = unsafe { _mm512_loadu_si512(GREEK_NFD_IDX[0].as_ptr().cast()) };
    let seg_idx1 = unsafe { _mm512_loadu_si512(GREEK_NFD_IDX[1].as_ptr().cast()) };

    let bv = |x: u8| _mm512_set1_epi8(x as i8);
    let c_c0 = bv(0xC0);
    let c_ce = bv(0xCE);
    let c_cf = bv(0xCF);
    let c_fe = bv(0xFE);
    let c_3f = bv(0x3F);
    let c_40 = bv(0x40);
    let c_bf = bv(0xBF);
    let c_cc = bv(0xCC);
    let bad_mask_v = bv(if COMPAT { 3 } else { 2 });

    let mut d = dst.dst;
    let mut end = dst.end;
    while i + 64 <= len {
        if (end as usize - d as usize) < 144 {
            dst.dst = d;
            dst.grow(144);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `1 <= i` and `i + 64 <= len`, so `i-1..i+64` are all in bounds.
        let (b0, b1) = unsafe {
            let p = ptr.add(i - 1);
            (_mm512_loadu_si512(p.cast()), _mm512_loadu_si512(p.add(1).cast()))
        };

        let ascii = !_mm512_movepi8_mask(b0);
        let m_grk = _mm512_cmpeq_epi8_mask(_mm512_and_si512(b0, c_fe), c_ce);
        let leads = _mm512_cmpge_epu8_mask(b0, c_c0);
        let copyable = !ascii & !_mm512_mask_bitshuffle_epi64_mask(leads, hot_bits, b0);

        let gidx = _mm512_or_si512(
            _mm512_and_si512(b1, c_3f),
            _mm512_and_si512(_mm512_slli_epi16::<6>(b0), c_40),
        );
        let meta = _mm512_maskz_permutex2var_epi8(m_grk, meta_lo, gidx, meta_hi);
        let base_b1 = _mm512_permutex2var_epi8(b1_lo, gidx, b1_hi);
        let is_dec = m_grk & _mm512_movepi8_mask(meta);
        let bad_grk = (m_grk & !is_dec) & _mm512_test_epi8_mask(meta, bad_mask_v);

        let bad = !(ascii | copyable | (m_grk & !bad_grk)) & GREEK_NFD_LANES;
        let own = if bad == 0 {
            GREEK_NFD_LANES
        } else {
            GREEK_NFD_LANES & ((1u64 << bad.trailing_zeros()) - 1)
        };

        let is_cf = _mm512_test_epi8_mask(meta, c_40);
        let out_b0 = _mm512_mask_blend_epi8(is_cf, c_ce, c_cf);
        let mark = _mm512_and_si512(meta, c_bf);
        let mark_sh1 = _mm512_permutexvar_epi8(sh1, mark);

        let even_v = _mm512_mask_mov_epi8(_mm512_mask_mov_epi8(b0, is_dec, out_b0), is_dec << 1, c_cc);
        let odd_v = _mm512_mask_mov_epi8(base_b1, is_dec << 1, mark_sh1);
        let ins_mask = (is_dec | (is_dec << 1)) & own;

        for (seg, sidx) in [(0usize, seg_idx0), (1usize, seg_idx1)] {
            let sh = 1 + 30 * seg;
            let m_own = (own >> sh) & 0x3FFF_FFFF;
            let m_ins = (ins_mask >> sh) & 0x3FFF_FFFF;
            let keep = _pdep_u64(m_own, 0x5555_5555_5555_5555) | _pdep_u64(m_ins, 0xAAAA_AAAA_AAAA_AAAA);
            let o = _mm512_permutex2var_epi8(even_v, sidx, odd_v);
            unsafe {
                _mm512_storeu_si512(d.cast(), _mm512_maskz_compress_epi8(keep, o));
                d = d.add(keep.count_ones() as usize);
            }
        }

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 1;
            break;
        }
        i += GREEK_NFD_STRIDE;
    }

    (i, d) = unsafe { greek_nfd_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

const GREEK_NFC_STRIDE: usize = 58;
const GREEK_NFC_OWN: u64 = ((1u64 << 58) - 1) << 2;
const GREEK_NFC_CAND: u64 = ((1u64 << 61) - 1) << 1;

/// Fixed-stride AVX-512 VBMI2 Greek (`CE/CF xx + CC 81/88 -> CE/CF yy`) `NFD -> NFC/NFKC`
/// streaming kernel: 58 B/iter via 2× `vpermt2b` + a single `vpcompressb` store.
///
/// # Safety
/// Caller must guarantee `AVX-512 BITALG + VBMI2 + POPCNT`, `*idx >= 4`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vbmi2,popcnt")]
pub(crate) unsafe fn stream_greek_nfc_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 4 || i >= len || unsafe { *ptr.add(i) } == 0xCC {
        return;
    }

    let hot_bits = _mm512_set1_epi64((if COMPAT { HOT_BITS_NFKC } else { HOT_BITS_NFC }) as i64);
    let meta_lo = unsafe { _mm512_load_si512(GREEK_NFD_META.0.as_ptr().cast()) };
    let meta_hi = unsafe { _mm512_load_si512(GREEK_NFD_META.0.as_ptr().add(64).cast()) };
    let c81_lo = unsafe { _mm512_load_si512(GREEK_NFC_81.0.as_ptr().cast()) };
    let c81_hi = unsafe { _mm512_load_si512(GREEK_NFC_81.0.as_ptr().add(64).cast()) };
    let c88_lo = unsafe { _mm512_load_si512(GREEK_NFC_88.0.as_ptr().cast()) };
    let c88_hi = unsafe { _mm512_load_si512(GREEK_NFC_88.0.as_ptr().add(64).cast()) };
    let sh_dn1 = unsafe { _mm512_loadu_si512(LATIN_NFC_SH_DN1.as_ptr().cast()) };
    let sh_dn2 = unsafe { _mm512_loadu_si512(GREEK_NFC_SH_DN2.as_ptr().cast()) };

    let bv = |x: u8| _mm512_set1_epi8(x as i8);
    let c_c0 = bv(0xC0);
    let c_cc = bv(0xCC);
    let c_ce = bv(0xCE);
    let c_cf = bv(0xCF);
    let c_fe = bv(0xFE);
    let c_3f = bv(0x3F);
    let c_40 = bv(0x40);
    let c_bf = bv(0xBF);
    let c_81 = bv(0x81);
    let c_88 = bv(0x88);
    let bad_mask_v = bv(if COMPAT { 3 } else { 2 });

    let mut d = dst.dst;
    let mut end = dst.end;
    while i + 64 <= len {
        if (end as usize - d as usize) < 64 {
            dst.dst = d;
            dst.grow(64);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `4 <= i` and `i + 64 <= len`, so `i-4..i+63` are all in bounds.
        let (pm2, pm1, v, p1) = unsafe {
            let p = ptr.add(i - 4);
            (
                _mm512_loadu_si512(p.cast()),
                _mm512_loadu_si512(p.add(1).cast()),
                _mm512_loadu_si512(p.add(2).cast()),
                _mm512_loadu_si512(p.add(3).cast()),
            )
        };

        let ascii = !_mm512_movepi8_mask(v);
        let is_cc = _mm512_cmpeq_epi8_mask(v, c_cc);
        let m_grk = _mm512_cmpeq_epi8_mask(_mm512_and_si512(v, c_fe), c_ce);
        let leads = _mm512_cmpge_epu8_mask(v, c_c0);
        let copyable = !ascii & !_mm512_mask_bitshuffle_epi64_mask(leads, hot_bits, v);

        // Check `CE/CF` lanes for calm Greek (all entries where `meta` is neither 2 nor [if COMPAT] 1).
        let gidx_cur = _mm512_or_si512(
            _mm512_and_si512(p1, c_3f),
            _mm512_and_si512(_mm512_slli_epi16::<6>(v), c_40),
        );
        let cur_meta = _mm512_maskz_permutex2var_epi8(m_grk, meta_lo, gidx_cur, meta_hi);
        let cur_is_dec = _mm512_movepi8_mask(cur_meta);
        let grk_ok = m_grk & (cur_is_dec | !_mm512_test_epi8_mask(cur_meta, bad_mask_v));

        // Check `CC 81` / `CC 88` preceded by `CE/CF` (`pm2, pm1`).
        let prev_grk = _mm512_mask_cmpeq_epi8_mask(is_cc, _mm512_and_si512(pm2, c_fe), c_ce);
        let is_81 = _mm512_mask_cmpeq_epi8_mask(prev_grk, p1, c_81);
        let is_88 = _mm512_mask_cmpeq_epi8_mask(prev_grk, p1, c_88);
        let pidx = _mm512_or_si512(
            _mm512_and_si512(pm1, c_3f),
            _mm512_and_si512(_mm512_slli_epi16::<6>(pm2), c_40),
        );
        let val81 = _mm512_maskz_permutex2var_epi8(is_81, c81_lo, pidx, c81_hi);
        let val88 = if is_88 != 0 {
            _mm512_maskz_permutex2var_epi8(is_88, c88_lo, pidx, c88_hi)
        } else {
            _mm512_setzero_si512()
        };
        let val = _mm512_or_si512(val81, val88);
        let comp_ok = _mm512_movepi8_mask(val);

        let bad_all = !(ascii | copyable | grk_ok | is_cc);
        let bad_cc = is_cc & (!comp_ok | (is_cc << 2) | (is_cc >> 2) | (bad_all >> 2));
        let bad = (bad_all | bad_cc | (bad_cc >> 1) | (bad_cc >> 2)) & GREEK_NFC_OWN;
        let m_comp = (is_cc & !bad_cc) & GREEK_NFC_CAND;

        let out_b0 = _mm512_mask_blend_epi8(_mm512_test_epi8_mask(val, c_40), c_ce, c_cf);
        let out_b1 = _mm512_and_si512(val, c_bf);
        let out_b0_dn2 = _mm512_permutexvar_epi8(sh_dn2, out_b0);
        let out_b1_dn1 = _mm512_permutexvar_epi8(sh_dn1, out_b1);

        let out = _mm512_mask_mov_epi8(
            _mm512_mask_mov_epi8(v, m_comp >> 2, out_b0_dn2),
            m_comp >> 1,
            out_b1_dn1,
        );
        let own = if bad == 0 {
            GREEK_NFC_OWN
        } else {
            GREEK_NFC_OWN & ((1u64 << bad.trailing_zeros()) - 1)
        };
        let keep = own & !(m_comp | (m_comp << 1));
        unsafe {
            _mm512_storeu_si512(d.cast(), _mm512_maskz_compress_epi8(keep, out));
            d = d.add(keep.count_ones() as usize);
        }

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 2;
            break;
        }
        i += GREEK_NFC_STRIDE;
    }

    (i, d) = unsafe { greek_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

const ARABIC_NFC_STRIDE: usize = 58;
const ARABIC_NFC_OWN: u64 = ((1u64 << 58) - 1) << 2;
const ARABIC_NFC_CAND: u64 = ((1u64 << 61) - 1) << 1;

/// Fixed-stride AVX-512 VBMI2 Arabic (`D8 A7 + D9 93..95 -> D8 A2/A3/A5`, `D9 88/8A + D9 94 -> D8 A4/A6`)
/// `NFD -> NFC/NFKC` streaming kernel: 58 B/iter with zero table loads (pure register ALU + `vpcompressb`).
///
/// # Safety
/// Caller must guarantee `AVX-512 BITALG + VBMI2 + POPCNT`, `*idx >= 4`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vbmi2,popcnt")]
pub(crate) unsafe fn stream_arabic_nfc_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 4 || i + 1 >= len {
        return;
    }
    if unsafe { *ptr.add(i) == 0xD9 && (*ptr.add(i + 1)).wrapping_sub(0x93) <= 2 } {
        return;
    }

    let hot_bits = _mm512_set1_epi64((if COMPAT { HOT_BITS_NFKC } else { HOT_BITS_NFC }) as i64);
    let sh_dn1 = unsafe { _mm512_loadu_si512(LATIN_NFC_SH_DN1.as_ptr().cast()) };

    let bv = |x: u8| _mm512_set1_epi8(x as i8);
    let c_c0 = bv(0xC0);
    let c_d8 = bv(0xD8);
    let c_d9 = bv(0xD9);
    let c_8b = bv(0x8B);
    let c_90 = bv(0x90);
    let c_93 = bv(0x93);
    let c_94 = bv(0x94);
    let c_95 = bv(0x95);
    let c_a0 = bv(0xA0);
    let c_a7 = bv(0xA7);
    let c_88 = bv(0x88);
    let c_fd = bv(0xFD);
    let c_01 = bv(1);
    let c_02 = bv(2);
    let c_0a = bv(10);
    let c_0f = bv(15);
    let c_1c = bv(0x1C);
    let c_25 = bv(37);

    let mut d = dst.dst;
    let mut end = dst.end;
    while i + 64 <= len {
        if (end as usize - d as usize) < 64 {
            dst.dst = d;
            dst.grow(64);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `4 <= i` and `i + 64 <= len`, so `i-4..i+63` are all in bounds.
        let (pm2, pm1, v, p1) = unsafe {
            let p = ptr.add(i - 4);
            (
                _mm512_loadu_si512(p.cast()),
                _mm512_loadu_si512(p.add(1).cast()),
                _mm512_loadu_si512(p.add(2).cast()),
                _mm512_loadu_si512(p.add(3).cast()),
            )
        };

        let ascii = !_mm512_movepi8_mask(v);
        let leads = _mm512_cmpge_epu8_mask(v, c_c0);
        let copyable = !ascii & !_mm512_mask_bitshuffle_epi64_mask(leads, hot_bits, v);
        let is_d8 = _mm512_cmpeq_epi8_mask(v, c_d8);
        let is_d9 = _mm512_cmpeq_epi8_mask(v, c_d9);
        let d8_ok = _mm512_mask_cmpgt_epu8_mask(is_d8, _mm512_sub_epi8(p1, c_90), c_0a);
        let d9_a0_af = _mm512_mask_cmple_epu8_mask(is_d9, _mm512_sub_epi8(p1, c_a0), c_0f);
        let d9_ok = if !COMPAT {
            _mm512_mask_cmpgt_epu8_mask(is_d9, _mm512_sub_epi8(p1, c_8b), c_25) | d9_a0_af
        } else {
            _mm512_mask_cmplt_epu8_mask(is_d9, p1, c_8b) | d9_a0_af
        };
        let is_mark = _mm512_mask_cmple_epu8_mask(is_d9, _mm512_sub_epi8(p1, c_93), c_02);

        let is_alef = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(is_mark, pm2, c_d8), pm1, c_a7);
        let is_94 = _mm512_mask_cmpeq_epi8_mask(is_mark, p1, c_94);
        let is_wy = _mm512_mask_cmpeq_epi8_mask(
            _mm512_mask_cmpeq_epi8_mask(is_94, pm2, c_d9),
            _mm512_and_si512(pm1, c_fd),
            c_88,
        );
        let comp_ok = is_alef | is_wy;

        let bad_all = !(ascii | copyable | d8_ok | d9_ok | is_mark);
        let bad_mark = is_mark & (!comp_ok | (is_mark << 2) | (is_mark >> 2) | (bad_all >> 2));
        let bad = (bad_all | bad_mark | (bad_mark << 1) | (bad_mark >> 1) | (bad_mark >> 2)) & ARABIC_NFC_OWN;
        let m_comp = (is_mark & !bad_mark) & ARABIC_NFC_CAND;

        let alef_base = _mm512_add_epi8(p1, c_0f);
        let alef_b1 = _mm512_mask_add_epi8(alef_base, _mm512_mask_cmpeq_epi8_mask(is_alef, p1, c_95), alef_base, c_01);
        let wy_b1 = _mm512_add_epi8(pm1, c_1c);
        let out_b1 = _mm512_mask_blend_epi8(is_alef, wy_b1, alef_b1);
        let out_b1_dn1 = _mm512_permutexvar_epi8(sh_dn1, out_b1);

        let out = _mm512_mask_mov_epi8(_mm512_mask_mov_epi8(v, m_comp >> 2, c_d8), m_comp >> 1, out_b1_dn1);
        let own = if bad == 0 {
            ARABIC_NFC_OWN
        } else {
            ARABIC_NFC_OWN & ((1u64 << bad.trailing_zeros()) - 1)
        };
        let keep = own & !(m_comp | (m_comp << 1));
        unsafe {
            _mm512_storeu_si512(d.cast(), _mm512_maskz_compress_epi8(keep, out));
            d = d.add(keep.count_ones() as usize);
        }

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 2;
            break;
        }
        i += ARABIC_NFC_STRIDE;
    }

    (i, d) = unsafe { arabic_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

const TAMIL_NFC_STRIDE: usize = 54;
const TAMIL_NFC_OWN: u64 = ((1u64 << 54) - 1) << 3;
const TAMIL_NFC_CAND: u64 = ((1u64 << 58) - 1) << 1;

/// Fixed-stride AVX-512 VBMI2 Tamil (`E0 AE/AF`) `NFD -> NFC/NFKC` streaming kernel:
/// 54 B/iter composing all 4 two-part Tamil vowels (`6 B -> 3 B`) with one `vpermb` + `vpaddb` +
/// `vpcompressb` while streaming standalone `ா` (`E0 AE BE`) and virama `்` (`E0 AF 8D`) inline.
///
/// # Safety
/// Caller must guarantee `AVX-512 BITALG + VBMI2 + POPCNT`, `*idx >= 6`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vbmi2,popcnt")]
pub(crate) unsafe fn stream_tamil_nfc_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 6 || i + 2 >= len {
        return;
    }
    unsafe {
        if *ptr.add(i) == 0xE0 {
            let b1 = *ptr.add(i + 1);
            let b2 = *ptr.add(i + 2);
            if (b1 == 0xAE && b2 == 0xBE) || (b1 == 0xAF && (b2 == 0x97 || b2 == 0x8D)) {
                return;
            }
        }
    }

    let hot_bits = _mm512_set1_epi64((if COMPAT { HOT_BITS_NFKC } else { HOT_BITS_NFC }) as i64);
    let sh_dn1 = unsafe { _mm512_loadu_si512(LATIN_NFC_SH_DN1.as_ptr().cast()) };

    let bv = |x: u8| _mm512_set1_epi8(x as i8);
    let c_c0 = bv(0xC0);
    let c_e0 = bv(0xE0);
    let c_ae = bv(0xAE);
    let c_af = bv(0xAF);
    let c_be = bv(0xBE);
    let c_8d = bv(0x8D);
    let c_97 = bv(0x97);
    let c_86 = bv(0x86);
    let c_8a = bv(0x8A);
    let c_92 = bv(0x92);
    let c_94 = bv(0x94);
    let c_01 = bv(1);
    let c_02 = bv(2);
    let c_04 = bv(4);
    let c_06 = bv(6);

    let mut d = dst.dst;
    let mut end = dst.end;
    while i + 64 <= len {
        if (end as usize - d as usize) < 64 {
            dst.dst = d;
            dst.grow(64);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `6 <= i` and `i + 64 <= len`, so `i-6..i+63` are all in bounds.
        let (pm3, pm2, pm1, v, p1, p2) = unsafe {
            let p = ptr.add(i - 6);
            (
                _mm512_loadu_si512(p.cast()),
                _mm512_loadu_si512(p.add(1).cast()),
                _mm512_loadu_si512(p.add(2).cast()),
                _mm512_loadu_si512(p.add(3).cast()),
                _mm512_loadu_si512(p.add(4).cast()),
                _mm512_loadu_si512(p.add(5).cast()),
            )
        };

        let ascii = !_mm512_movepi8_mask(v);
        let leads = _mm512_cmpge_epu8_mask(v, c_c0);
        let copyable = !ascii & !_mm512_mask_bitshuffle_epi64_mask(leads, hot_bits, v);

        let is_e0 = _mm512_cmpeq_epi8_mask(v, c_e0);
        let is_ae = _mm512_mask_cmpeq_epi8_mask(is_e0, p1, c_ae);
        let is_af = _mm512_mask_cmpeq_epi8_mask(is_e0, p1, c_af);
        let is_ta = is_ae | is_af;

        let is_aa = _mm512_mask_cmpeq_epi8_mask(is_ae, p2, c_be);
        let is_vir = _mm512_mask_cmpeq_epi8_mask(is_af, p2, c_8d);
        let is_au = _mm512_mask_cmpeq_epi8_mask(is_af, p2, c_97);
        let bad_all = !(ascii | copyable | is_ta);

        // Classify preceding character `(pm3, pm2, pm1)` at special mark lanes `(is_aa | is_vir | is_au)`.
        let spec = is_aa | is_vir | is_au;
        let prev_e0 = _mm512_mask_cmpeq_epi8_mask(spec, pm3, c_e0);
        let prev_ae = _mm512_mask_cmpeq_epi8_mask(prev_e0, pm2, c_ae);
        let prev_af = _mm512_mask_cmpeq_epi8_mask(prev_e0, pm2, c_af);
        let prev_decomp = _mm512_mask_cmpeq_epi8_mask(prev_ae, pm1, c_94)
            | _mm512_mask_cmple_epu8_mask(prev_af, _mm512_sub_epi8(pm1, c_8a), c_02);
        let prev_vir = _mm512_mask_cmpeq_epi8_mask(prev_af, pm1, c_8d);
        let prev_ascii = spec & !_mm512_movepi8_mask(pm1);
        let prev_safe_vir = prev_ascii | ((prev_ae | prev_af) & !prev_decomp & !prev_vir);

        let prev_e_ee = _mm512_mask_cmple_epu8_mask(prev_af, _mm512_sub_epi8(pm1, c_86), c_01);
        let prev_e = _mm512_mask_cmpeq_epi8_mask(prev_af, pm1, c_86);
        let prev_o = _mm512_mask_cmpeq_epi8_mask(prev_ae, pm1, c_92);

        let comp_aa = is_aa & prev_e_ee;
        let comp_o_au = is_au & prev_o;
        let comp_e_au = is_au & prev_e;
        let comp_raw = comp_aa | comp_o_au | comp_e_au;

        let next_special = bad_all | is_vir | is_aa | is_au;
        let bad_comp = comp_raw & (next_special >> 3);
        let bad_aa = (is_aa & !comp_aa) & !prev_safe_vir;
        let bad_au = is_au & !(comp_o_au | comp_e_au);
        let bad_vir = is_vir & (!prev_safe_vir | ((bad_all | is_vir) >> 3));
        let bad_m = bad_comp | bad_aa | bad_au | bad_vir;
        let bad = (bad_all
            | bad_m
            | (bad_m << 1)
            | (bad_m << 2)
            | (bad_m >> 1)
            | (bad_m >> 2)
            | (bad_m >> 3))
            & TAMIL_NFC_OWN;

        let m_comp = (comp_raw & !bad_comp) & TAMIL_NFC_CAND;
        let delta = _mm512_mask_mov_epi8(
            _mm512_mask_mov_epi8(_mm512_maskz_mov_epi8(comp_aa, c_04), comp_o_au, c_02),
            comp_e_au,
            c_06,
        );
        let delta_dn1 = _mm512_permutexvar_epi8(sh_dn1, delta);
        let out = _mm512_mask_add_epi8(v, m_comp >> 1, v, delta_dn1);

        let own = if bad == 0 {
            TAMIL_NFC_OWN
        } else {
            TAMIL_NFC_OWN & ((1u64 << bad.trailing_zeros()) - 1)
        };
        let keep = own & !(m_comp | (m_comp << 1) | (m_comp << 2));
        unsafe {
            _mm512_storeu_si512(d.cast(), _mm512_maskz_compress_epi8(keep, out));
            d = d.add(keep.count_ones() as usize);
        }

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 3;
            break;
        }
        i += TAMIL_NFC_STRIDE;
    }

    (i, d) = unsafe { tamil_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}
