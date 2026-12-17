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

/// Japanese Kana `NFC -> NFD/NFKD` streaming kernel (AVX-512):
/// classifies 60 B blocks of ASCII, Kanji (`E4..E9`), calm `E3 80..83` (+ `EF >= B9` for NFD),
/// and algebraic voiced Kana via 2× `vpermb`, copying clean stretches 60 B at a time and emitting
/// voiced Kana with a single 8 B unaligned store.
///
/// # Safety
/// Caller must guarantee `AVX-512F/BW/VL/VBMI` and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn stream_kana_nfd_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const LANES_60: u64 = (1u64 << 60) - 1;
    let b = |x: u8| _mm512_set1_epi8(x as i8);
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    let noncalm_tbl = unsafe { _mm512_load_si512(E3_NFD_NONCALM_ZMM.0.as_ptr().cast()) };
    let voiced_tbl = unsafe { _mm512_load_si512(E3_KANA_ALG_VOICED_ZMM.0.as_ptr().cast()) };
    let x = 0x8040_2010_0804_0201u64 as i64;
    let bit_lut = _mm512_setr_epi64(x, 0, x, 0, x, 0, x, 0);
    let compat_off = b(if COMPAT { 32 } else { 0 });

    let mut d = dst.dst;
    let mut end = dst.end;

    while i + 76 <= len {
        if (end as usize - d as usize) < 144 {
            dst.dst = d;
            dst.grow(144);
            d = dst.dst;
            end = dst.end;
        }
        let p = unsafe { ptr.add(i) };
        let v0 = unsafe { _mm512_loadu_si512(p.cast()) };
        let v1 = unsafe { _mm512_loadu_si512(p.add(1).cast()) };
        let v2 = unsafe { _mm512_loadu_si512(p.add(2).cast()) };

        let leads = _mm512_cmpge_epu8_mask(v0, b(0xC0)) & LANES_60;
        let kanji = _mm512_mask_cmple_epu8_mask(leads, _mm512_sub_epi8(v0, b(0xE4)), b(5));
        let ef_calm = if !COMPAT {
            _mm512_mask_cmpge_epu8_mask(_mm512_mask_cmpeq_epi8_mask(leads, v0, b(0xEF)), v1, b(0xB9))
        } else {
            0
        };
        let ef_fw = if COMPAT {
            let is_ef = _mm512_mask_cmpeq_epi8_mask(leads, v0, b(0xEF));
            let is_bc = _mm512_mask_cmpge_epu8_mask(_mm512_mask_cmpeq_epi8_mask(is_ef, v1, b(0xBC)), v2, b(0x81));
            let is_bd = _mm512_mask_cmple_epu8_mask(_mm512_mask_cmpeq_epi8_mask(is_ef, v1, b(0xBD)), v2, b(0x9E));
            is_bc | is_bd
        } else {
            0
        };
        let e3 = _mm512_mask_cmpeq_epi8_mask(leads, v0, b(0xE3));
        if (leads & !kanji & !ef_calm & !ef_fw & !e3) != 0 {
            break;
        }

        let mut voiced = 0u64;
        let mut han = 0u64;
        let mut sp_3000 = 0u64;
        if e3 != 0 {
            let e3_cjk_a = _mm512_mask_cmpge_epu8_mask(e3, v1, b(0x90));
            let e3_chk = e3 ^ e3_cjk_a;
            if e3_chk != 0 {
                let sub = _mm512_sub_epi8(v1, b(0x80));
                if _mm512_mask_cmpgt_epu8_mask(e3_chk, sub, b(3)) != 0 {
                    break;
                }
                let marks = _mm512_mask_cmple_epu8_mask(
                    _mm512_mask_cmpeq_epi8_mask(e3_chk, v1, b(0x82)),
                    _mm512_sub_epi8(v2, b(0x99)),
                    b(1),
                );
                if marks != 0 {
                    break;
                }
                if COMPAT {
                    sp_3000 =
                        _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(e3_chk, v1, b(0x80)), v2, b(0x80));
                }
                let idx = _mm512_or_si512(
                    _mm512_and_si512(_mm512_slli_epi16(sub, 3), b(0x18)),
                    _mm512_and_si512(_mm512_srli_epi16(v2, 3), b(7)),
                );
                let bmsk = _mm512_shuffle_epi8(bit_lut, _mm512_and_si512(v2, b(7)));
                let noncalm = _mm512_mask_test_epi8_mask(
                    e3_chk,
                    _mm512_permutexvar_epi8(_mm512_or_si512(idx, compat_off), noncalm_tbl),
                    bmsk,
                );
                voiced = _mm512_mask_test_epi8_mask(e3_chk, _mm512_permutexvar_epi8(idx, voiced_tbl), bmsk);
                if (noncalm & !voiced & !sp_3000) != 0 {
                    break;
                }
                if voiced != 0 {
                    han = _mm512_mask_test_epi8_mask(
                        voiced,
                        _mm512_permutexvar_epi8(_mm512_or_si512(idx, b(32)), voiced_tbl),
                        bmsk,
                    );
                }
            }
        }

        let fw = ef_fw | sp_3000;
        let hot = voiced | fw;
        let stride = if (hot & (3u64 << 58)) != 0 {
            58 + (hot >> 58).trailing_zeros() as usize
        } else {
            60
        };
        let win = (1u64 << stride) - 1;
        let hot_w = hot & win;

        if hot_w == 0 {
            unsafe { _mm512_storeu_si512(d.cast(), v0) };
            d = unsafe { d.add(stride) };
            i += stride;
            continue;
        }

        let mut prev = 0usize;
        let mut vm = hot_w;
        while vm != 0 {
            let tz = vm.trailing_zeros() as usize;
            vm &= vm - 1;
            let run = tz - prev;
            if run != 0 {
                unsafe {
                    if run <= 16 {
                        (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                    } else {
                        core::ptr::copy_nonoverlapping(p.add(prev), d, run);
                    }
                    d = d.add(run);
                }
            }
            let b1 = unsafe { *p.add(tz + 1) };
            let b2 = unsafe { *p.add(tz + 2) };
            if COMPAT && ((fw >> tz) & 1) != 0 {
                let ascii = if unsafe { *p.add(tz) } == 0xE3 {
                    0x20u8
                } else {
                    ((b1 << 6) | (b2 & 0x3F)).wrapping_add(0x20)
                };
                unsafe {
                    *d = ascii;
                    d = d.add(1);
                }
                prev = tz + 3;
                continue;
            }
            let delta = 1u8 + (((han >> tz) & 1) as u8);
            let (o1, o2) = if b1 == 0x83 && b2 == 0x80 {
                (0x82u8, 0xBFu8)
            } else {
                (b1, b2 - delta)
            };
            let mark = 0x98u8 + delta;
            let word = 0x0000_0082_E300_00E3u64 | ((o1 as u64) << 8) | ((o2 as u64) << 16) | ((mark as u64) << 40);
            unsafe {
                (d as *mut u64).write_unaligned(word.to_le());
                d = d.add(6);
            }
            prev = tz + 3;
        }
        let rem = stride - prev;
        if rem != 0 {
            unsafe {
                if rem <= 16 {
                    (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                } else {
                    core::ptr::copy_nonoverlapping(p.add(prev), d, rem);
                }
                d = d.add(rem);
            }
        }
        i += stride;
    }

    (i, d) = unsafe { kana_nfd_exit_retract::<COMPAT>(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

const LATIN_NFD_STRIDE: usize = 62;
const LATIN_NFD_LANES: u64 = ((1u64 << 62) - 1) << 1;

const fn latin_nfd_seg_idx(seg: usize) -> [u8; 64] {
    let mut a = [0u8; 64];
    let mut j = 0usize;
    while j < 62 {
        a[j] = if j % 2 == 0 { (1 + 31 * seg + j / 2) as u8 } else { 64 };
        j += 1;
    }
    a
}
static LATIN_NFD_IDX: [[u8; 64]; 2] = [latin_nfd_seg_idx(0), latin_nfd_seg_idx(1)];

/// Fixed-stride AVX-512 VBMI2 Latin (`C3..C5` = `U+00C0..=U+017F`) `NFC -> NFD/NFKD` streaming
/// kernel: 62 B/iter, expanding every decomposable `C3..C5` from 2 B -> 3 B (`[base, 0xCC, mark]`)
/// via 4 permutes over `LATIN_NFD_{BASE,MARK}` and 2× `vpermt2b + pdep + vpcompressb`.
///
/// # Safety
/// Caller must guarantee `AVX-512 BITALG + VBMI2 + BMI2 + POPCNT`, `*idx >= 1`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vbmi2,bmi2,popcnt")]
pub(crate) unsafe fn stream_latin_nfd_avx512<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 1 {
        return;
    }

    let hot_bits = _mm512_set1_epi64((if COMPAT { HOT_BITS_NFKD } else { HOT_BITS_NFD }) as i64);
    let sh1 = unsafe { _mm512_loadu_si512(HANGUL_NFD_SH1.as_ptr().cast()) };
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
    let c_fe = bv(0xFE);
    let c_3f = bv(0x3F);
    let c_40 = bv(0x40);
    let c_cc = bv(0xCC);
    let c_01 = bv(1);

    let mut d = dst.dst;
    let mut end = dst.end;
    while i + 64 <= len {
        if (end as usize - d as usize) < 128 {
            dst.dst = d;
            dst.grow(128);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `1 <= i` and `i + 64 <= len`, so `i-1..i+64` are all in bounds.
        let (b0, b1) = unsafe {
            let p = ptr.add(i - 1);
            (_mm512_loadu_si512(p.cast()), _mm512_loadu_si512(p.add(1).cast()))
        };

        let ascii = !_mm512_movepi8_mask(b0);
        let m_c3 = _mm512_cmpeq_epi8_mask(b0, c_c3);
        let m_c45 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(b0, c_fe), c_c4);
        let m_lat = m_c3 | m_c45;
        let leads = _mm512_cmpge_epu8_mask(b0, c_c0);
        let copyable = !ascii & !_mm512_mask_bitshuffle_epi64_mask(leads, hot_bits, b0);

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
        let bad = !(ascii | copyable | (m_lat & !bad_compat)) & LATIN_NFD_LANES;
        let own = if bad == 0 {
            LATIN_NFD_LANES
        } else {
            LATIN_NFD_LANES & ((1u64 << bad.trailing_zeros()) - 1)
        };

        let mark_sh1 = _mm512_permutexvar_epi8(sh1, mark);
        let p0 = _mm512_mask_mov_epi8(_mm512_mask_mov_epi8(b0, is_dec, base), is_dec << 1, mark_sh1);

        for (seg, sidx) in [(0usize, seg_idx0), (1usize, seg_idx1)] {
            let sh = 1 + 31 * seg;
            let m_own = (own >> sh) & 0x7FFF_FFFF;
            let m_dec = ((is_dec & own) >> sh) & 0x7FFF_FFFF;
            let keep = _pdep_u64(m_own, 0x5555_5555_5555_5555) | _pdep_u64(m_dec, 0xAAAA_AAAA_AAAA_AAAA);
            let o = _mm512_permutex2var_epi8(p0, sidx, c_cc);
            unsafe {
                _mm512_storeu_si512(d.cast(), _mm512_maskz_compress_epi8(keep, o));
                d = d.add(keep.count_ones() as usize);
            }
        }

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 1;
            break;
        }
        i += LATIN_NFD_STRIDE;
    }

    (i, d) = unsafe { latin_nfd_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

const LATIN_NFC_STRIDE: usize = 58;
const LATIN_NFC_OWN: u64 = ((1u64 << 58) - 1) << 2;
const LATIN_NFC_CAND: u64 = ((1u64 << 60) - 1) << 1;

static LATIN_NFC_SH_DN1: [u8; 64] = {
    let mut a = [0u8; 64];
    let mut j = 0usize;
    while j < 64 {
        a[j] = if j < 63 { (j + 1) as u8 } else { 63 };
        j += 1;
    }
    a
};

/// Zero-gather fixed-stride AVX-512 VBMI2 Latin (`ASCII letter + CC 80..BF -> C3..C5`)
/// `NFD -> NFC/NFKC` streaming kernel: 58 B/iter using the 128-slot compile-time displacement
/// perfect hash (`slot = (G[mark] + (ascii & 31)) & 127`) via pure `vpermb`/`vpermt2b` + a single
/// `vpcompressb` store.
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
    let c_01 = bv(1);

    let mut d = dst.dst;
    let mut end = dst.end;
    while i + 64 <= len {
        if (end as usize - d as usize) < 64 {
            dst.dst = d;
            dst.grow(64);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `3 <= i` and `i + 64 <= len`, so `i-3..i+63` are all in bounds.
        let (pm1, v, p1) = unsafe {
            let p = ptr.add(i - 3);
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

        // 128-slot perfect displacement hash across all 64 lanes simultaneously (zero gather!).
        let g = _mm512_permutexvar_epi8(p1, g_vec);
        let slot = _mm512_and_si512(_mm512_add_epi8(g, _mm512_and_si512(pm1, c_1f)), c_7f);
        let vm = _mm512_permutex2var_epi8(ver_lo, slot, ver_hi);
        let m_idx = _mm512_and_si512(p1, c_3f);
        let is_lower = _mm512_test_epi8_mask(pm1, c_20);
        let forbid = _mm512_mask_blend_epi8(is_lower, c_80, c_40);
        let ver_ok = _mm512_cmpeq_epi8_mask(_mm512_and_si512(vm, c_3f), m_idx) & !_mm512_test_epi8_mask(vm, forbid);

        let bad_all = !(ascii | copyable | is_cc);
        let bad_cc = is_cc & (!prev_alpha | !ver_ok | (is_cc << 2) | (is_cc >> 2) | (bad_all >> 2));
        let bad = (bad_all | bad_cc | (bad_cc >> 1)) & LATIN_NFC_OWN;
        let m_comp = (is_cc & !bad_cc) & LATIN_NFC_CAND;

        let o0 = _mm512_permutex2var_epi8(o0_lo, slot, o0_hi);
        let o1_u = _mm512_permutex2var_epi8(o1_lo, slot, o1_hi);
        let is_c3 = _mm512_cmpeq_epi8_mask(o0, c_c3);
        let delta = _mm512_mask_blend_epi8(is_c3, c_01, c_20);
        let o1 = _mm512_mask_add_epi8(o1_u, is_lower, o1_u, delta);
        let o0_dn1 = _mm512_permutexvar_epi8(sh_dn1, o0);

        let out = _mm512_mask_mov_epi8(_mm512_mask_mov_epi8(v, m_comp >> 1, o0_dn1), m_comp, o1);
        let own = if bad == 0 {
            LATIN_NFC_OWN
        } else {
            LATIN_NFC_OWN & ((1u64 << bad.trailing_zeros()) - 1)
        };
        let keep = own & !(m_comp << 1);
        unsafe {
            _mm512_storeu_si512(d.cast(), _mm512_maskz_compress_epi8(keep, out));
            d = d.add(keep.count_ones() as usize);
        }

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 2;
            break;
        }
        i += LATIN_NFC_STRIDE;
    }

    (i, d) = unsafe { latin_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}
