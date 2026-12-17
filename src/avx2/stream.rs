//! Compress-free AVX2 Kana and Latin `NFC <-> NFD/NFKD` streaming kernels, plus shared 32 B
//! AVX2 pack/shift primitives used by the full-vector Greek and Vietnamese kernels.

use core::arch::x86_64::*;

use super::hangul::{HANGUL_NFC_HOT, HANGUL_NFC_PACK8, HANGUL_NFC_PACK8_LEN, LATIN_NFD_HOT};
use super::scan::{calm_e3_nfc, calm_e3_nfd};
use super::{b, bit_lut, ge_u8, hot_table_8b, in_range_u8};
use crate::dirty::*;
use crate::tables::*;

/// 4 KiB 1-or-2-byte expansion packer: row `m` packs 8 interleaved `(lo_k, hi_k)` pairs in a
/// 16-byte register, keeping `lo_k` (byte `2k`) unconditionally and `hi_k` (byte `2k + 1`) iff
/// bit `k` of `m` is set, padding the tail with `0x80`. Output length is `8 + m.count_ones()`.
#[repr(align(16))]
struct Exp2Pack([[u8; 16]; 256]);

static EXP2_PACK: Exp2Pack = {
    let mut t = [[0x80u8; 16]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut o = 0usize;
        let mut k = 0usize;
        while k < 8 {
            t[m][o] = (2 * k) as u8;
            o += 1;
            if ((m >> k) & 1) != 0 {
                t[m][o] = (2 * k + 1) as u8;
                o += 1;
            }
            k += 1;
        }
        m += 1;
    }
    Exp2Pack(t)
};

/// Shifts a 32-byte vector right by 1 byte, pulling `prev[31]` into lane 0.
#[inline(always)]
#[target_feature(enable = "avx2")]
pub(super) fn shift_up1(cur: __m256i, prev: __m256i) -> __m256i {
    _mm256_alignr_epi8::<15>(cur, _mm256_permute2x128_si256::<0x21>(prev, cur))
}

/// Shifts a 32-byte vector right by 2 bytes, pulling `prev[30..32]` into lanes `0..2`.
#[inline(always)]
#[target_feature(enable = "avx2")]
pub(super) fn shift_up2(cur: __m256i, prev: __m256i) -> __m256i {
    _mm256_alignr_epi8::<14>(cur, _mm256_permute2x128_si256::<0x21>(prev, cur))
}

static EXP2_PACK_LEN: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut m = 0usize;
    while m < 256 {
        t[m] = 8 + (m as u8).count_ones() as u8;
        m += 1;
    }
    t
};

/// Emits 32 lanes where lane `k` writes `[lo[k], hi[k]]` if bit `k` of `is2_mask` is set, else `[lo[k]]`.
///
/// # Safety
/// Caller must guarantee `AVX2` and at least 80 writable bytes at `d`.
#[inline(always)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn emit_exp2_32(lo: __m256i, hi: __m256i, is2_mask: u32, mut d: *mut u8) -> *mut u8 {
    let p_lo = _mm256_unpacklo_epi8(lo, hi); // groups 0 (0..8) | 2 (16..24)
    let p_hi = _mm256_unpackhi_epi8(lo, hi); // groups 1 (8..16) | 3 (24..32)
    let mut emit8 = |x: __m128i, m: u32| {
        let row = (m & 0xFF) as usize;
        unsafe {
            let sh = _mm_load_si128(EXP2_PACK.0.as_ptr().add(row).cast());
            _mm_storeu_si128(d.cast(), _mm_shuffle_epi8(x, sh));
            d = d.add(*EXP2_PACK_LEN.get_unchecked(row) as usize);
        }
    };
    emit8(_mm256_castsi256_si128(p_lo), is2_mask);
    emit8(_mm256_castsi256_si128(p_hi), is2_mask >> 8);
    emit8(_mm256_extracti128_si256::<1>(p_lo), is2_mask >> 16);
    emit8(_mm256_extracti128_si256::<1>(p_hi), is2_mask >> 24);
    d
}

/// Emits every lane `k in 0..32` of `out` whose bit `k` in `keep` is set, via `HANGUL_NFC_PACK8`.
///
/// # Safety
/// Caller must guarantee `AVX2` and at least 48 writable bytes at `d`.
#[inline(always)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn emit_keep_32(out: __m256i, keep: u32, mut d: *mut u8) -> *mut u8 {
    let lo128 = _mm256_castsi256_si128(out);
    let hi128 = _mm256_extracti128_si256::<1>(out);
    let mut emit8 = |x: __m128i, half: usize, m: u32| {
        let row = (m & 0xFF) as usize;
        unsafe {
            let sh = _mm_loadl_epi64(HANGUL_NFC_PACK8[half][row].as_ptr().cast());
            _mm_storel_epi64(d.cast(), _mm_shuffle_epi8(x, sh));
            d = d.add(*HANGUL_NFC_PACK8_LEN.get_unchecked(row) as usize);
        }
    };
    emit8(lo128, 0, keep);
    emit8(lo128, 1, keep >> 8);
    emit8(hi128, 0, keep >> 16);
    emit8(hi128, 1, keep >> 24);
    d
}

/// Japanese Kana `NFD -> NFC/NFKC` streaming kernel (AVX2):
/// scans 28 B blocks of ASCII, Kanji (`E4..E9`), calm `E3` (+ `EF >= B9` for NFC), and algebraic
/// `Kana + E3 82 99/9A` pairs, copying clean blocks 28 B at a time and composing dakuten/handakuten
/// in place without leaving AVX2.
///
/// # Safety
/// Caller must guarantee `AVX2`, `*idx >= 3`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_kana_nfc_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const LANES_28: u32 = (1u32 << 28) - 1;
    const LANES_29: u32 = (1u32 << 29) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    let mut d = dst.dst;
    let mut end = dst.end;

    'blocks: while i + 44 <= len {
        if (end as usize - d as usize) < 48 {
            dst.dst = d;
            dst.grow(48);
            d = dst.dst;
            end = dst.end;
        }
        let p = unsafe { ptr.add(i) };
        let v0 = unsafe { _mm256_loadu_si256(p.cast()) };
        let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
        let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };

        let e3_lead = _mm256_cmpeq_epi8(v0, b(0xE3));
        let mark_vec = _mm256_and_si256(
            e3_lead,
            _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x82)), in_range_u8(v2, 0x99, 1)),
        );
        let m_mark_all = (_mm256_movemask_epi8(mark_vec) as u32) & LANES_29;

        let mut ok = _mm256_or_si256(
            in_range_u8(v0, 0xE4, 5),
            _mm256_or_si256(calm_e3_nfc::<COMPAT>(e3_lead, v1, v2), mark_vec),
        );
        if !COMPAT {
            let ef_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), ge_u8(v1, b(0xB9)));
            ok = _mm256_or_si256(ok, ef_ok);
        }
        let bad = (_mm256_movemask_epi8(_mm256_andnot_si256(ok, ge_u8(v0, b(0xC0)))) as u32) & LANES_28;
        if bad != 0 {
            break;
        }

        if m_mark_all == 0 {
            unsafe { _mm256_storeu_si256(d.cast(), v0) };
            d = unsafe { d.add(28) };
            i += 28;
            continue;
        }

        if (m_mark_all & 7) != 0 || (m_mark_all & (m_mark_all << 3)) != 0 {
            break;
        }
        let stride = if (m_mark_all & (7u32 << 26)) != 0 {
            23 + (m_mark_all >> 26).trailing_zeros() as usize
        } else {
            28
        };
        if (m_mark_all & (3u32 << (stride - 2))) != 0 {
            break;
        }
        let mut m_mark = m_mark_all & ((1u32 << stride) - 1);
        if m_mark == 0 {
            unsafe { _mm256_storeu_si256(d.cast(), v0) };
            d = unsafe { d.add(stride) };
            i += stride;
            continue;
        }

        let mut prev = 0usize;
        while m_mark != 0 {
            let tz = m_mark.trailing_zeros() as usize;
            m_mark &= m_mark - 1;
            let base_off = tz - 3;
            if unsafe { *p.add(base_off) } != 0xE3 {
                i += prev;
                break 'blocks;
            }
            let b1 = unsafe { *p.add(base_off + 1) };
            let b2 = unsafe { *p.add(base_off + 2) };
            let a = 0x3000u32 | (((b1 & 0x3F) as u32) << 6) | (b2 & 0x3F) as u32;
            let comp = compose_kana_fast(a, unsafe { *p.add(tz + 2) });
            if comp == 0 {
                i += prev;
                break 'blocks;
            }
            let run = base_off - prev;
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
            let word = (0xE0 | (comp >> 12)) | ((0x80 | ((comp >> 6) & 63)) << 8) | ((0x80 | (comp & 63)) << 16);
            unsafe {
                (d as *mut u32).write_unaligned(word.to_le());
                d = d.add(3);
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

    (i, d) = unsafe { kana_nfc_exit_retract::<false>(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// Japanese Kana `NFC -> NFD/NFKD` streaming kernel (AVX2):
/// scans 30 B blocks of ASCII, Kanji (`E4..E9`), calm `E3` (+ `EF >= B9` for NFD), and algebraic
/// voiced Kana via 2× `vpshufb`, copying clean blocks 30 B at a time and emitting voiced Kana with
/// a single 8 B unaligned store.
///
/// # Safety
/// Caller must guarantee `AVX2` and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_kana_nfd_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const LANES_30: u32 = (1u32 << 30) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    let voiced_8b = hot_table_8b(KANA_VOICED_64);
    let han_8b = hot_table_8b(KANA_HANDAKUTEN_64);
    let blut = bit_lut();
    let mut d = dst.dst;
    let mut end = dst.end;

    while i + 46 <= len {
        if (end as usize - d as usize) < 80 {
            dst.dst = d;
            dst.grow(80);
            d = dst.dst;
            end = dst.end;
        }
        let p = unsafe { ptr.add(i) };
        let v0 = unsafe { _mm256_loadu_si256(p.cast()) };
        let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
        let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };

        let e3_lead = _mm256_cmpeq_epi8(v0, b(0xE3));
        let is_81 = _mm256_cmpeq_epi8(v1, b(0x81));
        let is_82 = _mm256_cmpeq_epi8(v1, b(0x82));
        let is_83 = _mm256_cmpeq_epi8(v1, b(0x83));
        let ge_a0 = ge_u8(v2, b(0xA0));
        let is_kana_64 = _mm256_and_si256(
            e3_lead,
            _mm256_or_si256(
                is_81,
                _mm256_or_si256(_mm256_and_si256(is_82, ge_a0), _mm256_andnot_si256(ge_a0, is_83)),
            ),
        );
        let flip = _mm256_slli_epi16(_mm256_and_si256(v1, b(2)), 4);
        let h = _mm256_and_si256(_mm256_xor_si256(v2, flip), b(0x3F));
        let bidx = _mm256_and_si256(_mm256_srli_epi16(h, 3), b(7));
        let bmsk = _mm256_shuffle_epi8(blut, _mm256_and_si256(h, b(7)));
        let voiced_nz = _mm256_and_si256(_mm256_shuffle_epi8(voiced_8b, bidx), bmsk);
        let voiced_vec = _mm256_andnot_si256(_mm256_cmpeq_epi8(voiced_nz, _mm256_setzero_si256()), is_kana_64);

        let mut ok = _mm256_or_si256(
            in_range_u8(v0, 0xE4, 5),
            _mm256_or_si256(calm_e3_nfd::<COMPAT>(e3_lead, v1, v2), voiced_vec),
        );
        if !COMPAT {
            let ef_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), ge_u8(v1, b(0xB9)));
            ok = _mm256_or_si256(ok, ef_ok);
        }
        let bad = (_mm256_movemask_epi8(_mm256_andnot_si256(ok, ge_u8(v0, b(0xC0)))) as u32) & LANES_30;
        if bad != 0 {
            break;
        }

        let mut voiced = (_mm256_movemask_epi8(voiced_vec) as u32) & LANES_30;
        let stride = if (voiced & (3u32 << 28)) != 0 {
            28 + (voiced >> 28).trailing_zeros() as usize
        } else {
            30
        };
        voiced &= (1u32 << stride) - 1;

        if voiced == 0 {
            unsafe { _mm256_storeu_si256(d.cast(), v0) };
            d = unsafe { d.add(stride) };
            i += stride;
            continue;
        }

        let han_nz = _mm256_and_si256(_mm256_shuffle_epi8(han_8b, bidx), bmsk);
        let han = _mm256_movemask_epi8(_mm256_andnot_si256(
            _mm256_cmpeq_epi8(han_nz, _mm256_setzero_si256()),
            is_kana_64,
        )) as u32;

        let mut prev = 0usize;
        let mut vm = voiced;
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

    (i, d) = unsafe { kana_nfd_exit_retract::<false>(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// Latin (`C3..C5` = `U+00C0..=U+017F`) + Vietnamese (`C6` `Ơ/ơ/Ư/ư`, `E1 BA/BB` = `U+1EA0..=U+1EF9`)
/// `NFC -> NFD/NFKD` streaming kernel (AVX2): validates 30 B blocks of ASCII, calm chars, and
/// `C3..C5` via nibble LUT, then drains decomposable `C3..C5` leads with 1× `LATIN_NFD_UTF8` load +
/// 16 B unaligned copy + 1× `u32` store. Blocks with a Vietnamese lead take `latin_nfd_viet_block`.
///
/// # Safety
/// Caller must guarantee `AVX2` and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_latin_nfd_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const OWN_30: u32 = (1u32 << 30) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    let hot = &LATIN_NFD_HOT[COMPAT as usize];
    let col = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())) };
    let row = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())) };
    let c0f = b(0x0F);
    let c_c3 = b(0xC3);
    let c_c4 = b(0xC4);
    let c_fe = b(0xFE);
    let zero = _mm256_setzero_si256();
    let mut d = dst.dst;
    let mut end = dst.end;
    let mut viet = false;

    'blocks: while i + 46 <= len {
        if (end as usize - d as usize) < 96 {
            dst.dst = d;
            dst.grow(96);
            d = dst.dst;
            end = dst.end;
        }
        let p = unsafe { ptr.add(i) };
        let v0 = unsafe { _mm256_loadu_si256(p.cast()) };
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v0), c0f);
        let copy_vec = _mm256_cmpeq_epi8(
            _mm256_and_si256(
                _mm256_shuffle_epi8(col, _mm256_and_si256(v0, c0f)),
                _mm256_shuffle_epi8(row, hi),
            ),
            zero,
        );
        let lat_vec = _mm256_or_si256(
            _mm256_cmpeq_epi8(v0, c_c3),
            _mm256_cmpeq_epi8(_mm256_and_si256(v0, c_fe), c_c4),
        );
        let copyable = _mm256_movemask_epi8(copy_vec) as u32;
        let lat_mask = _mm256_movemask_epi8(lat_vec) as u32;
        let bad = !(copyable | lat_mask) & OWN_30;
        if bad != 0 {
            // A Vietnamese lead (`E1`, `C6`) leaves the European `C3..C5` loop so it hands off to
            // the full-vector Vietnamese loop below without adding registers or call clobbers here.
            let viet_vec = _mm256_or_si256(_mm256_cmpeq_epi8(v0, b(0xE1)), _mm256_cmpeq_epi8(v0, b(0xC6)));
            if _mm256_movemask_epi8(viet_vec) != 0 {
                viet = true;
                break;
            }
        }
        let mut stride = if bad == 0 { 30 } else { bad.trailing_zeros() as usize };
        if stride > 0 && ((lat_mask >> (stride - 1)) & 1) != 0 {
            stride -= 1;
        }
        if stride == 0 {
            break;
        }
        let mut m = lat_mask & ((1u32 << stride) - 1);
        if m == 0 {
            unsafe { _mm256_storeu_si256(d.cast(), v0) };
            d = unsafe { d.add(stride) };
            i += stride;
            if bad != 0 {
                break;
            }
            continue;
        }

        let mut prev = 0usize;
        while m != 0 {
            let off = m.trailing_zeros() as usize;
            m &= m - 1;
            let b0 = unsafe { *p.add(off) };
            let b1 = unsafe { *p.add(off + 1) };
            let word = LATIN_NFD_UTF8[(((b0 - 0xC3) as usize) << 6) | (b1 & 63) as usize];
            if word == 0 || (!COMPAT && word == 1) {
                continue;
            }
            let run = off - prev;
            if run != 0 {
                unsafe {
                    (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                    if run > 16 {
                        (d.add(16) as *mut [u8; 16])
                            .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                    }
                    d = d.add(run);
                }
            }
            if COMPAT && word == 1 {
                i += off;
                break 'blocks;
            }
            unsafe {
                (d as *mut u32).write_unaligned(word.to_le());
                d = d.add(3);
            }
            prev = off + 2;
        }
        let rem = stride - prev;
        if rem != 0 {
            unsafe {
                (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                if rem > 16 {
                    (d.add(16) as *mut [u8; 16])
                        .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                }
                d = d.add(rem);
            }
        }
        i += stride;
        if bad != 0 {
            break;
        }
    }

    if viet {
        dst.dst = d;
        // SAFETY: `i` is on a UTF-8 boundary and `AVX2` is enabled.
        unsafe { super::viet::stream_viet_nfd_loop::<COMPAT>(bytes, &mut i, dst) };
        d = dst.dst;
    }

    (i, d) = unsafe { latin_nfd_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// Latin + Vietnamese (`ASCII 40..7F + CC 80..BF [+ CC 80..BF] -> 2B/3B UTF-8`) `NFD -> NFC/NFKC`
/// streaming kernel (AVX2): validates 28 B blocks of ASCII, calm chars, and isolated `CC` marks via
/// nibble LUT, then drains `CC` hits with 1× `ASCII_MARK_UTF8` load + 16 B unaligned copy + 1× `u16`
/// store. Runs with a 3 B composite or two marks on one base hand off to the full-vector Vietnamese
/// loop in `viet.rs`.
///
/// # Safety
/// Caller must guarantee `AVX2`, `*idx >= 1`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_latin_nfc_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const OWN_28: u32 = (1u32 << 28) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 1 || i >= len || unsafe { *ptr.add(i) } == 0xCC {
        return;
    }

    let hot = &HANGUL_NFC_HOT[COMPAT as usize];
    let col = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())) };
    let row = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())) };
    let c0f = b(0x0F);
    let c_cc = b(0xCC);
    let c_c0 = b(0xC0);
    let c_40 = b(0x40);
    let zero = _mm256_setzero_si256();
    let mut d = dst.dst;
    let mut end = dst.end;

    // The lone-mark loop is the whole kernel for European Latin. It leaves with `viet` set at a block
    // it cannot take but the Vietnamese block can; that call stays outside the loop so the loop keeps
    // its registers.
    let mut viet = false;
    'blocks: while i + 44 <= len {
        if (end as usize - d as usize) < 64 {
            dst.dst = d;
            dst.grow(64);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `1 <= i` and `i + 44 <= len`, so `i-1..i+44` are all in bounds.
        let p = unsafe { ptr.add(i) };
        let pm1 = unsafe { _mm256_loadu_si256(p.sub(1).cast()) };
        let v = unsafe { _mm256_loadu_si256(p.cast()) };
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), c0f);
        let copy_vec = _mm256_cmpeq_epi8(
            _mm256_and_si256(
                _mm256_shuffle_epi8(col, _mm256_and_si256(v, c0f)),
                _mm256_shuffle_epi8(row, hi),
            ),
            zero,
        );
        let copyable = _mm256_movemask_epi8(copy_vec) as u32;
        let is_cc = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, c_cc)) as u32;
        let prev_40_7f = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(pm1, c_c0), c_40)) as u32;
        let bad_all = !(copyable | is_cc);
        let bad_cc = is_cc & (!prev_40_7f | (is_cc << 2) | (is_cc >> 2) | (bad_all >> 2));
        let bad = (bad_all | bad_cc | (bad_cc >> 1)) & OWN_28;
        if bad != 0 && (is_cc & (is_cc >> 2)) != 0 {
            // Two marks on one base (2-mark Vietnamese candidates) are bad for this loop: leave it
            // and let the Vietnamese block below take this block.
            viet = true;
            break;
        }
        let mut stride = if bad == 0 {
            if ((is_cc >> 28) & 1) != 0 {
                27
            } else if ((is_cc >> 27) & 1) != 0 {
                26
            } else {
                28
            }
        } else {
            bad.trailing_zeros() as usize
        };
        // Never allow lane 0 to be `CC` (its base was before this block) or cut an `a + CC + b2` triple.
        if (is_cc & 1) != 0 {
            break;
        }
        if stride > 0 && ((is_cc >> stride) & 1) != 0 {
            stride -= 1;
        }
        if stride >= 2 && ((is_cc >> (stride - 1)) & 1) != 0 {
            stride -= 2;
        }
        if stride == 0 {
            break;
        }

        let mut m = (is_cc & !bad_cc) & ((1u32 << stride) - 1);
        if m == 0 {
            unsafe { _mm256_storeu_si256(d.cast(), v) };
            d = unsafe { d.add(stride) };
            i += stride;
            if bad != 0 {
                break;
            }
            continue;
        }

        let mut prev = 0usize;
        while m != 0 {
            let off = m.trailing_zeros() as usize;
            m &= m - 1;
            let a = unsafe { *p.add(off - 1) };
            let b2 = unsafe { *p.add(off + 1) };
            let u = ASCII_MARK_UTF8[(((b2 & 63) as usize) << 6) | (a & 63) as usize];
            if u == 0 {
                continue;
            }
            let base_off = off - 1;
            let run = base_off - prev;
            if run != 0 {
                unsafe {
                    (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                    if run > 16 {
                        (d.add(16) as *mut [u8; 16])
                            .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                    }
                    d = d.add(run);
                }
            }
            if u == 0xFFFF {
                // 3 B composite (one-mark Vietnamese, or one for the scalar loop): the Vietnamese
                // block below restarts at this base.
                i += base_off;
                viet = true;
                break 'blocks;
            }
            unsafe {
                (d as *mut u16).write_unaligned(u.to_le());
                d = d.add(2);
            }
            prev = off + 2;
        }
        let rem = stride - prev;
        if rem != 0 {
            unsafe {
                (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                if rem > 16 {
                    (d.add(16) as *mut [u8; 16])
                        .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                }
                d = d.add(rem);
            }
        }
        i += stride;
        if bad != 0 {
            break;
        }
    }

    // Vietnamese text keeps being Vietnamese: hand off to the full-vector Vietnamese loop.
    if viet && i >= 4 {
        dst.dst = d;
        // SAFETY: `i >= 4` is on a UTF-8 boundary, `bytes[i] != 0xCC`, and `AVX2` is enabled.
        unsafe { super::viet::stream_viet_nfc_loop::<COMPAT>(bytes, &mut i, dst) };
        d = dst.dst;
    }

    (i, d) = unsafe { latin_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}
