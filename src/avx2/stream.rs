//! Compress-free AVX2 Kana and Latin `NFC <-> NFD/NFKD` streaming kernels.

use core::arch::x86_64::*;

use super::hangul::{HANGUL_NFC_HOT, LATIN_NFD_HOT};
use super::scan::{calm_e3_nfc, calm_e3_nfd};
use super::{b, bit_lut, ge_u8, hot_table_8b, in_range_u8};
use crate::dirty::*;
use crate::tables::*;

/// Length of a short Greek `NFD -> NFC` block (out of line: the full block is the predicted case):
/// up to the first `bad` lane, backed up to the base of a composing cluster it would cut. A
/// composing `CC` in lane `k` spans `k-2..k+2` and `comp` has no lane below 2, so at most one of the
/// three terms is set.
#[cold]
#[inline(never)]
fn greek_nfc_cut(bad: u32, comp: u32) -> usize {
    let s = (bad | (1 << 28)).trailing_zeros();
    (s - 3 * (((comp << 1) >> s) & 1) - 2 * ((comp >> s) & 1) - ((comp >> 1 >> s) & 1)) as usize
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
            // A Vietnamese lead (`E1`, `C6`) stops a European block; blocks with one go through the
            // out-of-line Vietnamese path, so the `C3..C5` loop below never pays for it.
            let viet = _mm256_or_si256(_mm256_cmpeq_epi8(v0, b(0xE1)), _mm256_cmpeq_epi8(v0, b(0xC6)));
            if _mm256_movemask_epi8(viet) != 0 {
                // SAFETY: `i + 46 <= len` and at least 96 B are reserved at `d`.
                let (adv, nd, stop) = unsafe { latin_nfd_viet_block::<COMPAT>(p, d, copyable, lat_mask) };
                d = nd;
                i += adv;
                if stop {
                    break;
                }
                continue;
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

    (i, d) = unsafe { latin_nfd_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// NFD of every char the Vietnamese block rewrites, as LE bytes with the output length in the top
/// byte: rows 0..=2 are `C3..C5` (`0` = calm, `1` = NFKD-only compat, as in `LATIN_NFD_UTF8`), row 3
/// is `C6` (`Ơ ơ Ư ư` only), rows 4/5 are `E1 BA` / `E1 BB` indexed by the last byte (`U+1EA0..=U+1EF9`).
static LATIN_VIET_NFD_W: [u64; 384] = {
    let mut t = [0u64; 384];
    let mut k = 0usize;
    while k < 192 {
        let w = LATIN_NFD_UTF8[k] as u64;
        t[k] = if w > 1 { w | (3 << 56) } else { w };
        k += 1;
    }
    let horn = [(0xA0usize, b'O'), (0xA1, b'o'), (0xAF, b'U'), (0xB0, b'u')];
    k = 0;
    while k < 4 {
        t[192 + (horn[k].0 & 63)] = horn[k].1 as u64 | 0x9B_CC00 | (3 << 56);
        k += 1;
    }
    let mut vidx = 0usize;
    while vidx < 45 {
        let mut case = 0usize;
        while case < 2 {
            let cp = 0x1EA0 + 2 * vidx + case;
            let row = 4 + ((cp >> 6) & 1);
            let base = (VIET_NFD_BASE.0[vidx] | ((case as u8) << 5)) as u64;
            let m1 = VIET_NFD_M1.0[vidx] as u64;
            let m2 = VIET_NFD_M2.0[vidx] as u64;
            t[(row << 6) | (cp & 63)] = if m1 == 0xCC {
                base | 0xCC00 | (m2 << 16) | (3 << 56)
            } else {
                base | 0xCC00 | (m1 << 16) | (0xCC << 24) | (m2 << 32) | (5 << 56)
            };
            case += 1;
        }
        vidx += 1;
    }
    t
};

/// `ASCII 40..7F + U+0300..033F` primary composites like `ASCII_MARK_UTF8`, with the 3 B ones spelled
/// out: LE UTF-8 bytes with the length (2 or 3) in the top byte, `0` = no primary composite.
static ASCII_MARK_UTF8_W: [u32; 64 * 64] = {
    let mut t = [0u32; 64 * 64];
    let mut k = 0usize;
    while k < 64 * 64 {
        let c = compose_const(0x40 + (k & 63) as u32, 0x300 + (k >> 6) as u32);
        let u = ASCII_MARK_UTF8[k];
        t[k] = if c == 0 {
            assert!(u == 0);
            0
        } else if c < 0x800 {
            assert!(u != 0 && u != 0xFFFF);
            u as u32 | (2 << 24)
        } else {
            assert!(c < 0x1_0000 && u == 0xFFFF);
            (0xE0 | (c >> 12)) | ((0x80 | ((c >> 6) & 63)) << 8) | ((0x80 | (c & 63)) << 16) | (3 << 24)
        };
        k += 1;
    }
    t
};

/// One 30 B block of the Latin `NFC -> NFD/NFKD` kernel that holds a Vietnamese lead: `C3..C5` as in
/// the kernel, `C6 A0/A1/AF/B0 -> [O/o/U/u, CC, 9B]`, and all 90 `E1 BA A0..E1 BB B9` as
/// `[base, CC, m]` (3 B) or `[base, CC, m1, CC, m2]` (5 B). Returns `(input consumed, d, stop)`.
///
/// # Safety
/// Caller must guarantee `AVX2`, 46 readable bytes at `p`, and 96 writable bytes at `d`.
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn latin_nfd_viet_block<const COMPAT: bool>(
    p: *const u8,
    mut d: *mut u8,
    copyable: u32,
    lat_mask: u32,
) -> (usize, *mut u8, bool) {
    const OWN_30: u32 = (1u32 << 30) - 1;
    let v0 = unsafe { _mm256_loadu_si256(p.cast()) };
    let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
    let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };
    // `pair_idx < 45`: `BA A0..BF` and `BB 80..B9` (`v2` is a trail byte, so the signed compare is exact).
    let vi_vec = _mm256_and_si256(
        _mm256_cmpeq_epi8(v0, b(0xE1)),
        _mm256_or_si256(
            _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xBA)), ge_u8(v2, b(0xA0))),
            _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xBB)), _mm256_cmpgt_epi8(b(0xBA), v2)),
        ),
    );
    let horn_vec = _mm256_and_si256(
        _mm256_cmpeq_epi8(v0, b(0xC6)),
        _mm256_or_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(v1, b(0xFE)), b(0xA0)),
            in_range_u8(v1, 0xAF, 1),
        ),
    );
    let vi_mask = _mm256_movemask_epi8(vi_vec) as u32;
    let two = lat_mask | _mm256_movemask_epi8(horn_vec) as u32;
    let bad = !(copyable | two | vi_mask) & OWN_30;
    // Up to the first bad lane, never cutting a rewritten char in two: a lead in lane `s - 1`, or a
    // 3 B lead in lane `s - 2` (never both: `s - 1` is then a trail byte).
    let s = (bad | (1 << 30)).trailing_zeros();
    let stride = (s - ((((two | vi_mask) << 1) >> s) & 1) - 2 * (((vi_mask << 2) >> s) & 1)) as usize;

    let mut m = (two | vi_mask) & ((1u32 << stride) - 1);
    let mut prev = 0usize;
    while m != 0 {
        let off = m.trailing_zeros() as usize;
        m &= m - 1;
        let b0 = unsafe { *p.add(off) };
        let b1 = unsafe { *p.add(off + 1) };
        // One table for all three kinds, so the kind of a char is never a branch.
        let is3 = (b0 == 0xE1) as usize;
        let last = unsafe { *p.add(off + 1 + is3) };
        let hi = if is3 != 0 {
            4 + (b1 & 1) as usize
        } else {
            (b0 - 0xC3) as usize
        };
        let word = LATIN_VIET_NFD_W[(hi << 6) | (last & 63) as usize];
        if word <= 1 && !(COMPAT && word == 1) {
            continue;
        }
        let run = off - prev;
        unsafe {
            (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
            if run > 16 {
                (d.add(16) as *mut [u8; 16]).write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
            }
            d = d.add(run);
        }
        if word == 1 {
            return (off, d, true);
        }
        unsafe {
            (d as *mut u64).write_unaligned(word.to_le());
            d = d.add((word >> 56) as usize);
        }
        prev = off + 2 + is3;
    }
    let rem = stride - prev;
    unsafe {
        (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
        if rem > 16 {
            (d.add(16) as *mut [u8; 16]).write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
        }
        d = d.add(rem);
    }
    (stride, d, bad != 0)
}

/// Branch-free `compose_viet_2m`: `[ascii, CC, m1, CC, m2] -> [E1, o1, o2]` as LE bytes with the
/// length (3) in the top byte, or `0` when the three bytes are not one of the 60 two-mark
/// Vietnamese letters in canonical mark order. `ascii` is `40..=7F`, `m1`/`m2` are trail bytes.
#[inline(always)]
const fn viet_2m_w(ascii: u8, m1: u8, m2: u8) -> u32 {
    let vid = VIET_VOWEL_ID.0[(ascii & 31) as usize];
    // Dot below (`ccc = 220`) sorts before `^`/breve and after horn (`ccc = 216`).
    let dot_first = m1 == 0xA3;
    let (shape, tone) = if dot_first { (m2, m1) } else { (m1, m2) };
    let bad_order = if dot_first {
        m2 == 0x9B
    } else {
        m1 != 0x9B && m2 == 0xA3
    };
    let sid = VIET_SHAPE_ID.0[(shape & 63) as usize];
    let toff = VIET_TONE_OFF.0[(tone & 63) as usize];
    let bu = VIET_2M_BASE_U.0[(((sid as usize) << 2) | vid as usize) & 63];
    let u = (bu.wrapping_add(toff).wrapping_add((ascii >> 5) & 1)) as u32;
    let word = 0xE1 | ((0xBA + (u >> 6)) << 8) | ((0x80 | (u & 63)) << 16) | (3 << 24);
    if ((vid | sid | toff | bu) & 0x80) != 0 || bad_order {
        0
    } else {
        word
    }
}

// Compile-time proof: `viet_2m_w` is `compose_viet_2m` for every base in `40..=7F` and every pair of
// trail bytes.
const _: () = {
    let mut a = 0x40u8;
    while a < 0x80 {
        let mut m1 = 0x80u8;
        while m1 < 0xC0 {
            let mut m2 = 0x80u8;
            while m2 < 0xC0 {
                let w = viet_2m_w(a, m1, m2);
                match compose_viet_2m(a, m1, m2) {
                    Some((o1, o2)) => assert!(w == 0xE1 | ((o1 as u32) << 8) | ((o2 as u32) << 16) | (3 << 24)),
                    None => assert!(w == 0),
                }
                m2 += 1;
            }
            m1 += 1;
        }
        a += 1;
    }
};

/// One 28 B block of the Latin `NFD -> NFC/NFKC` kernel with Vietnamese in it: lone marks as in the
/// kernel plus every 3 B one-mark composite (`a + CC m -> E1 o1 o2`, through `ASCII_MARK_UTF8_W`), and
/// `a + CC m1 + CC m2` pairs through `compose_viet_2m` (`5 B -> E1 o1 o2`, all 60 two-mark letters).
/// Returns `(input consumed, d, stop)`; `stop` is set whenever nothing was consumed.
///
/// # Safety
/// Caller must guarantee `AVX2`, that `p - 1..p + 44` is readable, and 64 writable bytes at `d`.
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn latin_nfc_viet_block<const COMPAT: bool>(p: *const u8, mut d: *mut u8) -> (usize, *mut u8, bool) {
    const OWN_28: u32 = (1u32 << 28) - 1;
    let hot = &HANGUL_NFC_HOT[COMPAT as usize];
    let col = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())) };
    let row = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())) };
    let pm1 = unsafe { _mm256_loadu_si256(p.sub(1).cast()) };
    let v = unsafe { _mm256_loadu_si256(p.cast()) };
    let copy_vec = _mm256_cmpeq_epi8(
        _mm256_and_si256(
            _mm256_shuffle_epi8(col, _mm256_and_si256(v, b(0x0F))),
            _mm256_shuffle_epi8(row, _mm256_and_si256(_mm256_srli_epi16::<4>(v), b(0x0F))),
        ),
        _mm256_setzero_si256(),
    );
    let cc_vec = _mm256_cmpeq_epi8(v, b(0xCC));
    let is_cc = _mm256_movemask_epi8(cc_vec) as u32;
    let prev_40_7f = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(pm1, b(0xC0)), b(0x40))) as u32;
    let bad_all = !(_mm256_movemask_epi8(_mm256_or_si256(copy_vec, cc_vec)) as u32);
    // Lane 0 must not be `CC`: its base was before this block.
    if (is_cc & 1) != 0 {
        return (0, d, true);
    }
    // `cc2`: first mark of a pair, `cc2b`: its second mark, `cc1`: a lone mark. A cluster that ends at
    // or before lane 28 is judged exactly (`bad_cc2` reads lanes up to `+4`).
    let cc2 = is_cc & (is_cc >> 2);
    let cc2b = cc2 << 2;
    let cc1 = is_cc & !(cc2 | cc2b);
    let bad_cc1 = cc1 & (!prev_40_7f | (bad_all >> 2));
    let bad_cc2 = cc2 & (!prev_40_7f | (is_cc >> 4) | (bad_all >> 4));
    let bad_cc = bad_cc1 | bad_cc2;
    let bad = (bad_all | bad_cc | (bad_cc >> 1)) & OWN_28;
    // Never cut a cluster: back up to the highest lane that is neither a `CC` nor its mark byte
    // (lane 0 is neither, so the mask is never empty).
    let inside = is_cc | (is_cc << 1);
    let s = (bad | (1 << 28)).trailing_zeros();
    let stride = 31 - (!inside & (u32::MAX >> (31 - s))).leading_zeros() as usize;

    let mut m = (is_cc & !cc2b) & ((1u32 << stride) - 1);
    let mut prev = 0usize;
    while m != 0 {
        let off = m.trailing_zeros() as usize;
        m &= m - 1;
        let a = unsafe { *p.add(off - 1) };
        let b2 = unsafe { *p.add(off + 1) };
        let base_off = off - 1;
        // Both kinds are computed and one is selected, so neither the kind of a cluster (lone mark
        // or pair) nor its output length (2 or 3 B) is a branch.
        let pair = ((cc2 >> off) & 1) as usize;
        let w1 = ASCII_MARK_UTF8_W[(((b2 & 63) as usize) << 6) | (a & 63) as usize];
        let w2 = viet_2m_w(a, b2, unsafe { *p.add(off + 3) });
        let w = if pair != 0 { w2 } else { w1 };
        if w == 0 && pair == 0 {
            continue;
        }
        let run = base_off - prev;
        unsafe {
            (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
            if run > 16 {
                (d.add(16) as *mut [u8; 16]).write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
            }
            d = d.add(run);
        }
        if w == 0 {
            return (base_off, d, true);
        }
        // The output pointer waits only for the lone-mark table, never for the pair's four lookups.
        let wlen = if pair != 0 { 3 } else { (w1 >> 24) as usize };
        unsafe {
            (d as *mut u32).write_unaligned(w.to_le());
            d = d.add(wlen);
        }
        prev = off + 2 + 2 * pair;
    }
    let rem = stride - prev;
    unsafe {
        (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
        if rem > 16 {
            (d.add(16) as *mut [u8; 16]).write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
        }
        d = d.add(rem);
    }
    (stride, d, bad != 0 || stride == 0)
}

/// Latin + Vietnamese (`ASCII 40..7F + CC 80..BF [+ CC 80..BF] -> 2B/3B UTF-8`) `NFD -> NFC/NFKC`
/// streaming kernel (AVX2): validates 28 B blocks of ASCII, calm chars, and isolated `CC` marks via
/// nibble LUT, then drains `CC` hits with 1× `ASCII_MARK_UTF8` load + 16 B unaligned copy + 1× `u16`
/// store. Blocks with a 3 B composite or with two marks on one base take `latin_nfc_viet_block`.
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

    // Vietnamese text keeps being Vietnamese: stay with the general block until it stops.
    while viet && i + 44 <= len {
        if (end as usize - d as usize) < 64 {
            dst.dst = d;
            dst.grow(64);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `1 <= i` and `i + 44 <= len`, and at least 64 B are reserved at `d`.
        let (adv, nd, stop) = unsafe { latin_nfc_viet_block::<COMPAT>(ptr.add(i), d) };
        d = nd;
        i += adv;
        if stop {
            break;
        }
    }

    (i, d) = unsafe { latin_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// `pshufb` rows of a 128-bit set over Greek `CE/CF 80..BF`, indexed by `((b0 & 1) << 6) | (b1 & 63)`:
/// row `idx >> 3`, bit `idx & 7`. `kind`: `0` = simple `2 B -> 4 B` decomposition, `1`/`2` = bail in
/// NFD/NFKD (and so not provably calm for NFC/NFKC either), `3`/`4` = composes with `CC 81`/`CC 88`.
const fn greek_set16(kind: u8) -> [u8; 16] {
    let mut t = [0u8; 16];
    let mut idx = 0usize;
    while idx < 128 {
        let meta = GREEK_NFD_META.0[idx];
        let dec = (meta & 0x80) != 0;
        let hit = match kind {
            0 => dec,
            1 => !dec && (meta & 2) != 0,
            2 => !dec && (meta & 3) != 0,
            3 => GREEK_NFC_81.0[idx] != 0,
            _ => GREEK_NFC_88.0[idx] != 0,
        };
        if hit {
            t[idx >> 3] |= 1 << (idx & 7);
        }
        idx += 1;
    }
    t
}
static GREEK_DEC_SET: [u8; 16] = greek_set16(0);
static GREEK_BAD_SET: [[u8; 16]; 2] = [greek_set16(1), greek_set16(2)];
static GREEK_C81_SET: [u8; 16] = greek_set16(3);
static GREEK_C88_SET: [u8; 16] = greek_set16(4);

/// `[out_b0, base_b1, 0xCC, mark]` as a LE `u32` for every simple decomposing Greek `CE/CF b1`, else `0`.
static GREEK_NFD_UTF8: [u32; 128] = {
    let mut t = [0u32; 128];
    let mut idx = 0usize;
    while idx < 128 {
        let meta = GREEK_NFD_META.0[idx];
        if (meta & 0x80) != 0 {
            let b0 = if (meta & 0x40) != 0 { 0xCFu32 } else { 0xCE };
            t[idx] = b0 | ((GREEK_NFD_B1.0[idx] as u32) << 8) | (0xCC << 16) | (((meta & 0xBF) as u32) << 24);
        }
        idx += 1;
    }
    t
};

/// `[out_b0, out_b1]` as a LE `u16` for every Greek `CE/CF b1` composing with `CC 81` (`[0]`) or
/// `CC 88` (`[1]`), else `0`.
static GREEK_NFC_UTF8: [[u16; 128]; 2] = {
    let mut t = [[0u16; 128]; 2];
    let mut idx = 0usize;
    while idx < 128 {
        let mut k = 0usize;
        while k < 2 {
            let v = if k == 0 {
                GREEK_NFC_81.0[idx]
            } else {
                GREEK_NFC_88.0[idx]
            };
            if v != 0 {
                let b0 = if (v & 0x40) != 0 { 0xCFu16 } else { 0xCE };
                t[k][idx] = b0 | (((v & 0xBF) as u16) << 8);
            }
            k += 1;
        }
        idx += 1;
    }
    t
};

// Compile-time proofs for the AVX2 Greek kernels: the bit sets and packed words agree with the
// tables the retract helpers (and the AVX-512 kernels) read, and a composing pair never has a
// base that the kernels would also want to rewrite or bail on.
const _: () = {
    let mut idx = 0usize;
    while idx < 128 {
        let meta = GREEK_NFD_META.0[idx];
        let dec = (GREEK_DEC_SET[idx >> 3] >> (idx & 7)) & 1 != 0;
        assert!(dec == ((meta & 0x80) != 0));
        assert!(dec == (GREEK_NFD_UTF8[idx] != 0));
        if dec {
            let w = GREEK_NFD_UTF8[idx].to_le_bytes();
            assert!((w[0] == 0xCE || w[0] == 0xCF) && w[1] >= 0x80 && w[1] <= 0xBF);
            assert!(w[2] == 0xCC && (w[3] == 0x81 || w[3] == 0x88));
        }
        let mut k = 0usize;
        while k < 2 {
            let bad = (GREEK_BAD_SET[k][idx >> 3] >> (idx & 7)) & 1 != 0;
            assert!(!(bad && dec));
            assert!(bad == (!dec && (meta & (2 + k as u8)) != 0));
            k += 1;
        }
        let c81 = (GREEK_C81_SET[idx >> 3] >> (idx & 7)) & 1 != 0;
        let c88 = (GREEK_C88_SET[idx >> 3] >> (idx & 7)) & 1 != 0;
        assert!(c81 == (GREEK_NFC_81.0[idx] != 0) && c81 == (GREEK_NFC_UTF8[0][idx] != 0));
        assert!(c88 == (GREEK_NFC_88.0[idx] != 0) && c88 == (GREEK_NFC_UTF8[1][idx] != 0));
        idx += 1;
    }
};

/// Row index and bit mask of the Greek set lookup for lead lanes `lead` and their trail bytes `trail`.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn greek_set_pos(lead: __m256i, trail: __m256i) -> (__m256i, __m256i) {
    let row = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16::<3>(trail), b(7)),
        _mm256_slli_epi16::<3>(_mm256_and_si256(lead, b(1))),
    );
    (row, _mm256_shuffle_epi8(bit_lut(), _mm256_and_si256(trail, b(7))))
}

/// `0xFF` in every lane whose `(row, bit)` is a member of `set`.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn greek_in_set(set: __m256i, row: __m256i, bit: __m256i) -> __m256i {
    _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(set, row), bit), bit)
}

/// Greek (`CE/CF` = `U+0380..=U+03FF`) `NFC -> NFD/NFKD` streaming kernel (AVX2):
/// validates 30 B blocks of ASCII, calm chars and Greek via nibble LUT + 2× 128-bit set lookups,
/// then drains the accented vowels with 1× `GREEK_NFD_UTF8` load + 16 B copies + 1× `u32` store.
///
/// # Safety
/// Caller must guarantee `AVX2` and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_greek_nfd_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const OWN_30: u32 = (1u32 << 30) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    let hot = &LATIN_NFD_HOT[COMPAT as usize];
    let col = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())) };
    let row = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())) };
    let dec_set = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(GREEK_DEC_SET.as_ptr().cast())) };
    let bad_set =
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(GREEK_BAD_SET[COMPAT as usize].as_ptr().cast())) };
    let c0f = b(0x0F);
    let c_ce = b(0xCE);
    let c_fe = b(0xFE);
    let zero = _mm256_setzero_si256();
    let mut d = dst.dst;
    let mut end = dst.end;

    while i + 46 <= len {
        if (end as usize - d as usize) < 96 {
            dst.dst = d;
            dst.grow(96);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `i + 46 <= len`, so `i..i+33` are all in bounds.
        let p = unsafe { ptr.add(i) };
        let v0 = unsafe { _mm256_loadu_si256(p.cast()) };
        let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
        let copy_vec = _mm256_cmpeq_epi8(
            _mm256_and_si256(
                _mm256_shuffle_epi8(col, _mm256_and_si256(v0, c0f)),
                _mm256_shuffle_epi8(row, _mm256_and_si256(_mm256_srli_epi16::<4>(v0), c0f)),
            ),
            zero,
        );
        let grk_vec = _mm256_cmpeq_epi8(_mm256_and_si256(v0, c_fe), c_ce);
        let (srow, sbit) = greek_set_pos(v0, v1);
        let grk_ok = _mm256_andnot_si256(greek_in_set(bad_set, srow, sbit), grk_vec);
        let grk = _mm256_movemask_epi8(grk_vec) as u32;
        let dec = _mm256_movemask_epi8(_mm256_and_si256(grk_vec, greek_in_set(dec_set, srow, sbit))) as u32;
        let bad = !(_mm256_movemask_epi8(_mm256_or_si256(copy_vec, grk_ok)) as u32) & OWN_30;
        let mut stride = if bad == 0 { 30 } else { bad.trailing_zeros() as usize };
        // Never cut a Greek char in two: its lead would emit without its trail byte.
        if stride > 0 && ((grk >> (stride - 1)) & 1) != 0 {
            stride -= 1;
        }
        if stride == 0 {
            break;
        }
        let mut m = dec & ((1u32 << stride) - 1);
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
            let word = GREEK_NFD_UTF8[(((b0 & 1) as usize) << 6) | (b1 & 63) as usize];
            unsafe {
                (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                if off - prev > 16 {
                    (d.add(16) as *mut [u8; 16])
                        .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                }
                d = d.add(off - prev);
                (d as *mut u32).write_unaligned(word.to_le());
                d = d.add(4);
            }
            prev = off + 2;
        }
        unsafe {
            (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
            if stride - prev > 16 {
                (d.add(16) as *mut [u8; 16]).write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
            }
            d = d.add(stride - prev);
        }
        i += stride;
        if bad != 0 {
            break;
        }
    }

    (i, d) = unsafe { greek_nfd_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// Greek (`CE/CF xx + CC 81/88 -> CE/CF yy`) `NFD -> NFC/NFKC` streaming kernel (AVX2):
/// validates 28 B blocks of ASCII, calm chars, calm Greek and composing `CC 81/88` marks via nibble
/// LUT + 3× 128-bit set lookups, then drains the marks with 1× `GREEK_NFC_UTF8` load + 16 B copies
/// + 1× `u16` store.
///
/// # Safety
/// Caller must guarantee `AVX2`, `*idx >= 2`, and `*idx` on a UTF-8 boundary.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_greek_nfc_avx2<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const OWN_28: u32 = (1u32 << 28) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 2 || i >= len || unsafe { *ptr.add(i) } == 0xCC {
        return;
    }

    let hot = &HANGUL_NFC_HOT[COMPAT as usize];
    let col = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[0].as_ptr().cast())) };
    let row = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(hot[1].as_ptr().cast())) };
    let bad_set =
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(GREEK_BAD_SET[COMPAT as usize].as_ptr().cast())) };
    let c81_set = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(GREEK_C81_SET.as_ptr().cast())) };
    let c88_set = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(GREEK_C88_SET.as_ptr().cast())) };
    let c0f = b(0x0F);
    let c_cc = b(0xCC);
    let c_ce = b(0xCE);
    let c_fe = b(0xFE);
    let zero = _mm256_setzero_si256();
    let mut d = dst.dst;
    let mut end = dst.end;

    while i + 44 <= len {
        if (end as usize - d as usize) < 64 {
            dst.dst = d;
            dst.grow(64);
            d = dst.dst;
            end = dst.end;
        }
        // SAFETY: `2 <= i` and `i + 44 <= len`, so `i-2..i+33` are all in bounds.
        let p = unsafe { ptr.add(i) };
        let pm2 = unsafe { _mm256_loadu_si256(p.sub(2).cast()) };
        let pm1 = unsafe { _mm256_loadu_si256(p.sub(1).cast()) };
        let v = unsafe { _mm256_loadu_si256(p.cast()) };
        let p1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };

        let copy_vec = _mm256_cmpeq_epi8(
            _mm256_and_si256(
                _mm256_shuffle_epi8(col, _mm256_and_si256(v, c0f)),
                _mm256_shuffle_epi8(row, _mm256_and_si256(_mm256_srli_epi16::<4>(v), c0f)),
            ),
            zero,
        );
        let cc_vec = _mm256_cmpeq_epi8(v, c_cc);
        // Calm Greek lanes (precomposed vowels included: they are already NFC).
        let grk_vec = _mm256_cmpeq_epi8(_mm256_and_si256(v, c_fe), c_ce);
        let (srow, sbit) = greek_set_pos(v, p1);
        let grk_ok = _mm256_andnot_si256(greek_in_set(bad_set, srow, sbit), grk_vec);
        // `CC 81` / `CC 88` lanes whose preceding `CE/CF b1` (`pm2, pm1`) composes with that mark.
        let (prow, pbit) = greek_set_pos(pm2, pm1);
        let comp_vec = _mm256_and_si256(
            _mm256_and_si256(cc_vec, _mm256_cmpeq_epi8(_mm256_and_si256(pm2, c_fe), c_ce)),
            _mm256_or_si256(
                _mm256_and_si256(_mm256_cmpeq_epi8(p1, b(0x81)), greek_in_set(c81_set, prow, pbit)),
                _mm256_and_si256(_mm256_cmpeq_epi8(p1, b(0x88)), greek_in_set(c88_set, prow, pbit)),
            ),
        );

        let is_cc = _mm256_movemask_epi8(cc_vec) as u32;
        let comp_ok = _mm256_movemask_epi8(comp_vec) as u32;
        let bad_all = !(_mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(copy_vec, cc_vec), grk_ok)) as u32);
        let bad_cc = is_cc & (!comp_ok | (is_cc << 2) | (is_cc >> 2) | (bad_all >> 2));
        let bad = (bad_all | bad_cc | (bad_cc >> 1) | (bad_cc >> 2)) & OWN_28;
        // Lanes `0..=29` of `comp` are exact (`bad_cc` needs lanes up to `+2`).
        let comp = is_cc & !bad_cc;
        // A composing mark in lanes 0/1 would have its base before this block.
        if (comp & 3) != 0 {
            break;
        }
        // Never cut a composing `[CE/CF, b1, CC, 81/88]` cluster (`CC` in lane `k` spans `k-2..k+2`). The
        // full 28 B block is the predicted case, so the next block's loads do not wait for the masks.
        let stride = if (bad | (comp & (7 << 27))) == 0 {
            28
        } else {
            greek_nfc_cut(bad, comp)
        };
        if stride == 0 {
            break;
        }

        let mut m = comp & ((1u32 << stride) - 1);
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
            let b0 = unsafe { *p.add(off - 2) };
            let b1 = unsafe { *p.add(off - 1) };
            let mk = unsafe { *p.add(off + 1) };
            let word = GREEK_NFC_UTF8[(mk == 0x88) as usize][(((b0 & 1) as usize) << 6) | (b1 & 63) as usize];
            let run = off - 2 - prev;
            unsafe {
                (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                if run > 16 {
                    (d.add(16) as *mut [u8; 16])
                        .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                }
                d = d.add(run);
                (d as *mut u16).write_unaligned(word.to_le());
                d = d.add(2);
            }
            prev = off + 2;
        }
        unsafe {
            (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
            if stride - prev > 16 {
                (d.add(16) as *mut [u8; 16]).write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
            }
            d = d.add(stride - prev);
        }
        i += stride;
        if bad != 0 {
            break;
        }
    }

    (i, d) = unsafe { greek_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}
