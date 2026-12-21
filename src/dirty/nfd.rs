//! Out-of-line dirty-run normalizers for NFD and NFKD.

use alloc::string::String;

use super::*;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
use crate::neon;
use crate::portable;
use crate::tables::*;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::{avx2, cpu, wide};

/// Decodes a packed 64-bit MPH inline UTF-8 entry into `push(cp, ccc)`, skipping `prop_id`
/// lookups entirely when `MPH_ANY_CCC_NZ` is clear.
#[inline(always)]
fn push_mph_to_span(word: u64, mut push: impl FnMut(u32, u8)) {
    let any_ccc = (word & MPH_ANY_CCC_NZ) != 0;
    let tag = ((word >> 48) & 7) as usize;
    let inline_buf = word.to_le_bytes();
    let bytes: &[u8] = if tag < 7 {
        &inline_buf[..tag]
    } else {
        mph_overflow_slice(word)
    };
    let mut p = 0usize;
    let len = bytes.len();
    while p < len {
        let (dc, next_p) = decode_utf8(bytes, p);
        p = next_p;
        let dccc = if any_ccc { prop_meta(prop_id(dc)).0 } else { 0 };
        push(dc, dccc);
    }
}

/// Decomposes and canonically orders `&bytes[span_start..span_end]` into `buf` (NFD/NFKD, no composition).
#[inline(always)]
pub(crate) fn normalize_nfd_span_into<const COMPAT: bool>(
    bytes: &[u8],
    span_start: usize,
    span_end: usize,
    buf: &mut SpanBuf,
) -> usize {
    buf.clear();
    let mut i = span_start;
    let mut prev_ccc = 0u8;
    let mut needs_sort = false;
    let mut push = |dc: u32, dccc: u8| {
        if dccc != 0 && prev_ccc > dccc {
            needs_sort = true;
        }
        prev_ccc = dccc;
        buf.push((dc, dccc));
    };
    while i < span_end {
        let (c, next_i) = decode_utf8(bytes, i);
        i = next_i;
        let id = prop_id(c);
        let (ccc, flags) = prop_meta(id);
        if COMPAT && (flags & FLAG_COMPAT_DECOMP) != 0 {
            push_mph_to_span(compat_mph(c), &mut push);
            continue;
        }
        if (flags & FLAG_DECOMP) != 0 {
            let s_idx = c.wrapping_sub(S_BASE);
            if s_idx < S_COUNT {
                let l = L_BASE + s_idx / N_COUNT;
                let v = V_BASE + (s_idx % N_COUNT) / T_COUNT;
                let t = s_idx % T_COUNT;
                push(l, 0);
                push(v, 0);
                if t != 0 {
                    push(T_BASE + t, 0);
                }
            } else {
                push_mph_to_span(decomp_mph(c), &mut push);
            }
        } else {
            push(c, ccc);
        }
    }

    let slice = buf.as_mut_slice();
    let n = slice.len();
    if needs_sort {
        let mut k = 1;
        while k < n {
            let cur = slice[k];
            if cur.1 != 0 {
                let mut j = k;
                while j > 0 && slice[j - 1].1 > cur.1 {
                    slice[j] = slice[j - 1];
                    j -= 1;
                }
                slice[j] = cur;
            }
            k += 1;
        }
    }
    n
}

/// Offset `0..64` within Hiragana (`3040..307F`) or Katakana (`30A0..30DF`), or `64` otherwise.
#[inline(always)]
pub(crate) const fn kana_idx(cp: u32) -> u32 {
    if cp.wrapping_sub(0x3040) < 64 {
        cp - 0x3040
    } else if cp.wrapping_sub(0x30A0) < 64 {
        cp - 0x30A0
    } else {
        64
    }
}

/// Algebraic Kana composition (`a + 3099/309A` where `b2` is `0x99` or `0x9A`): returns composed
/// scalar value (`a + 1` / `a + 2`) or `0` if not an algebraic pair.
#[inline(always)]
pub(crate) const fn compose_kana_fast(a: u32, b2: u8) -> u32 {
    let h = kana_idx(a);
    if h < 64 {
        if b2 == 0x99 && (((KANA_DAKUTEN_64 >> 1) >> h) & 1) != 0 {
            a + 1
        } else if b2 == 0x9A && (((KANA_HANDAKUTEN_64 >> 2) >> h) & 1) != 0 {
            a + 2
        } else {
            0
        }
    } else {
        0
    }
}

#[inline(always)]
pub(crate) fn push_decomp_cp_dst<const COMPAT: bool>(dst: &mut DstBuf<'_>, c: u32, flags: u8) {
    let lat = c.wrapping_sub(0xC0);
    if lat < 192 {
        let word = LATIN_NFD_UTF8[lat as usize];
        if word > 1 {
            dst.push_latin_nfd(word);
            return;
        }
    }
    let s_idx = c.wrapping_sub(S_BASE);
    if s_idx < S_COUNT {
        dst.push_hangul_nfd(s_idx);
        return;
    }
    let h = kana_idx(c);
    if h < 64 {
        if ((KANA_DAKUTEN_64 >> h) & 1) != 0 {
            dst.push_utf8_3(c - 1);
            dst.push_3(0xE3, 0x82, 0x99);
            return;
        }
        if ((KANA_HANDAKUTEN_64 >> h) & 1) != 0 {
            dst.push_utf8_3(c - 2);
            dst.push_3(0xE3, 0x82, 0x9A);
            return;
        }
    }
    if COMPAT && (flags & FLAG_COMPAT_DECOMP) != 0 {
        dst.push_mph_utf8(compat_mph(c));
        return;
    }
    if (flags & FLAG_DECOMP) != 0 {
        dst.push_mph_utf8(decomp_mph(c));
    } else {
        dst.push_utf8_cp(c);
    }
}

/// Fast compile-time-proven hard left boundary check for NFD & NFKD:
/// returns `true` if `bytes[next]` (or EOF) is guaranteed to have `ccc == 0` AND its decomposition
/// (if any, canonical or compatibility) starts with `ccc == 0`.
#[inline(always)]
pub(crate) fn is_hard_nfd_boundary(bytes: &[u8], next: usize) -> bool {
    let len = bytes.len();
    if next >= len {
        return true;
    }
    let nb = unsafe { *bytes.get_unchecked(next) };
    if nb < 0x80 || ((HARD_NFD_LEAD_MASK >> (nb & 63)) & 1) != 0 {
        return true;
    }
    if nb == 0xE1 && next + 2 < len {
        let n1 = unsafe { *bytes.get_unchecked(next + 1) };
        return n1 >= 0xB8 || n1 == 0x83 || (n1 == 0x82 && unsafe { *bytes.get_unchecked(next + 2) } >= 0xA0);
    }
    if nb == 0xE3 && next + 2 < len {
        let n1 = unsafe { *bytes.get_unchecked(next + 1) };
        let n2 = unsafe { *bytes.get_unchecked(next + 2) };
        return !(n1 == 0x80 && n2.wrapping_sub(0xAA) <= 5) && !(n1 == 0x82 && (n2 == 0x99 || n2 == 0x9A));
    }
    false
}

/// Cold out-of-line dirty-run normalizer for NFD / NFKD:
/// Uses raw-pointer streaming (`DstBuf`), 8 B ASCII SWAR, case-symmetric 32-entry Latin-1 LUT,
/// branchless reciprocal-multiply Hangul streaming, `±1`/`±2` Kana bitmask algebra, Cyrillic `й`/`ё`
/// fast path, and the NFD starter-boundary theorem until 128 consecutive calm bytes are seen.
///
/// `TIER` is the caller's dispatch level (`TIER_PORTABLE`, `TIER_AVX2`, `TIER_WIDE`): a Hangul kernel
/// runs only from entry points of its own level, so each level keeps its own (tested) path on any CPU.
#[cold]
#[inline(never)]
pub(crate) fn normalize_nfd_dirty_run<const COMPAT: bool, const TIER: u8>(
    text: &str,
    span_start: usize,
    span_end: usize,
    out: &mut Option<String>,
    written: &mut usize,
) -> usize {
    let decomp_mask = if COMPAT {
        FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        FLAG_DECOMP
    };
    let bytes = text.as_bytes();
    let len = bytes.len();
    let (c0, next0) = decode_utf8(bytes, span_start);
    if out.is_none() {
        let extra = if c0.wrapping_sub(S_BASE) < S_COUNT {
            len + 64 // Hangul NFC -> NFD expands 3B -> 6..9B (~2.1x)
        } else {
            len / 4 + 32
        };
        let mut s = String::with_capacity(len + extra);
        s.push_str(&text[..span_start]);
        *out = Some(s);
        *written = span_start;
    }
    // SAFETY: we only append valid UTF-8 slices and valid UTF-8 encodings of Unicode scalar values.
    let v: &mut Vec<u8> = unsafe { out.as_mut().unwrap().as_mut_vec() };
    let mut dst = DstBuf::new(v);
    let mut buf = SpanBuf::new();

    // Emit initial dirty span `[span_start..span_end]`.
    if *written < span_start {
        dst.push_range(bytes, *written, span_start);
    }
    if next0 == span_end {
        let flags0 = prop_meta(prop_id(c0)).1;
        push_decomp_cp_dst::<COMPAT>(&mut dst, c0, flags0);
    } else {
        let out_len = normalize_nfd_span_into::<COMPAT>(bytes, span_start, span_end, &mut buf);
        for &(cp, _) in &buf.as_mut_slice()[..out_len] {
            dst.push_utf8_cp(cp);
        }
    }
    *written = span_end;

    let mut i = span_end;
    let mut calm_since = i;
    #[allow(unused_mut)]
    let mut stream_retry = usize::MAX;

    // If we just decomposed a Japanese Kana (`E3`), Greek (`CE/CF`), or Latin/Vietnamese (`C3..C6`, `E1 BA/BB`),
    // stream the rest in SIMD.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        let lead = unsafe { *bytes.get_unchecked(span_start) };
        if lead == 0xE3 || (COMPAT && lead == 0xEF) {
            let before = i;
            if TIER == TIER_WIDE && cpu::level() >= cpu::AVX512_VBMI2 && cpu::has_gfni_bmi2() && i >= 2 && i + 64 <= len
            {
                unsafe { wide::stream_kana_nfd_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 64;
            } else if ((TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2)
                || (TIER == TIER_WIDE && cpu::level() >= cpu::AVX2))
                && i + 46 <= len
            {
                unsafe { avx2::stream_kana_nfd_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 46;
            }
            if i > before {
                *written = i;
                calm_since = i;
            }
        } else if (lead & 0xFE) == 0xCE && i >= 1 {
            let before = i;
            if TIER == TIER_WIDE && cpu::level() >= cpu::AVX512_VBMI2 && cpu::has_gfni_bmi2() && i + 64 <= len {
                unsafe { wide::stream_greek_nfd_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 64;
            } else if TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2 && i + 33 <= len {
                unsafe { avx2::stream_greek_nfd_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 33;
            }
            if i > before {
                *written = i;
                calm_since = i;
            }
        } else if (lead.wrapping_sub(0xC3) <= 2
            || lead == 0xC6
            || (lead == 0xE1
                && span_start + 1 < len
                && (unsafe { *bytes.get_unchecked(span_start + 1) } & 0xFE) == 0xBA))
            && i >= 2
        {
            let before = i;
            if TIER == TIER_WIDE && cpu::level() >= cpu::AVX512_VBMI2 && cpu::has_gfni_bmi2() && i + 64 <= len {
                unsafe { wide::stream_latin_nfd_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 64;
            } else if TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2 {
                if (lead == 0xC6 || lead == 0xE1) && i + 34 <= len {
                    unsafe { avx2::stream_viet_nfd_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
                    stream_retry = i + 34;
                } else if i + 46 <= len {
                    unsafe { avx2::stream_latin_nfd_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
                    stream_retry = i + 46;
                }
            }
            if i > before {
                *written = i;
                calm_since = i;
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    if TIER == TIER_NEON {
        let lead = unsafe { *bytes.get_unchecked(span_start) };
        if (lead == 0xE3 || (COMPAT && lead == 0xEF)) && i + 46 <= len {
            let before = i;
            neon::stream_kana_nfd_neon::<COMPAT>(bytes, &mut i, &mut dst);
            stream_retry = i + 46;
            if i > before {
                *written = i;
                calm_since = i;
            }
        } else if (lead & 0xFE) == 0xCE && i >= 1 && i + 33 <= len {
            let before = i;
            neon::stream_greek_nfd_neon::<COMPAT>(bytes, &mut i, &mut dst);
            stream_retry = i + 33;
            if i > before {
                *written = i;
                calm_since = i;
            }
        } else if (lead.wrapping_sub(0xC3) <= 2
            || lead == 0xC6
            || (lead == 0xE1
                && span_start + 1 < len
                && (unsafe { *bytes.get_unchecked(span_start + 1) } & 0xFE) == 0xBA))
            && i >= 2
        {
            let before = i;
            if (lead == 0xC6 || lead == 0xE1) && i + 34 <= len {
                neon::stream_viet_nfd_neon::<COMPAT>(bytes, &mut i, &mut dst);
                stream_retry = i + 34;
            } else if i + 46 <= len {
                neon::stream_latin_nfd_neon::<COMPAT>(bytes, &mut i, &mut dst);
                stream_retry = i + 46;
            }
            if i > before {
                *written = i;
                calm_since = i;
            }
        }
    }

    while i < len {
        if (i - calm_since >= 16 || (i >= stream_retry && i > calm_since)) && len - i >= 64 {
            return i;
        }
        let mut b0 = unsafe { *bytes.get_unchecked(i) };

        // 1. Fast 8 B ASCII SWAR skip (lands directly on the next non-ASCII byte!).
        if b0 < 0x80 {
            if i + 8 <= len {
                let hi = u64::from_le(unsafe { (bytes.as_ptr().add(i) as *const u64).read_unaligned() })
                    & 0x8080_8080_8080_8080;
                if hi == 0 {
                    i += 8;
                    continue;
                }
                i += (hi.trailing_zeros() / 8) as usize;
                b0 = unsafe { *bytes.get_unchecked(i) };
            } else {
                i += 1;
                continue;
            }
        }

        // 2. Fast Latin-1 + Latin Extended-A (`C3..C5` = `U+00C0..=U+017F`, 192-entry packed LUT, single `u32` store!).
        let lat_row = b0.wrapping_sub(0xC3);
        if lat_row <= 2 {
            let b1 = unsafe { *bytes.get_unchecked(i + 1) };
            let word = LATIN_NFD_UTF8[((lat_row as usize) << 6) | (b1 & 63) as usize];
            if word == 0 || (!COMPAT && word == 1) {
                i += 2;
                continue;
            }
            if word > 1 && is_hard_nfd_boundary(bytes, i + 2) {
                if *written < i {
                    dst.push_range(bytes, *written, i);
                }
                dst.push_latin_nfd(word);
                *written = i + 2;
                i += 2;
                calm_since = i;
                continue;
            }
        }

        // 3. Fast Hangul NFC -> NFD/NFKD streaming loop (`EA B0..ED 9E`):
        //    AVX-512 VBMI2 + GFNI kernel streams fixed 60 B blocks of Hangul, ASCII and calm characters;
        //    the AVX2 kernel streams 16 B blocks of Hangul and ASCII;
        //    portable fallback uses branchless reciprocal multiply + single `u64` store.
        if b0.wrapping_sub(0xEA) <= 3 && i + 3 <= len {
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if (TIER == TIER_WIDE
                && cpu::level() >= cpu::AVX512_VBMI2
                && cpu::has_gfni_bmi2()
                && i >= 2
                && i + 64 <= len)
                || (TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2 && i + 18 <= len)
            {
                let hb1 = unsafe { *bytes.get_unchecked(i + 1) };
                let hb2 = unsafe { *bytes.get_unchecked(i + 2) };
                let cp = (((b0 & 0x0F) as u32) << 12) | (((hb1 & 0x3F) as u32) << 6) | ((hb2 & 0x3F) as u32);
                if cp.wrapping_sub(S_BASE) < S_COUNT {
                    if *written < i {
                        dst.push_range(bytes, *written, i);
                    }
                    let before = i;
                    if TIER == TIER_WIDE {
                        unsafe { wide::stream_hangul_nfd_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
                    } else {
                        unsafe { avx2::stream_hangul_nfd_avx2(bytes, &mut i, &mut dst) };
                    }
                    if i > before {
                        *written = i;
                        calm_since = i;
                        continue;
                    }
                }
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
            if TIER == TIER_NEON && i + 10 <= len {
                let hb1 = unsafe { *bytes.get_unchecked(i + 1) };
                let hb2 = unsafe { *bytes.get_unchecked(i + 2) };
                let cp = (((b0 & 0x0F) as u32) << 12) | (((hb1 & 0x3F) as u32) << 6) | ((hb2 & 0x3F) as u32);
                if cp.wrapping_sub(S_BASE) < S_COUNT {
                    if *written < i {
                        dst.push_range(bytes, *written, i);
                    }
                    let before = i;
                    neon::stream_hangul_nfd_neon(bytes, &mut i, &mut dst);
                    if i > before {
                        *written = i;
                        calm_since = i;
                        continue;
                    }
                }
            }
            let mut flushed = false;
            loop {
                if i < len && unsafe { *bytes.get_unchecked(i) } < 0x80 {
                    if flushed && i + 1 < len && unsafe { *bytes.get_unchecked(i + 1) }.wrapping_sub(0xEA) <= 3 {
                        dst.push_u8(unsafe { *bytes.get_unchecked(i) });
                        i += 1;
                        *written = i;
                        calm_since = i;
                        continue;
                    }
                    break;
                }
                if i + 3 > len {
                    break;
                }
                let hb0 = unsafe { *bytes.get_unchecked(i) };
                if hb0.wrapping_sub(0xEA) > 3 {
                    break;
                }
                let hb1 = unsafe { *bytes.get_unchecked(i + 1) };
                let hb2 = unsafe { *bytes.get_unchecked(i + 2) };
                let cp = (((hb0 & 0x0F) as u32) << 12) | (((hb1 & 0x3F) as u32) << 6) | ((hb2 & 0x3F) as u32);
                let s_idx = cp.wrapping_sub(S_BASE);
                if s_idx >= S_COUNT {
                    break;
                }
                if !flushed {
                    if *written < i {
                        dst.push_range(bytes, *written, i);
                    }
                    flushed = true;
                }
                dst.push_hangul_nfd(s_idx);
                i += 3;
                *written = i;
                calm_since = i;
            }
            if flushed {
                continue;
            }
        }

        // 4. Fast Japanese Kana `±1`/`±2` bitmask algebra (`3040..307F` & `30A0..30DF`, zero hash lookup!).
        if b0 == 0xE3 {
            let b1 = unsafe { *bytes.get_unchecked(i + 1) };
            let b2 = unsafe { *bytes.get_unchecked(i + 2) };
            let cp = 0x3000u32 | (((b1 & 0x3F) as u32) << 6) | (b2 & 0x3F) as u32;
            let h = kana_idx(cp);
            if h < 64 {
                let delta = if ((KANA_DAKUTEN_64 >> h) & 1) != 0 {
                    1u8
                } else if ((KANA_HANDAKUTEN_64 >> h) & 1) != 0 {
                    2u8
                } else {
                    0u8
                };
                if delta != 0 {
                    if is_hard_nfd_boundary(bytes, i + 3) {
                        if *written < i {
                            dst.push_range(bytes, *written, i);
                        }
                        dst.push_kana_nfd(b1, b2, delta);
                        *written = i + 3;
                        i += 3;
                        calm_since = i;
                        continue;
                    }
                } else {
                    // Proven calm unvoiced Hiragana/Katakana in both NFD & NFKD!
                    i += 3;
                    continue;
                }
            }
        }

        // 5. Fast CJK `E4..E9` (100% calm in both NFD & NFKD).
        if b0.wrapping_sub(0xE4) <= 5 {
            i += 3;
            continue;
        }

        // 6. Fast Cyrillic `D0/D1` (`й`/`Й`/`ё`/`Ё` + calm letters).
        if b0 == 0xD0 {
            let b1 = unsafe { *bytes.get_unchecked(i + 1) };
            if b1 >= 0x9A && b1 != 0xB9 {
                i += 2;
                continue;
            }
            if (b1 == 0xB9 || b1 == 0x99) && is_hard_nfd_boundary(bytes, i + 2) {
                if *written < i {
                    dst.push_range(bytes, *written, i);
                }
                dst.push_4(0xD0, b1 - 1, 0xCC, 0x86);
                *written = i + 2;
                i += 2;
                calm_since = i;
                continue;
            }
            if b1 == 0x81 && is_hard_nfd_boundary(bytes, i + 2) {
                if *written < i {
                    dst.push_range(bytes, *written, i);
                }
                dst.push_4(0xD0, 0x95, 0xCC, 0x88);
                *written = i + 2;
                i += 2;
                calm_since = i;
                continue;
            }
        } else if b0 == 0xD1 {
            let b1 = unsafe { *bytes.get_unchecked(i + 1) };
            if b1 < 0x90 {
                i += 2;
                continue;
            }
            if b1 == 0x91 && is_hard_nfd_boundary(bytes, i + 2) {
                if *written < i {
                    dst.push_range(bytes, *written, i);
                }
                dst.push_4(0xD0, 0xB5, 0xCC, 0x88);
                *written = i + 2;
                i += 2;
                calm_since = i;
                continue;
            }
        }

        if !portable::is_stage2_hit::<true, COMPAT>(bytes, i, b0) {
            i += portable::utf8_char_len(b0);
            continue;
        }

        let (c, next_i) = decode_utf8(bytes, i);
        let id = prop_id(c);
        let calm = if COMPAT { is_nfkd_calm(id) } else { is_nfd_calm(id) };
        if calm {
            i = next_i;
            continue;
        }

        // Fast isolated single-char decomposition (`č`, `ř`, `أ`, `Ω`, `ﬁ`, `²`):
        let (_, flags) = prop_meta(id);
        let next_boundary = is_hard_nfd_boundary(bytes, next_i) || {
            let (nc, _) = decode_utf8(bytes, next_i);
            let nid = prop_id(nc);
            (if COMPAT { is_nfkd_calm(nid) } else { is_nfd_calm(nid) }) || (COMPAT && is_compat_left_reset(nc, nid))
        };
        if next_boundary {
            if (flags & decomp_mask) != 0 {
                if *written < i {
                    dst.push_range(bytes, *written, i);
                }
                let word = if COMPAT && (flags & FLAG_COMPAT_DECOMP) != 0 {
                    compat_mph(c)
                } else {
                    decomp_mph(c)
                };
                dst.push_mph_utf8(word);
                *written = next_i;
                calm_since = next_i;
            }
            i = next_i;
            continue;
        }

        let (en, already_norm) = verify_nfd_span::<COMPAT>(bytes, id, next_i);
        if !already_norm {
            let out_len = normalize_nfd_span_into::<COMPAT>(bytes, i, en, &mut buf);
            if *written < i {
                dst.push_range(bytes, *written, i);
            }
            for &(cp, _) in &buf.as_mut_slice()[..out_len] {
                dst.push_utf8_cp(cp);
            }
            *written = en;
            calm_since = en;
        }
        i = en;
    }

    len
}
