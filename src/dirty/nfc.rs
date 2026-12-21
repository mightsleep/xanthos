//! Out-of-line dirty-run normalizers for NFC and NFKC.

use super::*;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
use crate::neon;
use crate::portable;
use crate::tables::*;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::{avx2, cpu, wide};

/// Decomposes (canonically if `!COMPAT`, compatibly if `COMPAT`), canonically orders, and
/// canonically composes `&bytes[span_start..span_end]` into `buf`, returning the number of
/// composed scalar values in `buf.as_mut_slice()[..out_len]`.
#[inline(always)]
pub(crate) fn normalize_span_into<const COMPAT: bool>(
    bytes: &[u8],
    span_start: usize,
    span_end: usize,
    buf: &mut SpanBuf,
) -> usize {
    let n = normalize_nfd_span_into::<COMPAT>(bytes, span_start, span_end, buf);
    let slice = buf.as_mut_slice();

    // 3. Canonical composition (UAX #15 D117).
    let mut starter_idx: Option<usize> = None;
    let mut last_ccc = 0u8;
    let mut out_len = 0usize;
    for k in 0..n {
        let (ch, ccc) = slice[k];
        if let Some(si) = starter_idx {
            let unblocked = last_ccc == 0 || last_ccc < ccc;
            if unblocked && let Some(composed) = compose_pair(slice[si].0, ch) {
                slice[si] = (composed, 0);
                continue;
            }
        }
        if ccc == 0 {
            starter_idx = Some(out_len);
            last_ccc = 0;
        } else {
            last_ccc = ccc;
        }
        slice[out_len] = (ch, ccc);
        out_len += 1;
    }

    out_len
}

#[inline(always)]
pub(crate) fn emit_span_with_buf<const COMPAT: bool>(
    text: &str,
    span_start: usize,
    span_end: usize,
    buf: &mut SpanBuf,
    out: &mut Out,
    written: &mut usize,
) -> bool {
    let bytes = text.as_bytes();
    let out_len = normalize_span_into::<COMPAT>(bytes, span_start, span_end, buf);
    let result = &buf.as_mut_slice()[..out_len];

    if !out.active {
        let orig = &bytes[span_start..span_end];
        let mut pos = 0usize;
        let mut same = true;
        let mut enc = [0u8; 4];
        for &(cp, _) in result {
            // SAFETY: every `cp` is a valid Unicode scalar value.
            let ch = unsafe { char::from_u32_unchecked(cp) };
            let s = ch.encode_utf8(&mut enc).as_bytes();
            if pos + s.len() > orig.len() || &orig[pos..pos + s.len()] != s {
                same = false;
                break;
            }
            pos += s.len();
        }
        if same && pos == orig.len() {
            return false;
        }
        let v = out.activate(&text[..span_start], text.len(), written);
        let mut dst = DstBuf::new(v);
        for &(cp, _) in result {
            dst.push_utf8_cp(cp);
        }
        *written = span_end;
        true
    } else {
        let v = out.as_mut_vec();
        let mut dst = DstBuf::new(v);
        if *written < span_start {
            dst.push_range(bytes, *written, span_start);
        }
        for &(cp, _) in result {
            dst.push_utf8_cp(cp);
        }
        *written = span_end;
        true
    }
}

/// After a calm non-ASCII character the dirty run walks slower than the SIMD scanner, so it hands
/// back unless a `U+0300..037F` mark (lead byte `CC`/`CD`, never a continuation byte) starts
/// within the next 16 B, where the walk is cheaper than re-entering.
#[inline(always)]
fn no_mark_ahead(bytes: &[u8], i: usize) -> bool {
    if i + 16 > bytes.len() {
        return false;
    }
    // SAFETY: `i + 16 <= bytes.len()`.
    let (w0, w1) = unsafe {
        let p = bytes.as_ptr().add(i);
        (
            u64::from_le((p as *const u64).read_unaligned()),
            u64::from_le((p.add(8) as *const u64).read_unaligned()),
        )
    };
    const FE: u64 = 0xFEFE_FEFE_FEFE_FEFE;
    const CC: u64 = 0xCCCC_CCCC_CCCC_CCCC;
    (portable::zero_lane((w0 & FE) ^ CC) | portable::zero_lane((w1 & FE) ^ CC)) == 0
}

/// Cold out-of-line dirty-run normalizer for NFC / NFKC:
/// Uses raw-pointer streaming (`DstBuf`), case-symmetric Latin-1 composition, algebraic Hangul
/// `L+V(+T)` streaming, `±1`/`±2` Kana bitmask composition, Cyrillic `й`/`ё` fast path, and 8 B
/// ASCII SWAR until 128 consecutive calm bytes are encountered.
///
/// `TIER` is the caller's dispatch level (`TIER_PORTABLE`, `TIER_AVX2`, `TIER_WIDE`): a Hangul kernel
/// runs only from entry points of its own level, so each level keeps its own (tested) path on any CPU.
#[cold]
#[inline(never)]
pub(crate) fn normalize_dirty_run<const COMPAT: bool, const TIER: u8>(
    text: &str,
    span_start: usize,
    span_end: usize,
    known_comp: Option<u32>,
    out: &mut Out,
    written: &mut usize,
) -> usize {
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let bad_mask = if COMPAT {
        3 | FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        3 | FLAG_DECOMP
    };
    let bytes = text.as_bytes();
    let mut buf = SpanBuf::new();
    if let Some(comp) = known_comp {
        let v = out.activate(&text[..span_start], bytes.len(), written);
        let mut dst = DstBuf::new(v);
        if *written < span_start {
            dst.push_range(bytes, *written, span_start);
        }
        dst.push_utf8_cp(comp);
        *written = span_end;
    } else if COMPAT && {
        let (c0, next0) = decode_utf8(bytes, span_start);
        next0 == span_end && (prop_meta(prop_id(c0)).1 & FLAG_COMPAT_DECOMP) != 0 && {
            let word = compat_mph(c0);
            if (word & (MPH_LEFT_RESET | MPH_ALREADY_NFC)) == (MPH_LEFT_RESET | MPH_ALREADY_NFC) {
                let v = out.activate(&text[..span_start], bytes.len(), written);
                let mut dst = DstBuf::new(v);
                if *written < span_start {
                    dst.push_range(bytes, *written, span_start);
                }
                dst.push_mph_utf8(word);
                *written = span_end;
                true
            } else {
                false
            }
        }
    } {
        // Already emitted directly without `SpanBuf` or `compose_pair`.
    } else {
        let changed = emit_span_with_buf::<COMPAT>(text, span_start, span_end, &mut buf, out, written);
        if !changed {
            return span_end;
        }
    }

    let len = bytes.len();
    let v = out.as_mut_vec();
    let mut dst = DstBuf::new(v);
    let mut i = span_end;
    let mut calm_since = i;
    #[allow(unused_mut)]
    let mut stream_retry = usize::MAX;

    // If we just composed a Japanese Kana (`E3`), Greek (`CE/CF`), or Latin/Vietnamese (`ASCII + CC`),
    // stream the rest of the run in SIMD immediately so the scalar loop never stalls on dense diacritics.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        let lead = unsafe { *bytes.get_unchecked(span_start) };
        if (lead == 0xE3 || (COMPAT && lead == 0xEF)) && i >= 3 {
            let before = i;
            if TIER == TIER_WIDE && cpu::level() >= cpu::AVX512_VBMI2 && i + 66 <= len {
                unsafe { wide::stream_kana_nfc_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 66;
            } else if TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2 && i + 34 <= len {
                unsafe { avx2::stream_kana_nfc_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 34;
            }
            if i > before {
                *written = i;
                calm_since = i;
            }
        } else if (lead & 0xFE) == 0xCE && i >= 4 {
            let before = i;
            if TIER == TIER_WIDE && cpu::level() >= cpu::AVX512_VBMI2 && i + 64 <= len {
                unsafe { wide::stream_greek_nfc_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 64;
            } else if TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2 && i + 32 <= len {
                unsafe { avx2::stream_greek_nfc_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 32;
            }
            if i > before {
                *written = i;
                calm_since = i;
            }
        } else if (lead & 0xFE) == 0xD8 && i >= 4 {
            let before = i;
            if TIER == TIER_WIDE && cpu::level() >= cpu::AVX512_VBMI2 && i + 64 <= len {
                unsafe { wide::stream_arabic_nfc_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 64;
            } else if TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2 && i + 32 <= len {
                unsafe { avx2::stream_arabic_nfc_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 32;
            }
            if i > before {
                *written = i;
                calm_since = i;
            }
        } else if lead == 0xE0
            && span_start + 1 < len
            && (unsafe { *bytes.get_unchecked(span_start + 1) } & 0xFE) == 0xAE
            && i >= 6
        {
            let before = i;
            if TIER == TIER_WIDE && cpu::level() >= cpu::AVX512_VBMI2 && i + 64 <= len {
                unsafe { wide::stream_tamil_nfc_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 64;
            } else if TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2 && i + 34 <= len {
                unsafe { avx2::stream_tamil_nfc_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 34;
            }
            if i > before {
                *written = i;
                calm_since = i;
            }
        } else if lead < 0x80 && i >= 3 {
            let before = i;
            if TIER == TIER_WIDE && cpu::level() >= cpu::AVX512_VBMI2 && i + 65 <= len {
                unsafe { wide::stream_latin_nfc_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 65;
            } else if TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2 && i + 44 <= len {
                unsafe { avx2::stream_latin_nfc_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
                stream_retry = i + 44;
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
        if (lead == 0xE3 || (COMPAT && lead == 0xEF)) && i >= 3 && i + 44 <= len {
            let before = i;
            neon::stream_kana_nfc_neon::<COMPAT>(bytes, &mut i, &mut dst);
            stream_retry = i + 44;
            if i > before {
                *written = i;
                calm_since = i;
            }
        } else if (lead & 0xFE) == 0xCE && i >= 4 && i + 32 <= len {
            let before = i;
            neon::stream_greek_nfc_neon::<COMPAT>(bytes, &mut i, &mut dst);
            stream_retry = i + 32;
            if i > before {
                *written = i;
                calm_since = i;
            }
        } else if (lead & 0xFE) == 0xD8 && i >= 4 && i + 32 <= len {
            let before = i;
            neon::stream_arabic_nfc_neon::<COMPAT>(bytes, &mut i, &mut dst);
            stream_retry = i + 32;
            if i > before {
                *written = i;
                calm_since = i;
            }
        } else if lead == 0xE0
            && span_start + 1 < len
            && (unsafe { *bytes.get_unchecked(span_start + 1) } & 0xFE) == 0xAE
            && i >= 6
            && i + 34 <= len
        {
            let before = i;
            neon::stream_tamil_nfc_neon::<COMPAT>(bytes, &mut i, &mut dst);
            stream_retry = i + 34;
            if i > before {
                *written = i;
                calm_since = i;
            }
        } else if lead < 0x80 && i >= 3 && i + 44 <= len {
            let before = i;
            neon::stream_latin_nfc_neon::<COMPAT>(bytes, &mut i, &mut dst);
            stream_retry = i + 44;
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

        // 1. Fast ASCII SWAR + pre-encoded UTF-8 Latin (`ascii + CC xx -> 2B UTF-8`) path.
        if b0 < 0x80 {
            if i + 9 <= len {
                let hi = u64::from_le(unsafe { (bytes.as_ptr().add(i) as *const u64).read_unaligned() })
                    & 0x8080_8080_8080_8080;
                if hi == 0 && unsafe { *bytes.get_unchecked(i + 8) } < 0x80 {
                    i += 8;
                    continue;
                }
                // Land directly on the last ASCII byte before the first non-ASCII one and fall
                // straight through to the `CC` check without re-entering the outer loop.
                let k = (hi.trailing_zeros() / 8) as usize;
                if k >= 2 {
                    i += k - 1;
                    b0 = unsafe { *bytes.get_unchecked(i) };
                }
            }
            if i + 2 < len && unsafe { *bytes.get_unchecked(i + 1) } == 0xCC {
                if i + 3 >= len || unsafe { *bytes.get_unchecked(i + 3) } < 0x80 {
                    let b2 = unsafe { *bytes.get_unchecked(i + 2) };
                    if b0 >= 0x40 {
                        let utf8 = ASCII_MARK_UTF8[(((b2 & 0x3F) as usize) << 6) | (b0 & 0x3F) as usize];
                        if utf8 != 0 && utf8 != 0xFFFF {
                            if *written < i {
                                dst.push_range(bytes, *written, i);
                            }
                            dst.ensure(16);
                            unsafe {
                                (dst.dst as *mut u16).write_unaligned(utf8.to_le());
                                dst.dst = dst.dst.add(2);
                            }
                            *written = i + 3;
                            i += 3;
                            calm_since = i;
                            continue;
                        }
                        if utf8 == 0 {
                            i += 3;
                            continue;
                        }
                    }
                    let b = 0x0300u32 | (b2 & 0x3F) as u32;
                    if let Some(comp) = compose_table(b0 as u32, b) {
                        if *written < i {
                            dst.push_range(bytes, *written, i);
                        }
                        dst.push_utf8_cp(comp);
                        *written = i + 3;
                        i += 3;
                        calm_since = i;
                        continue;
                    }
                    i += 3;
                    continue;
                }
                // Fast algebraic 2-mark Vietnamese (`[ascii, CC, m1, CC, m2] -> [E1, BA/BB, b2]`).
                if i + 4 < len
                    && unsafe { *bytes.get_unchecked(i + 3) } == 0xCC
                    && (i + 5 >= len || unsafe { *bytes.get_unchecked(i + 5) } < 0x80)
                    && let Some((b1, b2)) = compose_viet_2m(b0, unsafe { *bytes.get_unchecked(i + 2) }, unsafe {
                        *bytes.get_unchecked(i + 4)
                    })
                {
                    if *written < i {
                        dst.push_range(bytes, *written, i);
                    }
                    dst.push_3(0xE1, b1, b2);
                    *written = i + 5;
                    i += 5;
                    calm_since = i;
                    continue;
                }
            }
            i += 1;
            continue;
        }

        // 2. Fast Hangul NFD streaming loop: `L (E1 84 80..92) + V (E1 85 A1..B5) [+ T (E1 86/87)]`.
        //    AVX-512 VBMI2 + GFNI kernel streams fixed 48 B blocks of Hangul, ASCII and calm characters;
        //    the AVX2 kernel streams fixed 56 B blocks of the same;
        //    portable fallback uses branchless `T` decode + single `u32` store.
        if b0 == 0xE1 && i + 6 <= len && unsafe { *bytes.get_unchecked(i + 1) } == 0x84 {
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if ((TIER == TIER_WIDE && cpu::level() >= cpu::AVX512_VBMI2 && cpu::has_gfni_bmi2())
                || (TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2))
                && i >= 8
                && i + 64 <= len
                && unsafe { *bytes.get_unchecked(i + 2) } <= 0x92
            {
                if *written < i {
                    dst.push_range(bytes, *written, i);
                    *written = i;
                }
                let before = i;
                if TIER == TIER_WIDE {
                    unsafe { wide::stream_hangul_nfc_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
                } else {
                    unsafe { avx2::stream_hangul_nfc_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
                }
                if i > before {
                    *written = i;
                    calm_since = i;
                    continue;
                }
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
            if TIER == TIER_NEON && i >= 8 && i + 32 <= len && unsafe { *bytes.get_unchecked(i + 2) } <= 0x92 {
                if *written < i {
                    dst.push_range(bytes, *written, i);
                    *written = i;
                }
                let before = i;
                neon::stream_hangul_nfc_neon::<COMPAT>(bytes, &mut i, &mut dst);
                if i > before {
                    *written = i;
                    calm_since = i;
                    continue;
                }
            }
            let mut flushed = false;
            loop {
                if i < len && unsafe { *bytes.get_unchecked(i) } < 0x80 {
                    // Only consume an inline ASCII separator if the very next byte is another
                    // Hangul `L` jamo (`E1 84`), so `verify_span` can never rewind past `*written`.
                    if flushed
                        && i + 2 < len
                        && unsafe { *bytes.get_unchecked(i + 1) == 0xE1 && *bytes.get_unchecked(i + 2) == 0x84 }
                    {
                        dst.push_u8(unsafe { *bytes.get_unchecked(i) });
                        i += 1;
                        *written = i;
                        calm_since = i;
                        continue;
                    }
                    break;
                }
                if i + 6 > len || unsafe { *bytes.get_unchecked(i) != 0xE1 || *bytes.get_unchecked(i + 1) != 0x84 } {
                    break;
                }
                let b2 = unsafe { *bytes.get_unchecked(i + 2) };
                if b2 > 0x92 || unsafe { *bytes.get_unchecked(i + 3) != 0xE1 || *bytes.get_unchecked(i + 4) != 0x85 } {
                    break;
                }
                let v2 = unsafe { *bytes.get_unchecked(i + 5) };
                if v2.wrapping_sub(0xA1) > 20 {
                    break;
                }
                let l_idx = (b2 - 0x80) as u32;
                let v_idx = (v2 - 0xA1) as u32;
                let mut cp = S_BASE + (l_idx * V_COUNT + v_idx) * T_COUNT;
                // Branchless trailing `T` (`E1 86 A8..BF` or `E1 87 80..82`) eliminates the 40/60 mispredict!
                let next = if i + 9 <= len {
                    let t0 = unsafe { *bytes.get_unchecked(i + 6) };
                    let t1 = unsafe { *bytes.get_unchecked(i + 7) };
                    let t2 = unsafe { *bytes.get_unchecked(i + 8) };
                    let is_e1 = t0 == 0xE1;
                    let is_t6 = (is_e1 & (t1 == 0x86) & (t2 >= 0xA8)) as u32;
                    let is_t7 = (is_e1 & (t1 == 0x87) & (t2 <= 0x82)) as u32;
                    let t_idx = is_t6 * t2.wrapping_sub(0xA7) as u32 + is_t7 * (t2.wrapping_sub(0x80) as u32 + 25);
                    cp += t_idx;
                    i + 6 + ((is_t6 | is_t7) as usize) * 3
                } else {
                    i + 6
                };
                let boundary = if next + 2 < len {
                    let nb = unsafe { *bytes.get_unchecked(next) };
                    let fast_ok = (nb < 0x80)
                        | ((nb == 0xE1)
                            & (unsafe { *bytes.get_unchecked(next + 1) } == 0x84)
                            & (unsafe { *bytes.get_unchecked(next + 2) } <= 0x92));
                    if fast_ok {
                        true
                    } else {
                        let (nc, _) = decode_utf8(bytes, next);
                        prop_id(nc) <= max_calm
                    }
                } else if next >= len || unsafe { *bytes.get_unchecked(next) } < 0x80 {
                    true
                } else {
                    let (nc, _) = decode_utf8(bytes, next);
                    prop_id(nc) <= max_calm
                };
                if !boundary {
                    break;
                }
                if !flushed {
                    if *written < i {
                        dst.push_range(bytes, *written, i);
                    }
                    flushed = true;
                }
                dst.push_utf8_3(cp);
                i = next;
                *written = i;
                calm_since = i;
            }
            if flushed {
                continue;
            }
        }

        // 3. Fast Japanese Kana `±1`/`±2` bitmask composition (`E3 xx yy` + `E3 82 99/9A`, zero hash lookup!).
        if b0 == 0xE3
            && i + 6 <= len
            && unsafe { *bytes.get_unchecked(i + 3) == 0xE3 && *bytes.get_unchecked(i + 4) == 0x82 }
        {
            let b5 = unsafe { *bytes.get_unchecked(i + 5) };
            if b5 == 0x99 || b5 == 0x9A {
                let a = 0x3000u32
                    | (((unsafe { *bytes.get_unchecked(i + 1) } & 0x3F) as u32) << 6)
                    | (unsafe { *bytes.get_unchecked(i + 2) } & 0x3F) as u32;
                let comp = compose_kana_fast(a, b5);
                if comp != 0 {
                    let next = i + 6;
                    let boundary = if next >= len
                        || unsafe { *bytes.get_unchecked(next) } < 0x80
                        || unsafe { *bytes.get_unchecked(next) }.wrapping_sub(0xE4) <= 5
                    {
                        true
                    } else if !COMPAT && unsafe { *bytes.get_unchecked(next) } == 0xE3 && next + 2 < len {
                        let n1 = unsafe { *bytes.get_unchecked(next + 1) };
                        (n1 != 0x80 && n1 != 0x82)
                            || (n1 == 0x82
                                && unsafe {
                                    *bytes.get_unchecked(next + 2) != 0x99 && *bytes.get_unchecked(next + 2) != 0x9A
                                })
                    } else {
                        let (nc, _) = decode_utf8(bytes, next);
                        prop_id(nc) <= max_calm
                    };
                    if boundary {
                        if *written < i {
                            dst.push_range(bytes, *written, i);
                        }
                        dst.push_utf8_3(comp);
                        *written = next;
                        i = next;
                        calm_since = i;
                        continue;
                    }
                } else if prop_id(a) == 1 {
                    // Rare Kana composition (`う+3099 -> ゔ`, `ウ+3099 -> ヴ`, etc.) via `compose_table`.
                    let next = i + 6;
                    let boundary = next >= len
                        || unsafe { *bytes.get_unchecked(next) } < 0x80
                        || unsafe { *bytes.get_unchecked(next) }.wrapping_sub(0xE4) <= 5;
                    if boundary {
                        let b = 0x3099u32 + (b5 - 0x99) as u32;
                        if let Some(c_tbl) = compose_table(a, b) {
                            if *written < i {
                                dst.push_range(bytes, *written, i);
                            }
                            dst.push_utf8_3(c_tbl);
                            *written = next;
                            i = next;
                            calm_since = i;
                            continue;
                        }
                    }
                }
            }
        }

        // 4. Fast Cyrillic `и/И + CC 86 -> й/Й` and `е/Е + CC 88 -> ё/Ё` (zero hash lookup!).
        if b0 == 0xD0 && i + 4 <= len && unsafe { *bytes.get_unchecked(i + 2) } == 0xCC {
            let b1 = unsafe { *bytes.get_unchecked(i + 1) };
            let b3 = unsafe { *bytes.get_unchecked(i + 3) };
            let next = i + 4;
            let next_ok = next >= len
                || unsafe { *bytes.get_unchecked(next) } < 0x80
                || (unsafe { *bytes.get_unchecked(next) } & 0xFE) == 0xD0;
            if next_ok {
                if (b1 & !0x20) == 0x98 && b3 == 0x86 {
                    if *written < i {
                        dst.push_range(bytes, *written, i);
                    }
                    dst.push_2(0xD0, b1 + 1);
                    *written = next;
                    i = next;
                    calm_since = i;
                    continue;
                }
                if (b1 & !0x20) == 0x95 && b3 == 0x88 {
                    if *written < i {
                        dst.push_range(bytes, *written, i);
                    }
                    if b1 == 0x95 {
                        dst.push_2(0xD0, 0x81);
                    } else {
                        dst.push_2(0xD1, 0x91);
                    }
                    *written = next;
                    i = next;
                    calm_since = i;
                    continue;
                }
            }
        }

        if !portable::is_stage2_hit::<false, COMPAT>(bytes, i, b0) {
            i += portable::utf8_char_len(b0);
            if no_mark_ahead(bytes, i) {
                return i;
            }
            continue;
        }

        let (mut c, mut next_i) = decode_utf8(bytes, i);
        let mut id = prop_id(c);
        if id <= max_calm {
            i = next_i;
            if no_mark_ahead(bytes, i) {
                return i;
            }
            continue;
        }

        // Fast 2-char NFD composition: `prev` has `!canon_d + compose_first`,
        // `c` has `qc == Maybe && !decomp`, and `next_i` is calm (or EOF).
        let (_, flags) = prop_meta(id);
        // Zero-rewind homomorphic compat streaming: emit `MPH_LEFT_RESET | MPH_ALREADY_NFC`
        // chars directly into `dst` with 1-char lookahead, bypassing `SpanBuf` and `compose_pair`.
        if COMPAT && (flags & FLAG_COMPAT_DECOMP) != 0 && {
            let mut word = compat_mph(c);
            if (word & (MPH_LEFT_RESET | MPH_ALREADY_NFC)) == (MPH_LEFT_RESET | MPH_ALREADY_NFC) {
                let mut emitted_current = false;
                loop {
                    if next_i >= len || unsafe { *bytes.get_unchecked(next_i) } < 0x80 {
                        if *written < i {
                            dst.push_range(bytes, *written, i);
                        }
                        dst.push_mph_utf8(word);
                        *written = next_i;
                        calm_since = next_i;
                        i = next_i;
                        emitted_current = true;
                        break;
                    }
                    let (nc, nend) = decode_utf8(bytes, next_i);
                    let nid = prop_id(nc);
                    if nid <= max_calm {
                        if *written < i {
                            dst.push_range(bytes, *written, i);
                        }
                        dst.push_mph_utf8(word);
                        *written = next_i;
                        calm_since = next_i;
                        i = next_i;
                        emitted_current = true;
                        break;
                    }
                    if (prop_meta(nid).1 & FLAG_COMPAT_DECOMP) != 0 {
                        let nword = compat_mph(nc);
                        if (nword & MPH_LEFT_RESET) != 0 {
                            if *written < i {
                                dst.push_range(bytes, *written, i);
                            }
                            dst.push_mph_utf8(word);
                            *written = next_i;
                            calm_since = next_i;
                            i = next_i;
                            c = nc;
                            id = nid;
                            next_i = nend;
                            if (nword & MPH_ALREADY_NFC) != 0 {
                                word = nword;
                                continue;
                            }
                            break;
                        }
                    }
                    break;
                }
                emitted_current
            } else {
                false
            }
        } {
            continue;
        } else if (flags & bad_mask) == QC_MAYBE
            && i > *written
            && (next_i >= len || unsafe { *bytes.get_unchecked(next_i) } < 0x80 || {
                let (nc, _) = decode_utf8(bytes, next_i);
                prop_id(nc) <= max_calm
            })
        {
            let prev = prev_char_boundary(bytes, i);
            let (sc, _) = decode_utf8(bytes, prev);
            let sid = prop_id(sc);
            if (sid & 2) == 0 {
                if (sid & 1) == 0 {
                    i = next_i;
                    continue;
                }
                if let Some(comp) = compose_pair(sc, c) {
                    if *written < prev {
                        dst.push_range(bytes, *written, prev);
                    }
                    dst.push_utf8_cp(comp);
                    *written = next_i;
                    i = next_i;
                    calm_since = i;
                    continue;
                } else {
                    i = next_i;
                    continue;
                }
            }
        }

        let (st, en, already_norm) = verify_span::<COMPAT>(bytes, i, c, id, next_i);
        if !already_norm {
            let out_len = normalize_span_into::<COMPAT>(bytes, st, en, &mut buf);
            let result = &buf.as_mut_slice()[..out_len];
            if *written < st {
                dst.push_range(bytes, *written, st);
            }
            for &(cp, _) in result {
                dst.push_utf8_cp(cp);
            }
            *written = en;
            calm_since = en;
        }
        i = en;
    }

    len
}
