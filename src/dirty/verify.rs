//! Zero-copy span verifiers for NFC, NFD, NFKC, and NFKD.

use super::*;
use crate::tables::*;

/// Inline zero-copy verifier for a non-calm span starting at non-calm code point `c` (at `pos`,
/// ending at `next_pos`, with property id `id > max_calm`).
///
/// Returns `(span_start, span_end, already_normalized)`.
#[inline(always)]
pub(crate) fn verify_span<const COMPAT: bool>(
    bytes: &[u8],
    pos: usize,
    c: u32,
    id: u8,
    next_pos: usize,
) -> (usize, usize, bool) {
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    if COMPAT && is_compat_left_reset(c, id) {
        // `c` has `FLAG_COMPAT_DECOMP` (`NFKC_QC == No`) and `COMPAT_LEFT_RESET`: it cannot
        // reorder left or compose with any preceding starter, so no rewind is needed.
        let mut cur_end = next_pos;
        while cur_end < bytes.len() {
            let (nc, nend) = decode_utf8(bytes, cur_end);
            let nid = prop_id(nc);
            if nid <= max_calm || is_compat_left_reset(nc, nid) {
                return (pos, cur_end, false);
            }
            cur_end = nend;
        }
        return (pos, cur_end, false);
    }
    let decomp_mask = if COMPAT {
        FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        FLAG_DECOMP
    };

    let mut ok = true;
    let (span_start, mut starter, mut starter_can_compose): (usize, u32, bool) = if pos > 0 {
        let prev = prev_char_boundary(bytes, pos);
        let (sc, _) = decode_utf8(bytes, prev);
        let sid = prop_id(sc);
        // `sc` is calm (`sid <= max_calm`): bit 1 (`2`) = `has_canon_decomp`, bit 0 (`1`) = `compose_first`.
        if (sid & 2) != 0 {
            ok = false;
        }
        (prev, sc, (sid & 1) != 0)
    } else {
        (0, u32::MAX, false)
    };

    let mut prev_ccc = 0u8;
    let mut cur_c = c;
    let mut cur_id = id;
    let mut cur_end = next_pos;

    loop {
        if ok {
            let (ccc, flags) = prop_meta(cur_id);
            let qc = flags & 3;
            if qc == QC_NO || (flags & decomp_mask) != 0 {
                ok = false;
            } else if ccc == 0 {
                // `cur_c` is a starter with `QC == Maybe` and no decomposition.
                if prev_ccc == 0 && starter_can_compose && compose_pair(starter, cur_c).is_some() {
                    ok = false;
                }
                starter = cur_c;
                starter_can_compose = (flags & FLAG_COMPOSE_FIRST) != 0;
                prev_ccc = 0;
            } else {
                // Non-starter (`ccc > 0`).
                if prev_ccc > ccc {
                    ok = false;
                } else {
                    if qc == QC_MAYBE
                        && (prev_ccc == 0 || prev_ccc < ccc)
                        && starter_can_compose
                        && compose_pair(starter, cur_c).is_some()
                    {
                        ok = false;
                    }
                    prev_ccc = ccc;
                }
            }
        }

        if cur_end >= bytes.len() {
            return (span_start, cur_end, ok);
        }
        let (nc, nend) = decode_utf8(bytes, cur_end);
        let nid = prop_id(nc);
        if nid <= max_calm || (COMPAT && is_compat_left_reset(nc, nid)) {
            // Hard NFC/NFKC boundary: `nc` is calm or a `COMPAT_LEFT_RESET` starter.
            return (span_start, cur_end, ok);
        }
        cur_c = nc;
        cur_id = nid;
        cur_end = nend;
    }
}

/// Fast-path verifier for an isolated single non-calm char `c` at `pos..next_pos` whose successor
/// at `next_pos` is ALREADY proven calm by the SIMD `hit` mask.
/// Returns `Ok(())` if the span `[prev..next_pos]` is guaranteed already normalized, or
/// `Err((span_start, composed))` where `composed = Some(cp)` means `[prev..next_pos]` normalizes
/// directly to the single code point `cp` without needing full decomposition/sorting.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
#[inline(always)]
pub(crate) fn verify_isolated<const COMPAT: bool>(
    bytes: &[u8],
    pos: usize,
    c: u32,
    id: u8,
) -> Result<(), (usize, Option<u32>)> {
    let (_, flags) = prop_meta(id);
    let check_mask = if COMPAT {
        3 | FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        3 | FLAG_DECOMP
    };
    let masked = flags & check_mask;
    if masked == 0 {
        if pos == 0 {
            return Ok(());
        }
        let prev = prev_char_boundary(bytes, pos);
        let (sc, _) = decode_utf8(bytes, prev);
        if (prop_id(sc) & 2) == 0 {
            return Ok(());
        }
        return Err((prev, None));
    }
    if masked == QC_MAYBE {
        if pos == 0 {
            return Ok(());
        }
        let prev = prev_char_boundary(bytes, pos);
        let (sc, _) = decode_utf8(bytes, prev);
        let sid = prop_id(sc);
        if (sid & 2) == 0 {
            if (sid & 1) == 0 {
                return Ok(());
            }
            return match compose_pair(sc, c) {
                None => Ok(()),
                Some(comp) => Err((prev, Some(comp))),
            };
        }
        return Err((prev, None));
    }
    Err((if pos > 0 { prev_char_boundary(bytes, pos) } else { 0 }, None))
}

/// Cold path for `is_nfc`/`is_nfkc`: returns `true` iff `&bytes[span_start..span_end]` is already normalized.
#[cold]
#[inline(never)]
pub(crate) fn span_is_nfc_exact<const COMPAT: bool>(bytes: &[u8], span_start: usize, span_end: usize) -> bool {
    let mut buf = SpanBuf::new();
    let out_len = normalize_span_into::<COMPAT>(bytes, span_start, span_end, &mut buf);
    let result = &buf.as_mut_slice()[..out_len];
    let orig = &bytes[span_start..span_end];
    let mut pos = 0usize;
    let mut enc = [0u8; 4];
    for &(cp, _) in result {
        // SAFETY: every `cp` is a valid Unicode scalar value.
        let ch = unsafe { char::from_u32_unchecked(cp) };
        let s = ch.encode_utf8(&mut enc).as_bytes();
        if pos + s.len() > orig.len() || &orig[pos..pos + s.len()] != s {
            return false;
        }
        pos += s.len();
    }
    pos == orig.len()
}

/// Returns `true` iff code point with `id` is NFD-calm (`ccc == 0 && !has_decomp`).
/// Every NFD-calm code point is a hard NFD boundary both before AND after itself.
#[inline(always)]
pub(crate) fn is_nfd_calm(id: u8) -> bool {
    if id <= 7 {
        return (id & 2) == 0;
    }
    let (ccc, flags) = prop_meta(id);
    ccc == 0 && (flags & FLAG_DECOMP) == 0
}

/// Returns `true` iff code point with `id` is NFKD-calm (`ccc == 0 && !has_decomp && !has_compat_decomp`).
#[inline(always)]
pub(crate) fn is_nfkd_calm(id: u8) -> bool {
    if id <= 7 {
        return id <= 1;
    }
    let (ccc, flags) = prop_meta(id);
    ccc == 0 && (flags & (FLAG_DECOMP | FLAG_COMPAT_DECOMP)) == 0
}

/// Zero-copy verifier for a non-NFD/NFKD-calm span starting at `pos` (`c` with `id`, ending at `next_pos`).
/// Unlike NFC/NFKC, NFD/NFKD never rewinds: everything before `pos` is calm.
/// Returns `(span_end, already_normalized)`.
#[inline(always)]
pub(crate) fn verify_nfd_span<const COMPAT: bool>(bytes: &[u8], id: u8, next_pos: usize) -> (usize, bool) {
    let decomp_mask = if COMPAT {
        FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        FLAG_DECOMP
    };
    let mut ok = true;
    let mut prev_ccc = 0u8;
    let mut cur_id = id;
    let mut cur_end = next_pos;

    loop {
        if ok {
            let (ccc, flags) = prop_meta(cur_id);
            if (flags & decomp_mask) != 0 || prev_ccc > ccc {
                ok = false;
            } else {
                prev_ccc = ccc;
            }
        }
        if cur_end >= bytes.len() {
            return (cur_end, ok);
        }
        let (nc, nend) = decode_utf8(bytes, cur_end);
        let nid = prop_id(nc);
        let calm = if COMPAT { is_nfkd_calm(nid) } else { is_nfd_calm(nid) };
        if calm || (COMPAT && is_compat_left_reset(nc, nid)) {
            return (cur_end, ok);
        }
        cur_id = nid;
        cur_end = nend;
    }
}
