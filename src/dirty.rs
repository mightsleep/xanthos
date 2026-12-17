//! Zero-copy span verifiers, `SpanBuf`/`DstBuf`, out-of-line dirty-run normalizers, and Hangul exit retract.

use alloc::string::String;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
use crate::neon;
use crate::portable;
use crate::tables::*;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::{avx2, cpu, wide};

/// Decodes one valid UTF-8 code point starting at `bytes[i]`, returning `(cp, next_i)`.
#[inline(always)]
pub(crate) fn decode_utf8(bytes: &[u8], i: usize) -> (u32, usize) {
    // SAFETY: `bytes` is valid UTF-8 and `i < bytes.len()` is a UTF-8 char boundary.
    unsafe {
        let b0 = *bytes.get_unchecked(i);
        if b0 < 0x80 {
            (b0 as u32, i + 1)
        } else if b0 < 0xE0 {
            let b1 = *bytes.get_unchecked(i + 1);
            ((((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32), i + 2)
        } else if b0 < 0xF0 {
            let b1 = *bytes.get_unchecked(i + 1);
            let b2 = *bytes.get_unchecked(i + 2);
            (
                (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32),
                i + 3,
            )
        } else {
            let b1 = *bytes.get_unchecked(i + 1);
            let b2 = *bytes.get_unchecked(i + 2);
            let b3 = *bytes.get_unchecked(i + 3);
            (
                (((b0 & 0x07) as u32) << 18)
                    | (((b1 & 0x3F) as u32) << 12)
                    | (((b2 & 0x3F) as u32) << 6)
                    | ((b3 & 0x3F) as u32),
                i + 4,
            )
        }
    }
}

/// Returns the byte offset of the UTF-8 character immediately preceding `pos` (`pos > 0`).
#[inline(always)]
pub(crate) fn prev_char_boundary(bytes: &[u8], pos: usize) -> usize {
    let mut p = pos - 1;
    // SAFETY: `bytes` is valid UTF-8 and `pos > 0`, so a lead byte exists within 1..=4 bytes.
    unsafe {
        while (*bytes.get_unchecked(p) & 0xC0) == 0x80 {
            p -= 1;
        }
    }
    p
}

/// Returns `true` iff `c` (with `prop_id == id`) has a compatibility decomposition whose first
/// scalar value is a hard NFKC/NFKD left reset (`ccc(d_0) == 0 && NFC_QC(d_0) == Yes`).
#[inline(always)]
pub(crate) fn is_compat_left_reset(c: u32, id: u8) -> bool {
    (prop_meta(id).1 & FLAG_COMPAT_DECOMP) != 0
        && matches!(compat_table(c), Some((_, _, _, cf)) if (cf & COMPAT_LEFT_RESET) != 0)
}

/// Emits a pre-looked-up compatibility decomposition `(off, len, first)` directly into `dst`.
#[inline(always)]
pub(crate) fn push_compat_seq_dst(dst: &mut DstBuf<'_>, off: usize, len: usize, first: u32) {
    dst.push_utf8_cp(first);
    for k in 1..len {
        dst.push_utf8_cp(read_u32(OFF_COMPAT_POOL + (off + k) * 4));
    }
}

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

/// Stack-backed uninitialized buffer for normalizing spans without 512-byte stack zeroing.
pub(crate) struct SpanBuf {
    stack: [MaybeUninit<(u32, u8)>; 64],
    heap: Vec<(u32, u8)>,
    len: usize,
}

impl SpanBuf {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        Self {
            stack: [MaybeUninit::uninit(); 64],
            heap: Vec::new(),
            len: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
        if !self.heap.is_empty() {
            self.heap.clear();
        }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, item: (u32, u8)) {
        if self.heap.is_empty() {
            if self.len < 64 {
                self.stack[self.len].write(item);
                self.len += 1;
            } else {
                self.heap.reserve(128);
                // SAFETY: all 64 slots in `self.stack` were initialized before reaching `len == 64`.
                for slot in &self.stack {
                    self.heap.push(unsafe { slot.assume_init() });
                }
                self.heap.push(item);
                self.len += 1;
            }
        } else {
            self.heap.push(item);
            self.len += 1;
        }
    }

    #[inline(always)]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [(u32, u8)] {
        if self.heap.is_empty() {
            // SAFETY: `0..self.len` have all been initialized by `push`.
            unsafe { core::slice::from_raw_parts_mut(self.stack.as_mut_ptr() as *mut (u32, u8), self.len) }
        } else {
            &mut self.heap[..self.len]
        }
    }
}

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
    out: &mut Option<String>,
    written: &mut usize,
) -> bool {
    let bytes = text.as_bytes();
    let out_len = normalize_span_into::<COMPAT>(bytes, span_start, span_end, buf);
    let result = &buf.as_mut_slice()[..out_len];

    if out.is_none() {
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
        let mut s = String::with_capacity(text.len() + 16);
        s.push_str(&text[..span_start]);
        for &(cp, _) in result {
            // SAFETY: every `cp` is a valid Unicode scalar value.
            s.push(unsafe { char::from_u32_unchecked(cp) });
        }
        *out = Some(s);
        *written = span_end;
        true
    } else if let Some(s) = out.as_mut() {
        s.push_str(&text[*written..span_start]);
        for &(cp, _) in result {
            // SAFETY: every `cp` is a valid Unicode scalar value.
            s.push(unsafe { char::from_u32_unchecked(cp) });
        }
        *written = span_end;
        true
    } else {
        unreachable!()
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

/// Fast raw-pointer streaming output wrapper over `&mut Vec<u8>` for dirty-run normalizers:
/// eliminates per-character `Vec::extend_from_slice` length/capacity checks and automatically
/// restores `Vec::len` on `Drop`.
pub(crate) struct DstBuf<'a> {
    v: &'a mut Vec<u8>,
    base: *mut u8,
    pub(crate) dst: *mut u8,
    pub(crate) end: *mut u8,
}

impl<'a> DstBuf<'a> {
    #[inline(always)]
    pub(crate) fn new(v: &'a mut Vec<u8>) -> Self {
        let len = v.len();
        let cap = v.capacity();
        let base = v.as_mut_ptr();
        Self {
            v,
            base,
            dst: unsafe { base.add(len) },
            end: unsafe { base.add(cap) },
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn grow(&mut self, need: usize) {
        let cur_len = self.dst as usize - self.base as usize;
        // SAFETY: `cur_len <= self.v.capacity()` and all bytes in `0..cur_len` are initialized UTF-8.
        unsafe {
            self.v.set_len(cur_len);
        }
        self.v.reserve(need + 64);
        let cap = self.v.capacity();
        let base = self.v.as_mut_ptr();
        self.base = base;
        self.dst = unsafe { base.add(cur_len) };
        self.end = unsafe { base.add(cap) };
    }

    #[inline(always)]
    pub(crate) fn ensure(&mut self, need: usize) {
        if (self.end as usize - self.dst as usize) < need {
            self.grow(need);
        }
    }

    /// Copies `src[from..to]`; ranges of at most 16 B with 16 readable source bytes go through a
    /// single unaligned 16 B load/store into the reserved slack instead of a `memmove` call.
    #[inline(always)]
    pub(crate) fn push_range(&mut self, src: &[u8], from: usize, to: usize) {
        let n = to - from;
        self.ensure(n + 16);
        // SAFETY: `from <= to <= src.len()`; the 16 B fast path reads `src[from..from + 16]`, in
        // bounds by the check, and writes into `dst..dst + 16`, reserved by `ensure`.
        unsafe {
            if n <= 16 && from + 16 <= src.len() {
                (self.dst as *mut [u8; 16])
                    .write_unaligned((src.as_ptr().add(from) as *const [u8; 16]).read_unaligned());
            } else {
                core::ptr::copy_nonoverlapping(src.as_ptr().add(from), self.dst, n);
            }
            self.dst = self.dst.add(n);
        }
    }

    #[inline(always)]
    pub(crate) fn push_u8(&mut self, b: u8) {
        self.ensure(16);
        unsafe {
            *self.dst = b;
            self.dst = self.dst.add(1);
        }
    }

    #[inline(always)]
    pub(crate) fn push_2(&mut self, b0: u8, b1: u8) {
        self.ensure(16);
        unsafe {
            *self.dst = b0;
            *self.dst.add(1) = b1;
            self.dst = self.dst.add(2);
        }
    }

    #[inline(always)]
    pub(crate) fn push_3(&mut self, b0: u8, b1: u8, b2: u8) {
        self.ensure(16);
        unsafe {
            let word = (b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16);
            (self.dst as *mut u32).write_unaligned(word.to_le());
            self.dst = self.dst.add(3);
        }
    }

    #[inline(always)]
    pub(crate) fn push_4(&mut self, b0: u8, b1: u8, b2: u8, b3: u8) {
        self.ensure(16);
        unsafe {
            let word = (b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16) | ((b3 as u32) << 24);
            (self.dst as *mut u32).write_unaligned(word.to_le());
            self.dst = self.dst.add(4);
        }
    }

    #[inline(always)]
    pub(crate) fn push_utf8_3(&mut self, cp: u32) {
        self.push_3(
            (0xE0 | (cp >> 12)) as u8,
            (0x80 | ((cp >> 6) & 63)) as u8,
            (0x80 | (cp & 63)) as u8,
        );
    }

    #[inline(always)]
    pub(crate) fn push_utf8_cp(&mut self, cp: u32) {
        if cp < 0x80 {
            self.push_u8(cp as u8);
        } else if cp < 0x800 {
            self.push_2((0xC0 | (cp >> 6)) as u8, (0x80 | (cp & 63)) as u8);
        } else if cp < 0x10000 {
            self.push_utf8_3(cp);
        } else {
            self.push_4(
                (0xF0 | (cp >> 18)) as u8,
                (0x80 | ((cp >> 12) & 63)) as u8,
                (0x80 | ((cp >> 6) & 63)) as u8,
                (0x80 | (cp & 63)) as u8,
            );
        }
    }

    /// Branchless Hangul `NFC -> NFD` syllable emission via parallel `u64` fixed-point extraction + single `u64` store.
    #[inline(always)]
    pub(crate) fn push_hangul_nfd(&mut self, s_idx: u32) {
        self.ensure(16);
        let f = (s_idx as u64) * 7_304_367;
        let p = (s_idx as u64) * 153_391_690;
        let l = (f >> 32) as u32;
        let vw = (((f as u32 as u64) * 21) >> 32) as u32;
        let t = (((p as u32 as u64) * 7) >> 30) as u32;
        let u = t + 0x27;
        let t1 = 0x86 + (u >> 6);
        let t2 = 0x80 | (u & 0x3F);
        let word: u64 =
            0x00E1_0085_E100_84E1u64 | (((0x80 + l) as u64) << 16) | (((0xA1 + vw) as u64) << 40) | ((t1 as u64) << 56);
        unsafe {
            (self.dst as *mut u64).write_unaligned(word.to_le());
            *self.dst.add(8) = t2 as u8;
            self.dst = self.dst.add(6 + if t != 0 { 3 } else { 0 });
        }
    }

    /// Single-store 6-byte algebraic Kana `NFC -> NFD` emission (`[E3, o1, o2, E3, 82, 99/9A]`).
    #[inline(always)]
    pub(crate) fn push_kana_nfd(&mut self, b1: u8, b2: u8, delta: u8) {
        self.ensure(16);
        let (o1, o2) = if b1 == 0x83 && b2 == 0x80 {
            (0x82u8, 0xBFu8)
        } else {
            (b1, b2 - delta)
        };
        let mark = 0x98u8 + delta;
        let word = 0x0000_0082_E300_00E3u64 | ((o1 as u64) << 8) | ((o2 as u64) << 16) | ((mark as u64) << 40);
        unsafe {
            (self.dst as *mut u64).write_unaligned(word.to_le());
            self.dst = self.dst.add(6);
        }
    }

    /// Single-store 3-byte Latin `NFC -> NFD` emission from packed LE `LATIN_NFD_UTF8` entry.
    #[inline(always)]
    pub(crate) fn push_latin_nfd(&mut self, word: u32) {
        self.ensure(16);
        unsafe {
            (self.dst as *mut u32).write_unaligned(word.to_le());
            self.dst = self.dst.add(3);
        }
    }
}

impl Drop for DstBuf<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        let cur_len = self.dst as usize - self.base as usize;
        unsafe {
            self.v.set_len(cur_len);
        }
    }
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
    out: &mut Option<String>,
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
        if out.is_none() {
            let mut s = String::with_capacity(bytes.len() + 32);
            s.push_str(&text[..span_start]);
            *out = Some(s);
            *written = span_start;
        }
        let v: &mut Vec<u8> = unsafe { out.as_mut().unwrap().as_mut_vec() };
        let mut dst = DstBuf::new(v);
        if *written < span_start {
            dst.push_range(bytes, *written, span_start);
        }
        dst.push_utf8_cp(comp);
        *written = span_end;
    } else if COMPAT && {
        let (c0, next0) = decode_utf8(bytes, span_start);
        next0 == span_end
            && (prop_meta(prop_id(c0)).1 & FLAG_COMPAT_DECOMP) != 0
            && if let Some((off, dlen, first, cf)) = compat_table(c0) {
                if (cf & (COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC)) == (COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC) {
                    if out.is_none() {
                        let mut s = String::with_capacity(bytes.len() + 32);
                        s.push_str(&text[..span_start]);
                        *out = Some(s);
                        *written = span_start;
                    }
                    let v: &mut Vec<u8> = unsafe { out.as_mut().unwrap().as_mut_vec() };
                    let mut dst = DstBuf::new(v);
                    if *written < span_start {
                        dst.push_range(bytes, *written, span_start);
                    }
                    push_compat_seq_dst(&mut dst, off, dlen, first);
                    *written = span_end;
                    true
                } else {
                    false
                }
            } else {
                false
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
    // SAFETY: we only append valid UTF-8 slices from `bytes` and valid UTF-8 encodings of Unicode
    // scalar values, preserving `String`'s UTF-8 invariant on every path.
    let v: &mut Vec<u8> = unsafe { out.as_mut().unwrap().as_mut_vec() };
    let mut dst = DstBuf::new(v);
    let mut i = span_end;
    let mut calm_since = i;

    // If we just composed a Japanese Kana (`E3`) or Latin (`ASCII + CC`), stream the rest of the
    // run in SIMD immediately so `no_mark_ahead` / scalar loop never stalls on dense diacritics.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        let lead = unsafe { *bytes.get_unchecked(span_start) };
        if (lead == 0xE3 || (COMPAT && lead == 0xEF)) && i >= 3 {
            let before = i;
            if TIER == TIER_WIDE && cpu::level() >= cpu::AVX512_VBMI2 && i + 66 <= len {
                unsafe { wide::stream_kana_nfc_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
            } else if TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2 && i + 34 <= len {
                unsafe { avx2::stream_kana_nfc_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
            }
            if i > before {
                *written = i;
                calm_since = i;
            }
        } else if lead < 0x80 && i >= 3 {
            let before = i;
            if TIER == TIER_WIDE && cpu::level() >= cpu::AVX512_VBMI2 && i + 64 <= len {
                unsafe { wide::stream_latin_nfc_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
            } else if TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2 && i + 44 <= len {
                unsafe { avx2::stream_latin_nfc_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
            }
            if i > before {
                *written = i;
                calm_since = i;
            }
        }
    }

    while i < len {
        if i - calm_since >= 16 {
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
            if i + 2 < len
                && unsafe { *bytes.get_unchecked(i + 1) } == 0xCC
                && (i + 3 >= len || unsafe { *bytes.get_unchecked(i + 3) } < 0x80)
            {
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
        // Zero-rewind homomorphic compat streaming: emit `COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC`
        // chars directly into `dst` with 1-char lookahead, bypassing `SpanBuf` and `compose_pair`.
        if COMPAT
            && (flags & FLAG_COMPAT_DECOMP) != 0
            && let Some((mut off, mut dlen, mut first, cf)) = compat_table(c)
            && (cf & (COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC)) == (COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC)
        {
            let mut emitted_current = false;
            loop {
                if next_i >= len || unsafe { *bytes.get_unchecked(next_i) } < 0x80 {
                    if *written < i {
                        dst.push_range(bytes, *written, i);
                    }
                    push_compat_seq_dst(&mut dst, off, dlen, first);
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
                    push_compat_seq_dst(&mut dst, off, dlen, first);
                    *written = next_i;
                    calm_since = next_i;
                    i = next_i;
                    emitted_current = true;
                    break;
                }
                if (prop_meta(nid).1 & FLAG_COMPAT_DECOMP) != 0
                    && let Some((noff, ndlen, nfirst, ncf)) = compat_table(nc)
                    && (ncf & COMPAT_LEFT_RESET) != 0
                {
                    if *written < i {
                        dst.push_range(bytes, *written, i);
                    }
                    push_compat_seq_dst(&mut dst, off, dlen, first);
                    *written = next_i;
                    calm_since = next_i;
                    i = next_i;
                    c = nc;
                    id = nid;
                    next_i = nend;
                    if (ncf & COMPAT_ALREADY_NFC) != 0 {
                        off = noff;
                        dlen = ndlen;
                        first = nfirst;
                        continue;
                    }
                    break;
                }
                break;
            }
            if emitted_current {
                continue;
            }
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
        if COMPAT
            && (flags & FLAG_COMPAT_DECOMP) != 0
            && let Some((off, len, first, _)) = compat_table(c)
        {
            push(first, prop_meta(prop_id(first)).0);
            for k in 1..len {
                let dc = read_u32(OFF_COMPAT_POOL + (off + k) * 4);
                push(dc, prop_meta(prop_id(dc)).0);
            }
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
            } else if let Some((off, len)) = decomp_table(c) {
                for k in 0..len {
                    let dc = read_u32(OFF_DECOMP_POOL + (off + k) * 4);
                    push(dc, prop_meta(prop_id(dc)).0);
                }
            } else {
                push(c, ccc);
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
pub(crate) fn push_decomp_cp_dst<const COMPAT: bool>(dst: &mut DstBuf<'_>, c: u32) {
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
    if COMPAT && let Some((off, len, first, _)) = compat_table(c) {
        dst.push_utf8_cp(first);
        for k in 1..len {
            dst.push_utf8_cp(read_u32(OFF_COMPAT_POOL + (off + k) * 4));
        }
        return;
    }
    if let Some((off, len)) = decomp_table(c) {
        for k in 0..len {
            dst.push_utf8_cp(read_u32(OFF_DECOMP_POOL + (off + k) * 4));
        }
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
    if nb < 0x80 {
        return true;
    }
    if nb.wrapping_sub(0xC3) <= 2 || (nb & 0xFE) == 0xD0 || nb.wrapping_sub(0xE4) <= 5 || nb == 0xEB || nb == 0xEC {
        return true;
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
        push_decomp_cp_dst::<COMPAT>(&mut dst, c0);
    } else {
        let out_len = normalize_nfd_span_into::<COMPAT>(bytes, span_start, span_end, &mut buf);
        for &(cp, _) in &buf.as_mut_slice()[..out_len] {
            dst.push_utf8_cp(cp);
        }
    }
    *written = span_end;

    let mut i = span_end;
    let mut calm_since = i;

    // If we just decomposed a Japanese Kana (`E3`) or Latin (`C3..C5`), stream the rest in SIMD.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        let lead = unsafe { *bytes.get_unchecked(span_start) };
        if lead == 0xE3 || (COMPAT && lead == 0xEF) {
            let before = i;
            if TIER == TIER_WIDE && cpu::level() >= cpu::AVX512 && i + 76 <= len {
                unsafe { wide::stream_kana_nfd_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
            } else if TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2 && i + 46 <= len {
                unsafe { avx2::stream_kana_nfd_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
            }
            if i > before {
                *written = i;
                calm_since = i;
            }
        } else if lead.wrapping_sub(0xC3) <= 2 && i >= 1 {
            let before = i;
            if TIER == TIER_WIDE && cpu::level() >= cpu::AVX512_VBMI2 && cpu::has_gfni_bmi2() && i + 64 <= len {
                unsafe { wide::stream_latin_nfd_avx512::<COMPAT>(bytes, &mut i, &mut dst) };
            } else if TIER == TIER_AVX2 && cpu::level() >= cpu::AVX2 && i + 46 <= len {
                unsafe { avx2::stream_latin_nfd_avx2::<COMPAT>(bytes, &mut i, &mut dst) };
            }
            if i > before {
                *written = i;
                calm_since = i;
            }
        }
    }

    while i < len {
        if i - calm_since >= 16 {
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
                push_decomp_cp_dst::<COMPAT>(&mut dst, c);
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

/// Exit retract of the fixed-stride Hangul `NFD -> NFC/NFKC` kernels, once per Hangul run:
/// 1. Back up to the start of a character cut by `i`, dropping the output of its owned bytes
///    (1 B each for a copied character or an `L`, none for a dropped `V`/`T`). A cut `V`/`T`
///    leaves `i` on a jamo that is not `L`, so step 2 retracts its whole syllable.
/// 2. If `bytes[i]` is neither ASCII nor `L`, retract one complete character/syllable so no
///    combining mark or trailing jamo at `i` can interact with or rewind past `*written`.
///
/// # Safety
/// `bytes[start_i..i]` was streamed into the output ending at `d` (copied and `L` bytes 1:1, `V`/`T`
/// dropped), `start_i` is a character boundary at an `L` jamo and `i <= bytes.len()`.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
#[inline(always)]
pub(crate) unsafe fn hangul_nfc_exit_retract(
    bytes: &[u8],
    start_i: usize,
    mut i: usize,
    mut d: *mut u8,
) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    if i > start_i && i < len {
        let is_l_at = |p: usize| -> bool {
            p + 3 <= len && unsafe { *ptr.add(p) == 0xE1 && *ptr.add(p + 1) == 0x84 && *ptr.add(p + 2) <= 0x92 }
        };
        let is_v_at = |p: usize| -> bool {
            p + 3 <= len
                && unsafe {
                    *ptr.add(p) == 0xE1 && *ptr.add(p + 1) == 0x85 && (*ptr.add(p + 2)).wrapping_sub(0xA1) <= 20
                }
        };
        let is_t_at = |p: usize| -> bool {
            p + 3 <= len
                && unsafe {
                    *ptr.add(p) == 0xE1
                        && ((*ptr.add(p + 1) == 0x86 && *ptr.add(p + 2) >= 0xA8)
                            || (*ptr.add(p + 1) == 0x87 && *ptr.add(p + 2) <= 0x82))
                }
        };

        let mut j = i;
        while (unsafe { *ptr.add(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            if !(is_v_at(j) || is_t_at(j)) {
                d = unsafe { d.sub(i - j) };
            }
            i = j;
        }

        if i > start_i && i < len && unsafe { *ptr.add(i) } >= 0x80 && !is_l_at(i) {
            let mut p = i - 1;
            while (unsafe { *ptr.add(p) } & 0xC0) == 0x80 {
                p -= 1;
            }
            if p >= start_i + 6 && is_t_at(p) && is_v_at(p - 3) && is_l_at(p - 6) {
                d = unsafe { d.sub(3) };
                i = p - 6;
            } else if p >= start_i + 3 && is_v_at(p) && is_l_at(p - 3) {
                d = unsafe { d.sub(3) };
                i = p - 3;
            } else {
                d = unsafe { d.sub(i - p) };
                i = p;
            }
        }
    }
    (i, d)
}

/// Returns `true` iff `ptr[p..p+clen]` is Fullwidth ASCII (`U+FF01..=U+FF5E`) or Ideographic Space
/// (`U+3000`), which the `COMPAT` Kana/CJK streaming kernels contract `3 B -> 1 B` ASCII.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
unsafe fn is_fullwidth_or_3000_bytes(ptr: *const u8, p: usize, clen: usize) -> bool {
    if clen != 3 {
        return false;
    }
    let b0 = unsafe { *ptr.add(p) };
    let b1 = unsafe { *ptr.add(p + 1) };
    let b2 = unsafe { *ptr.add(p + 2) };
    (b0 == 0xEF && ((b1 == 0xBC && b2 >= 0x81) || (b1 == 0xBD && b2 <= 0x9E)))
        || (b0 == 0xE3 && b1 == 0x80 && b2 == 0x80)
}

/// Exit retract for the fixed-stride Kana/CJK `NFD -> NFC/NFKC` streaming kernels:
/// 1. Backs up over any UTF-8 character cut at `i` (always a copied calm char, never a contracted char).
/// 2. If `bytes[i] >= 0x80`, retracts one preceding character, composed Kana (`6 B -> 3 B`), or
///    `COMPAT` Fullwidth ASCII / `U+3000` (`3 B -> 1 B`) so a following combining mark at `i` can
///    never interact with or rewind past `*written`.
///
/// # Safety
/// `bytes[start_i..i]` was streamed into the output ending at `d` (calm chars copied 1:1, algebraic
/// `3B Kana + E3 82 99/9A` written as 3 B, and if `FW_CONTRACT`, Fullwidth ASCII / `U+3000` written
/// as 1 B, never cutting inside a contracted char), `start_i` is a character boundary, and `i <= bytes.len()`.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn kana_nfc_exit_retract<const FW_CONTRACT: bool>(
    bytes: &[u8],
    start_i: usize,
    mut i: usize,
    mut d: *mut u8,
) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    if i > start_i && i < len {
        let mut j = i;
        while (unsafe { *ptr.add(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            d = unsafe { d.sub(i - j) };
            i = j;
        }
        if i > start_i && unsafe { *ptr.add(i) } >= 0x80 {
            if i >= start_i + 6
                && unsafe {
                    *ptr.add(i - 3) == 0xE3
                        && *ptr.add(i - 2) == 0x82
                        && (*ptr.add(i - 1) == 0x99 || *ptr.add(i - 1) == 0x9A)
                }
            {
                d = unsafe { d.sub(3) };
                i -= 6;
            } else {
                let mut p = i - 1;
                while (unsafe { *ptr.add(p) } & 0xC0) == 0x80 {
                    p -= 1;
                }
                if FW_CONTRACT && unsafe { is_fullwidth_or_3000_bytes(ptr, p, i - p) } {
                    d = unsafe { d.sub(1) };
                } else {
                    d = unsafe { d.sub(i - p) };
                }
                i = p;
            }
        }
    }
    (i, d)
}

/// Exit retract for the fixed-stride Kana/CJK `NFC -> NFD/NFKD` streaming kernels:
/// 1. Backs up over any calm UTF-8 character cut at `i`.
/// 2. If `bytes[i]` is not a hard NFD boundary, retracts one preceding character (6 B if it was an
///    algebraic voiced Kana, 1 B if `FW_CONTRACT` and Fullwidth ASCII / `U+3000`, else its UTF-8
///    byte length) so a following mark reorders cleanly.
///
/// # Safety
/// `bytes[start_i..i]` was streamed into the output ending at `d` (calm chars copied 1:1, algebraic
/// voiced Kana expanded 3 B -> 6 B, and if `FW_CONTRACT`, Fullwidth ASCII / `U+3000` contracted
/// 3 B -> 1 B, never cutting inside a transformed char), `start_i` is a character boundary, and
/// `i <= bytes.len()`.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn kana_nfd_exit_retract<const FW_CONTRACT: bool>(
    bytes: &[u8],
    start_i: usize,
    mut i: usize,
    mut d: *mut u8,
) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    if i > start_i && i < len {
        let mut j = i;
        while (unsafe { *ptr.add(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            d = unsafe { d.sub(i - j) };
            i = j;
        }
        if i > start_i && !is_hard_nfd_boundary(bytes, i) {
            let mut p = i - 1;
            while (unsafe { *ptr.add(p) } & 0xC0) == 0x80 {
                p -= 1;
            }
            if i - p == 3 && unsafe { *ptr.add(p) } == 0xE3 {
                let cp = 0x3000u32
                    | (((unsafe { *ptr.add(p + 1) } & 0x3F) as u32) << 6)
                    | (unsafe { *ptr.add(p + 2) } & 0x3F) as u32;
                let h = kana_idx(cp);
                if h < 64 && ((KANA_VOICED_64 >> h) & 1) != 0 {
                    d = unsafe { d.sub(6) };
                    i = p;
                    return (i, d);
                }
            }
            if FW_CONTRACT && unsafe { is_fullwidth_or_3000_bytes(ptr, p, i - p) } {
                d = unsafe { d.sub(1) };
            } else {
                d = unsafe { d.sub(i - p) };
            }
            i = p;
        }
    }
    (i, d)
}

/// Exit retract for the fixed-stride Latin `NFD -> NFC/NFKC` streaming kernels:
/// 1. Backs up over any char or composed `ASCII + CC + b2` pair cut at `i`.
/// 2. If `bytes[i] >= 0x80`, retracts one preceding char or composed `ASCII + CC + b2` (`3 B -> 2 B`)
///    so a following combining mark at `i` can never interact with or rewind past `*written`.
///
/// # Safety
/// `bytes[start_i..i]` was streamed into the output ending at `d` (calm chars copied 1:1, every
/// `ASCII 40..7F + CC b2` with a 2-byte `ASCII_MARK_UTF8` entry written as `[o0, o1]`), `start_i`
/// is a character boundary with `bytes[start_i] != 0xCC`, and `i <= bytes.len()`.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn latin_nfc_exit_retract(
    bytes: &[u8],
    start_i: usize,
    mut i: usize,
    mut d: *mut u8,
) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    if i > start_i && i < len {
        let mut j = i;
        while (unsafe { *ptr.add(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            if j == i - 1 && unsafe { *ptr.add(j) } == 0xCC && j > start_i {
                let a = unsafe { *ptr.add(j - 1) };
                if (a & 0xC0) == 0x40 {
                    let b2 = unsafe { *ptr.add(i) };
                    let u = ASCII_MARK_UTF8[(((b2 & 63) as usize) << 6) | (a & 63) as usize];
                    if u != 0 && u != 0xFFFF {
                        d = unsafe { d.sub(2) };
                        i = j - 1;
                        return (i, d);
                    }
                }
            }
            d = unsafe { d.sub(i - j) };
            i = j;
        }
        if i > start_i && unsafe { *ptr.add(i) } >= 0x80 {
            if i >= start_i + 3 && unsafe { *ptr.add(i - 2) } == 0xCC {
                let a = unsafe { *ptr.add(i - 3) };
                if (a & 0xC0) == 0x40 {
                    let b2 = unsafe { *ptr.add(i - 1) };
                    let u = ASCII_MARK_UTF8[(((b2 & 63) as usize) << 6) | (a & 63) as usize];
                    if u != 0 && u != 0xFFFF {
                        d = unsafe { d.sub(2) };
                        i -= 3;
                        return (i, d);
                    }
                }
            }
            let mut p = i - 1;
            while (unsafe { *ptr.add(p) } & 0xC0) == 0x80 {
                p -= 1;
            }
            d = unsafe { d.sub(i - p) };
            i = p;
        }
    }
    (i, d)
}

/// Exit retract for the fixed-stride Latin `NFC -> NFD/NFKD` streaming kernels:
/// 1. Backs up over any calm UTF-8 char or cut decomposable `C3..C5` (`2 B` emitted for its lead).
/// 2. If `bytes[i]` is not a hard NFD boundary, retracts one preceding char (`3 B` if it was a
///    decomposable `C3..C5`, else its UTF-8 byte length) so a following mark reorders cleanly.
///
/// # Safety
/// `bytes[start_i..i]` was streamed into the output ending at `d` (calm chars copied 1:1,
/// decomposable `C3..C5` expanded 2 B -> 3 B with lead emitting 2 B and tail 1 B), `start_i` is
/// a character boundary, and `i <= bytes.len()`.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
pub(crate) unsafe fn latin_nfd_exit_retract(
    bytes: &[u8],
    start_i: usize,
    mut i: usize,
    mut d: *mut u8,
) -> (usize, *mut u8) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let is_dec_lat = |p: usize| -> bool {
        let b0 = unsafe { *ptr.add(p) };
        let row = b0.wrapping_sub(0xC3);
        row <= 2 && LATIN_NFD_UTF8[((row as usize) << 6) | (unsafe { *ptr.add(p + 1) } & 63) as usize] > 1
    };
    if i > start_i && i < len {
        let mut j = i;
        while (unsafe { *ptr.add(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        if j < i {
            let emitted = if is_dec_lat(j) { 2 } else { i - j };
            d = unsafe { d.sub(emitted) };
            i = j;
        }
        if i > start_i && !is_hard_nfd_boundary(bytes, i) {
            let mut p = i - 1;
            while (unsafe { *ptr.add(p) } & 0xC0) == 0x80 {
                p -= 1;
            }
            let emitted = if i - p == 2 && is_dec_lat(p) { 3 } else { i - p };
            d = unsafe { d.sub(emitted) };
            i = p;
        }
    }
    (i, d)
}
