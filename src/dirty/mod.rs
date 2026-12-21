//! Dirty-path infrastructure: UTF-8 decoding, `SpanBuf`/`DstBuf`, verifiers, normalizers, and exit retracts.

mod nfc;
mod nfd;
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
mod retract;
mod verify;

use alloc::string::String;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

/// Lazy output buffer shared by `Cow`-returning (`nfc`), appending (`nfc_into`), and scratch-reusing
/// (`nfc_or_borrow`) normalization paths:
/// - When `!active`, the input is still clean and `buf` (which may already hold warm scratch
///   capacity) has not been written to.
/// - On the first rewrite, [`Out::activate`] reserves once, copies the clean prefix, and sets
///   `active = true`, reusing any pre-existing capacity in `buf` with zero heap allocation.
pub(crate) struct Out {
    pub(crate) buf: String,
    pub(crate) active: bool,
}

impl Out {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        Self {
            buf: String::new(),
            active: false,
        }
    }

    #[inline(always)]
    pub(crate) fn from_scratch(mut buf: String) -> Self {
        buf.clear();
        Self { buf, active: false }
    }

    #[inline(always)]
    pub(crate) fn from_append(buf: String) -> Self {
        Self { buf, active: true }
    }

    #[inline(always)]
    pub(crate) fn activate(&mut self, prefix: &str, total_len: usize, written: &mut usize) -> &mut Vec<u8> {
        if !self.active {
            self.buf.reserve(total_len + 32);
            self.buf.push_str(prefix);
            *written = prefix.len();
            self.active = true;
        }
        // SAFETY: callers only append valid UTF-8 bytes to `buf`.
        unsafe { self.buf.as_mut_vec() }
    }

    #[inline(always)]
    pub(crate) fn as_mut_vec(&mut self) -> &mut Vec<u8> {
        debug_assert!(self.active);
        // SAFETY: callers only append valid UTF-8 bytes to `buf`.
        unsafe { self.buf.as_mut_vec() }
    }
}

pub(crate) use nfc::*;
pub(crate) use nfd::*;
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")
))]
pub(crate) use retract::*;
pub(crate) use verify::*;

use crate::tables::*;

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
    (prop_meta(id).1 & FLAG_COMPAT_DECOMP) != 0 && (compat_mph(c) & MPH_LEFT_RESET) != 0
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

    /// Cold overflow path for `push_mph_utf8` (`len_tag == 7`, sequences of 7..=33 UTF-8 bytes).
    #[cold]
    #[inline(never)]
    fn push_mph_overflow(&mut self, word: u64) {
        let slice = mph_overflow_slice(word);
        let n = slice.len();
        self.ensure(n + 16);
        // SAFETY: `self.ensure(n + 16)` reserves >= n + 16 bytes; `slice` is valid UTF-8.
        unsafe {
            core::ptr::copy_nonoverlapping(slice.as_ptr(), self.dst, n);
            self.dst = self.dst.add(n);
        }
    }

    /// Single-store 1..=6 B UTF-8 emission from a keyless MPH inline `u64` entry (`decomp_mph`/`compat_mph`).
    #[inline(always)]
    pub(crate) fn push_mph_utf8(&mut self, word: u64) {
        let len = ((word >> 48) & 7) as usize;
        if len < 7 {
            self.ensure(16);
            // SAFETY: `self.ensure(16)` reserves >= 16 bytes; only the low `len <= 6` bytes are
            // committed by advancing `self.dst` by `len`.
            unsafe {
                (self.dst as *mut u64).write_unaligned(word.to_le());
                self.dst = self.dst.add(len);
            }
        } else {
            self.push_mph_overflow(word);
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
