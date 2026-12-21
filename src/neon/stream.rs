//! Shared AArch64 NEON streaming primitives (`movemask_16x2`/`x4`, 2-nibble `vqtbl1q_u8`
//! hot-lead classification, `vextq_u8` byte shifts, `PACK8` contraction, and `EXP2_PACK`
//! 1-or-2-byte expansion) and NEON Kana/Latin streaming kernels.
//!
//! Designed around ARM Neoverse N1/N2/V2 microarchitecture guidelines:
//! - Pack 2 or 4 16-lane masks into a single `vpaddq_u8` tree + single `fmov` (1 V→GPR transfer
//!   instead of 4 `umov`s; ~2.5× higher reciprocal throughput on Neoverse N1/N2).
//! - Use 2× 1-register `vqtbl1q_u8` + `vtstq_u8` (`cmtst`) instead of 4-register `vqtbl4q_u8`
//!   inside streaming loops (50% higher RThroughput on Neoverse N2/V2 and 2 fewer live registers).
//! - Always advance output pointers via 256-byte L1 length LUTs (`PACK8_LEN` / `EXP2_PACK_LEN`)
//!   rather than scalar `count_ones()`, avoiding GPR→Vec→GPR round-trips (`fmov` + `cnt` + `addv`).

use core::arch::aarch64::*;

use super::scan::calm_e3_nfc;
use super::{BIT_WEIGHTS, b, in_range_u8, is_ascii, is_zero, vld};
use crate::dirty::*;
use crate::tables::*;

#[repr(align(16))]
pub(super) struct Align16(pub(super) [u8; 16]);

/// 8-byte contraction shuffle table: `PACK8[half][mask]` packs the lanes of `half` (`0` = lanes
/// `0..8`, `1` = lanes `8..16`) whose bits are set in `mask`, padding trailing lanes with `0x80`.
#[repr(align(16))]
pub(super) struct Pack8(pub(super) [[[u8; 8]; 256]; 2]);

pub(super) static PACK8: Pack8 = {
    let mut t = [[[0x80u8; 8]; 256]; 2];
    let mut m = 0usize;
    while m < 256 {
        let mut o = 0usize;
        let mut j = 0usize;
        while j < 8 {
            if (m >> j) & 1 != 0 {
                t[0][m][o] = j as u8;
                t[1][m][o] = 8 + j as u8;
                o += 1;
            }
            j += 1;
        }
        m += 1;
    }
    Pack8(t)
};

pub(super) static PACK8_LEN: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut m = 0usize;
    while m < 256 {
        t[m] = (m as u8).count_ones() as u8;
        m += 1;
    }
    t
};

/// 4 KiB 1-or-2-byte expansion shuffle table: row `m` packs 8 interleaved `(lo_k, hi_k)` pairs in
/// a 16-byte register (from `vzip1q_u8`/`vzip2q_u8`), keeping `lo_k` unconditionally and `hi_k`
/// iff bit `k` of `m` is set, padding trailing lanes with `0x80`. Length is `EXP2_PACK_LEN[m]`.
#[repr(align(16))]
pub(super) struct Exp2Pack(pub(super) [[u8; 16]; 256]);

pub(super) static EXP2_PACK: Exp2Pack = {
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

pub(super) static EXP2_PACK_LEN: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut m = 0usize;
    while m < 256 {
        t[m] = 8 + (m as u8).count_ones() as u8;
        m += 1;
    }
    t
};

/// Two 16-byte nibble tables (`[col, row]`) for a 64-bit `HOT_BITS_*` bitmap:
/// byte `x` is a hot UTF-8 lead iff `(col[x & 15] & row[x >> 4]) != 0` (single `vtstq_u8`!).
const fn hot_nibbles(hot: u64) -> [[u8; 16]; 2] {
    let mut col = [0u8; 16];
    let mut row = [0u8; 16];
    let mut r = 0usize;
    while r < 4 {
        row[12 + r] = 1 << r;
        let mut c = 0usize;
        while c < 16 {
            if (hot >> (16 * r + c)) & 1 != 0 {
                col[c] |= 1 << r;
            }
            c += 1;
        }
        r += 1;
    }
    [col, row]
}

#[repr(align(16))]
pub(super) struct HotNib([[u8; 16]; 2]);

pub(super) static NFC_HOT_NIB: [HotNib; 2] = [HotNib(hot_nibbles(HOT_BITS_NFC)), HotNib(hot_nibbles(HOT_BITS_NFKC))];

pub(super) static NFD_HOT_NIB: [HotNib; 2] = [HotNib(hot_nibbles(HOT_BITS_NFD)), HotNib(hot_nibbles(HOT_BITS_NFKD))];

// Compile-time proof that `hot_nibbles` matches `HOT_BITS_*` for every byte in `0..256` across all 4 forms.
const _: () = {
    let forms = [
        (HOT_BITS_NFC, &NFC_HOT_NIB[0].0),
        (HOT_BITS_NFKC, &NFC_HOT_NIB[1].0),
        (HOT_BITS_NFD, &NFD_HOT_NIB[0].0),
        (HOT_BITS_NFKD, &NFD_HOT_NIB[1].0),
    ];
    let mut f = 0usize;
    while f < 4 {
        let (hot, [col, row]) = forms[f];
        let mut x = 0usize;
        while x < 256 {
            let got = (col[x & 15] & row[x >> 4]) != 0;
            let exp = x >= 0xC0 && ((hot >> (x - 0xC0)) & 1) != 0;
            assert!(got == exp);
            x += 1;
        }
        f += 1;
    }
};

/// Loads `(col, row)` 1-register nibble LUTs for `HOT_BITS_{NFC,NFKC}` (`NFD = false`) or
/// `HOT_BITS_{NFD,NFKD}` (`NFD = true`).
#[inline(always)]
pub(super) fn load_hot_nib<const NFD: bool, const COMPAT: bool>() -> (uint8x16_t, uint8x16_t) {
    let pair = if NFD {
        &NFD_HOT_NIB[COMPAT as usize].0
    } else {
        &NFC_HOT_NIB[COMPAT as usize].0
    };
    unsafe { (vld1q_u8(pair[0].as_ptr()), vld1q_u8(pair[1].as_ptr())) }
}

/// Loads `BIT_WEIGHTS` into a register once before a hot loop for `movemask_16x2_w`/`x4_w`.
#[inline(always)]
pub(super) fn load_bit_weights() -> uint8x16_t {
    unsafe { vld1q_u8(BIT_WEIGHTS.as_ptr()) }
}

/// Returns `0xFF` in lanes where `v` is a hot UTF-8 lead byte, `0x00` elsewhere.
/// Uses 2× 1-register `vqtbl1q_u8` + `vtstq_u8` (`cmtst`): faster RThroughput than `vqtbl4q_u8`
/// on Neoverse N1/N2/V2 and keeps 2 fewer table registers live.
#[inline(always)]
pub(super) fn hot_nibble_16(v: uint8x16_t, col: uint8x16_t, row: uint8x16_t, c0f: uint8x16_t) -> uint8x16_t {
    unsafe {
        let cv = vqtbl1q_u8(col, vandq_u8(v, c0f));
        let rv = vqtbl1q_u8(row, vshrq_n_u8::<4>(v));
        vtstq_u8(cv, rv)
    }
}

/// Packs two `0xFF`/`0x00` byte mask vectors `(lo, hi)` into one `u32` (bits `0..16` = `lo`,
/// bits `16..32` = `hi`) using 3× `addp` and a single `fmov w, s`.
#[inline(always)]
pub(super) fn movemask_16x2_w(lo: uint8x16_t, hi: uint8x16_t, w: uint8x16_t) -> u32 {
    unsafe {
        let a = vandq_u8(lo, w);
        let b = vandq_u8(hi, w);
        let p1 = vpaddq_u8(a, b);
        let p2 = vpaddq_u8(p1, p1);
        let p3 = vpaddq_u8(p2, p2);
        vgetq_lane_u32(vreinterpretq_u32_u8(p3), 0)
    }
}

/// Packs four `0xFF`/`0x00` byte mask vectors `(a, b, c, d)` into one `u64`:
/// bits `0..16` = `a`, `16..32` = `b`, `32..48` = `c`, `48..64` = `d`,
/// using 4× `addp` and a single `fmov x, d` (1 V→GPR transfer for 64 lanes!).
#[inline(always)]
pub(super) fn movemask_16x4_w(a: uint8x16_t, b_vec: uint8x16_t, c: uint8x16_t, d: uint8x16_t, w: uint8x16_t) -> u64 {
    unsafe {
        let ma = vandq_u8(a, w);
        let mb = vandq_u8(b_vec, w);
        let mc = vandq_u8(c, w);
        let md = vandq_u8(d, w);
        let p0 = vpaddq_u8(ma, mb);
        let p1 = vpaddq_u8(mc, md);
        let p2 = vpaddq_u8(p0, p1);
        let p3 = vpaddq_u8(p2, p2);
        vgetq_lane_u64(vreinterpretq_u64_u8(p3), 0)
    }
}

/// Shifts a 32-byte pair `(lo, hi)` up by 1 lane, pulling `prev[15]` into `lo[0]` (2× `ext`).
#[inline(always)]
pub(super) fn shift_up1_32(lo: uint8x16_t, hi: uint8x16_t, prev: uint8x16_t) -> (uint8x16_t, uint8x16_t) {
    unsafe { (vextq_u8::<15>(prev, lo), vextq_u8::<15>(lo, hi)) }
}

/// Shifts a 32-byte pair `(lo, hi)` up by 2 lanes, pulling `prev[14..16]` into `lo[0..2]` (2× `ext`).
#[inline(always)]
pub(super) fn shift_up2_32(lo: uint8x16_t, hi: uint8x16_t, prev: uint8x16_t) -> (uint8x16_t, uint8x16_t) {
    unsafe { (vextq_u8::<14>(prev, lo), vextq_u8::<14>(lo, hi)) }
}

/// Emits every lane `k in 0..32` of `(lo, hi)` whose bit `k` in `keep` is set, via 4× 1-reg
/// `vqtbl1_u8` (`PACK8`) + `PACK8_LEN` table advance.
///
/// # Safety
/// Caller must guarantee at least 40 writable bytes at `d`.
#[inline(always)]
pub(super) unsafe fn emit_keep_32(lo: uint8x16_t, hi: uint8x16_t, keep: u32, mut d: *mut u8) -> *mut u8 {
    let mut emit8 = |x: uint8x16_t, half: usize, m: u32| {
        let row = (m & 0xFF) as usize;
        unsafe {
            let sh = vld1_u8(PACK8.0[half][row].as_ptr());
            vst1_u8(d, vqtbl1_u8(x, sh));
            d = d.add(*PACK8_LEN.get_unchecked(row) as usize);
        }
    };
    emit8(lo, 0, keep);
    emit8(lo, 1, keep >> 8);
    emit8(hi, 0, keep >> 16);
    emit8(hi, 1, keep >> 24);
    d
}

/// Emits owned lanes `4..28` of `(lo, hi)` (where `keep` has bits only in `4..28`): shifts down
/// 4 bytes via 2× `vextq_u8::<4>` so only **3** 8-byte `PACK8` groups run instead of 4.
///
/// # Safety
/// Caller must guarantee at least 32 writable bytes at `d` and `(keep & !0x0FFF_FFF0) == 0`.
#[inline(always)]
pub(super) unsafe fn emit_keep_24_from4(lo: uint8x16_t, hi: uint8x16_t, keep: u32, mut d: *mut u8) -> *mut u8 {
    let (s0, s1) = unsafe { (vextq_u8::<4>(lo, hi), vextq_u8::<4>(hi, b(0))) };
    let k = keep >> 4;
    let mut emit8 = |x: uint8x16_t, half: usize, m: u32| {
        let row = (m & 0xFF) as usize;
        unsafe {
            let sh = vld1_u8(PACK8.0[half][row].as_ptr());
            vst1_u8(d, vqtbl1_u8(x, sh));
            d = d.add(*PACK8_LEN.get_unchecked(row) as usize);
        }
    };
    emit8(s0, 0, k);
    emit8(s0, 1, k >> 8);
    emit8(s1, 0, k >> 16);
    d
}

/// Emits 16 lanes where lane `k` writes `[lo[k], hi[k]]` if bit `k` of `is2_mask` is set, else `[lo[k]]`.
/// Uses `vzip1q_u8`/`vzip2q_u8` + 2× 1-reg `vqtbl1q_u8` (`EXP2_PACK`) + `EXP2_PACK_LEN`.
///
/// # Safety
/// Caller must guarantee at least 48 writable bytes at `d`.
#[inline(always)]
pub(super) unsafe fn emit_exp2_16(lo: uint8x16_t, hi: uint8x16_t, is2_mask: u32, mut d: *mut u8) -> *mut u8 {
    unsafe {
        let p0 = vzip1q_u8(lo, hi);
        let p1 = vzip2q_u8(lo, hi);
        let r0 = (is2_mask & 0xFF) as usize;
        let sh0 = vld1q_u8(EXP2_PACK.0.as_ptr().add(r0).cast());
        vst1q_u8(d, vqtbl1q_u8(p0, sh0));
        d = d.add(*EXP2_PACK_LEN.get_unchecked(r0) as usize);
        let r1 = ((is2_mask >> 8) & 0xFF) as usize;
        let sh1 = vld1q_u8(EXP2_PACK.0.as_ptr().add(r1).cast());
        vst1q_u8(d, vqtbl1q_u8(p1, sh1));
        d = d.add(*EXP2_PACK_LEN.get_unchecked(r1) as usize);
    }
    d
}

/// Emits 32 lanes (`(lo0, hi0)` then `(lo1, hi1)`) where lane `k` writes `[lo[k], hi[k]]` if bit
/// `k` of `is2_mask` is set, else `[lo[k]]`.
///
/// # Safety
/// Caller must guarantee at least 80 writable bytes at `d`.
#[inline(always)]
pub(super) unsafe fn emit_exp2_32(
    lo0: uint8x16_t,
    lo1: uint8x16_t,
    hi0: uint8x16_t,
    hi1: uint8x16_t,
    is2_mask: u32,
    mut d: *mut u8,
) -> *mut u8 {
    unsafe {
        d = emit_exp2_16(lo0, hi0, is2_mask, d);
        d = emit_exp2_16(lo1, hi1, is2_mask >> 16, d);
    }
    d
}

/// Copies consecutive 64 B pure-ASCII blocks directly from `ptr[*i..len]` to `*d` with zero
/// `dst.grow` checks or register spills in the hot inner loop (`avail` hoisted before the loop).
///
/// # Safety
/// `*i <= len`, `*d <= *end`, and `dst` owns the buffer ending at `*end`.
#[inline(always)]
pub(super) unsafe fn copy_ascii_64(
    ptr: *const u8,
    len: usize,
    i: &mut usize,
    dst: &mut DstBuf<'_>,
    d: &mut *mut u8,
    end: &mut *mut u8,
) {
    unsafe {
        loop {
            let avail = (len - *i).min(*end as usize - *d as usize);
            let ascii_end = *i + avail;
            let mut ci = *i;
            let mut cd = *d;
            while ci + 64 <= ascii_end {
                let ap = ptr.add(ci);
                let a0 = vld(ap);
                let a1 = vld(ap.add(16));
                let a2 = vld(ap.add(32));
                let a3 = vld(ap.add(48));
                if !is_ascii(vorrq_u8(vorrq_u8(a0, a1), vorrq_u8(a2, a3))) {
                    *i = ci;
                    *d = cd;
                    return;
                }
                vst1q_u8(cd, a0);
                vst1q_u8(cd.add(16), a1);
                vst1q_u8(cd.add(32), a2);
                vst1q_u8(cd.add(48), a3);
                cd = cd.add(64);
                ci += 64;
            }
            *i = ci;
            *d = cd;
            if ci + 64 > len {
                return;
            }
            dst.dst = cd;
            dst.grow(256);
            *d = dst.dst;
            *end = dst.end;
        }
    }
}

// ---------------------------------------------------------------- Kana NFC & NFD streaming kernels

static KANA_VOICED_LUT: Align16 = {
    let mut t = [0u8; 16];
    let bytes = KANA_VOICED_64.to_le_bytes();
    let mut k = 0;
    while k < 8 {
        t[k] = bytes[k];
        k += 1;
    }
    Align16(t)
};

static BIT_LUT8: Align16 = Align16([1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0]);

// Compile-time proof that every code point in `U+3040..=307F` and `U+30A0..=30DF` (`is_kana_64`)
// is either NFD+NFKD-calm or an algebraic voiced Kana in `KANA_VOICED_64`, so `stream_kana_nfd_neon`
// accepts all of `is_kana_64` in `ok` without a redundant unvoiced filter.
const _: () = {
    const fn prop_id_const(c: u32) -> u8 {
        let block = (c >> 6) as usize;
        let off = OFF_BLOCK_IDX + block * 2;
        let row = u16::from_le_bytes([DATA.0[off], DATA.0[off + 1]]) as usize;
        DATA.0[OFF_ROWS + (row << 6) + (c & 63) as usize]
    }
    const fn meta_const(id: u8) -> (u8, u8) {
        let off = OFF_META + (id as usize) * 2;
        (DATA.0[off], DATA.0[off + 1])
    }
    let mut base = 0x3040u32;
    while base <= 0x30A0 {
        let mut h = 0u32;
        while h < 64 {
            let cp = base + h;
            let voiced = ((KANA_VOICED_64 >> h) & 1) != 0;
            let (ccc, flags) = meta_const(prop_id_const(cp));
            if !voiced {
                assert!(ccc == 0 && (flags & (FLAG_DECOMP | FLAG_COMPAT_DECOMP)) == 0);
            } else {
                let d1 = ((KANA_DAKUTEN_64 >> h) & 1) != 0;
                let d2 = ((KANA_HANDAKUTEN_64 >> h) & 1) != 0;
                assert!(d1 ^ d2);
            }
            h += 1;
        }
        base += 0x60;
    }
};

#[inline(always)]
fn kana_fw_vec_16(v0: uint8x16_t, v1: uint8x16_t, v2: uint8x16_t, e3_lead: uint8x16_t) -> uint8x16_t {
    unsafe {
        let is_ef = vceqq_u8(v0, b(0xEF));
        let is_bc = vandq_u8(vceqq_u8(v1, b(0xBC)), vcgeq_u8(v2, b(0x81)));
        let is_bd = vandq_u8(vceqq_u8(v1, b(0xBD)), vcleq_u8(v2, b(0x9E)));
        let ef_fw = vandq_u8(is_ef, vorrq_u8(is_bc, is_bd));
        let sp_3000 = vandq_u8(e3_lead, vandq_u8(vceqq_u8(v1, b(0x80)), vceqq_u8(v2, b(0x80))));
        vorrq_u8(ef_fw, sp_3000)
    }
}

/// Japanese Kana (+ Fullwidth ASCII / `U+3000` when `COMPAT`) `NFD -> NFC/NFKC` streaming kernel
/// (AArch64 NEON): scans 28 B blocks with a single `movemask_16x4_w` for `!COMPAT` (1 V→GPR
/// transfer per 28 B), copying clean blocks 28 B at a time and composing dakuten/handakuten in place.
#[inline(never)]
pub(crate) fn stream_kana_nfc_neon<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const LANES_28: u32 = (1u32 << 28) - 1;
    const LANES_29: u32 = (1u32 << 29) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    let w = load_bit_weights();
    let c0 = b(0xC0);
    let mut d = dst.dst;
    let mut end = dst.end;

    #[inline(always)]
    fn eval_half<const COMPAT: bool>(
        v0: uint8x16_t,
        v1: uint8x16_t,
        v2: uint8x16_t,
        c0: uint8x16_t,
    ) -> (uint8x16_t, uint8x16_t, uint8x16_t) {
        unsafe {
            let e3_lead = vceqq_u8(v0, b(0xE3));
            let mark_v = vandq_u8(e3_lead, vandq_u8(vceqq_u8(v1, b(0x82)), in_range_u8(v2, 0x99, 1)));
            let mut ok = vorrq_u8(
                in_range_u8(v0, 0xE4, 5),
                vorrq_u8(calm_e3_nfc::<COMPAT>(e3_lead, v1, v2), mark_v),
            );
            let fw_v = if COMPAT {
                let fw = kana_fw_vec_16(v0, v1, v2, e3_lead);
                ok = vorrq_u8(ok, fw);
                fw
            } else {
                ok = vorrq_u8(ok, vandq_u8(vceqq_u8(v0, b(0xEF)), vcgeq_u8(v1, b(0xB9))));
                b(0)
            };
            let bad_v = vbicq_u8(vcgeq_u8(v0, c0), ok);
            (bad_v, mark_v, fw_v)
        }
    }

    'blocks: while i + 44 <= len {
        if (end as usize - d as usize) < 48 {
            dst.dst = d;
            dst.grow(48);
            d = dst.dst;
            end = dst.end;
        }
        unsafe {
            let p = ptr.add(i);
            let v0_lo = vld(p);
            let v0_hi = vld(p.add(16));
            let v1_lo = vextq_u8::<1>(v0_lo, v0_hi);
            let v2_lo = vextq_u8::<2>(v0_lo, v0_hi);
            let v1_hi = vld(p.add(17));
            let v2_hi = vld(p.add(18));

            let (bad_lo, mark_lo, fw_lo) = eval_half::<COMPAT>(v0_lo, v1_lo, v2_lo, c0);
            let (bad_hi, mark_hi, fw_hi) = eval_half::<COMPAT>(v0_hi, v1_hi, v2_hi, c0);

            let packed = movemask_16x4_w(bad_lo, bad_hi, mark_lo, mark_hi, w);
            if ((packed as u32) & LANES_28) != 0 {
                break;
            }
            let m_mark_all = ((packed >> 32) as u32) & LANES_29;
            let fw_all = if COMPAT {
                movemask_16x2_w(fw_lo, fw_hi, w) & LANES_28
            } else {
                0u32
            };

            if (m_mark_all | fw_all) == 0 {
                vst1q_u8(d, v0_lo);
                vst1q_u8(d.add(16), v0_hi);
                d = d.add(28);
                i += 28;
                continue;
            }

            if (m_mark_all & 7) != 0 || (m_mark_all & (m_mark_all << 3)) != 0 {
                break;
            }
            let mut stride = if (m_mark_all & (7u32 << 26)) != 0 {
                23 + (m_mark_all >> 26).trailing_zeros() as usize
            } else {
                28
            };
            if (m_mark_all & (3u32 << (stride - 2))) != 0 {
                break;
            }
            if COMPAT && stride >= 2 && (fw_all & (3u32 << (stride - 2))) != 0 {
                stride = stride - 2 + (fw_all >> (stride - 2)).trailing_zeros() as usize;
                if stride == 0 {
                    break;
                }
            }
            let mask_s = (1u32 << stride) - 1;
            let m_mark = m_mark_all & mask_s;
            let m_fw = fw_all & mask_s;
            let mut hits = m_mark | m_fw;
            if hits == 0 {
                vst1q_u8(d, v0_lo);
                vst1q_u8(d.add(16), v0_hi);
                d = d.add(stride);
                i += stride;
                continue;
            }

            let mut prev = 0usize;
            while hits != 0 {
                let tz = hits.trailing_zeros() as usize;
                hits &= hits - 1;
                if ((m_mark >> tz) & 1) != 0 {
                    let base_off = tz - 3;
                    if base_off < prev || *p.add(base_off) != 0xE3 {
                        i += prev;
                        break 'blocks;
                    }
                    let b1 = *p.add(base_off + 1);
                    let b2 = *p.add(base_off + 2);
                    let a = 0x3000u32 | (((b1 & 0x3F) as u32) << 6) | (b2 & 0x3F) as u32;
                    let comp = compose_kana_fast(a, *p.add(tz + 2));
                    if comp == 0 {
                        i += prev;
                        break 'blocks;
                    }
                    let run = base_off - prev;
                    if run != 0 {
                        (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                        if run > 16 {
                            (d.add(16) as *mut [u8; 16])
                                .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                        }
                        d = d.add(run);
                    }
                    let word =
                        (0xE0 | (comp >> 12)) | ((0x80 | ((comp >> 6) & 63)) << 8) | ((0x80 | (comp & 63)) << 16);
                    (d as *mut u32).write_unaligned(word.to_le());
                    d = d.add(3);
                    prev = tz + 3;
                } else {
                    // COMPAT Fullwidth ASCII (`EF BC/BD`) or `U+3000` (`E3 80 80`) -> 1 B ASCII.
                    let run = tz - prev;
                    if run != 0 {
                        (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                        if run > 16 {
                            (d.add(16) as *mut [u8; 16])
                                .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                        }
                        d = d.add(run);
                    }
                    let b0 = *p.add(tz);
                    let ch = if b0 == 0xE3 {
                        0x20u8
                    } else {
                        ((*p.add(tz + 1) << 6) | (*p.add(tz + 2) & 0x3F)).wrapping_add(0x20)
                    };
                    *d = ch;
                    d = d.add(1);
                    prev = tz + 3;
                }
            }
            let rem = stride - prev;
            if rem != 0 {
                (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                if rem > 16 {
                    (d.add(16) as *mut [u8; 16])
                        .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                }
                d = d.add(rem);
            }
            i += stride;
        }
    }

    (i, d) = unsafe { kana_nfc_exit_retract::<COMPAT>(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// Japanese Kana (+ Fullwidth ASCII / `U+3000` when `COMPAT`) `NFC -> NFD/NFKD` streaming kernel
/// (AArch64 NEON): scans 30 B blocks with 1-reg `vqtbl1q_u8` voiced-kana classification and a
/// single `movemask_16x4_w` for `!COMPAT` (1 V→GPR transfer per 30 B), avoiding a redundant
/// unvoiced filter (`is_kana_64` is 100% covered) and computing handakuten scalar-side on hits.
#[inline(never)]
pub(crate) fn stream_kana_nfd_neon<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const LANES_30: u32 = (1u32 << 30) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    let w = load_bit_weights();
    let voiced_lut = unsafe { vld1q_u8(KANA_VOICED_LUT.0.as_ptr()) };
    let blut = unsafe { vld1q_u8(BIT_LUT8.0.as_ptr()) };
    let c0 = b(0xC0);
    let mut d = dst.dst;
    let mut end = dst.end;

    #[inline(always)]
    fn eval_half<const COMPAT: bool>(
        v0: uint8x16_t,
        v1: uint8x16_t,
        v2: uint8x16_t,
        voiced_lut: uint8x16_t,
        blut: uint8x16_t,
        c0: uint8x16_t,
    ) -> (uint8x16_t, uint8x16_t, uint8x16_t) {
        unsafe {
            let e3_lead = vceqq_u8(v0, b(0xE3));
            let is_81 = vceqq_u8(v1, b(0x81));
            let is_82 = vceqq_u8(v1, b(0x82));
            let is_83 = vceqq_u8(v1, b(0x83));
            let ge_a0 = vcgeq_u8(v2, b(0xA0));
            let is_kana_64 = vorrq_u8(is_81, vorrq_u8(vandq_u8(is_82, ge_a0), vbicq_u8(is_83, ge_a0)));
            let h = veorq_u8(vandq_u8(v2, b(0x3F)), vshlq_n_u8::<4>(vandq_u8(v1, b(2))));
            let bval = vqtbl1q_u8(voiced_lut, vshrq_n_u8::<3>(h));
            let bmsk = vqtbl1q_u8(blut, vandq_u8(h, b(7)));
            let voiced_v = vandq_u8(vandq_u8(e3_lead, is_kana_64), vtstq_u8(bval, bmsk));

            // All of `is_kana_64` is either unvoiced calm or algebraic voiced (proven above).
            let p80 = vandq_u8(
                vceqq_u8(v1, b(0x80)),
                if COMPAT {
                    in_range_u8(v2, 0x81, 0x28)
                } else {
                    in_range_u8(v2, 0x80, 0x29)
                },
            );
            let p90 = vcgeq_u8(v1, b(0x90));
            let p82_tail = vandq_u8(is_82, vbicq_u8(in_range_u8(v2, 0x80, 0x18), vceqq_u8(v2, b(0x94))));
            let p83_bad = vorrq_u8(vceqq_u8(v2, b(0xB4)), in_range_u8(v2, 0xB7, 3));
            let p83_tail = vandq_u8(is_83, vbicq_u8(in_range_u8(v2, 0xA0, 0x1D), p83_bad));
            let e3_ok = vandq_u8(
                e3_lead,
                vorrq_u8(vorrq_u8(p80, p90), vorrq_u8(is_kana_64, vorrq_u8(p82_tail, p83_tail))),
            );
            let mut ok = vorrq_u8(in_range_u8(v0, 0xE4, 5), e3_ok);
            let fw_v = if COMPAT {
                let fw = kana_fw_vec_16(v0, v1, v2, e3_lead);
                ok = vorrq_u8(ok, fw);
                fw
            } else {
                ok = vorrq_u8(ok, vandq_u8(vceqq_u8(v0, b(0xEF)), vcgeq_u8(v1, b(0xB9))));
                b(0)
            };
            let bad_v = vbicq_u8(vcgeq_u8(v0, c0), ok);
            (bad_v, voiced_v, fw_v)
        }
    }

    while i + 46 <= len {
        if (end as usize - d as usize) < 80 {
            dst.dst = d;
            dst.grow(80);
            d = dst.dst;
            end = dst.end;
        }
        unsafe {
            let p = ptr.add(i);
            let v0_lo = vld(p);
            let v0_hi = vld(p.add(16));
            let v1_lo = vextq_u8::<1>(v0_lo, v0_hi);
            let v2_lo = vextq_u8::<2>(v0_lo, v0_hi);
            let v1_hi = vld(p.add(17));
            let v2_hi = vld(p.add(18));

            let (bad_lo, voiced_lo, fw_lo) = eval_half::<COMPAT>(v0_lo, v1_lo, v2_lo, voiced_lut, blut, c0);
            let (bad_hi, voiced_hi, fw_hi) = eval_half::<COMPAT>(v0_hi, v1_hi, v2_hi, voiced_lut, blut, c0);

            let packed = movemask_16x4_w(bad_lo, bad_hi, voiced_lo, voiced_hi, w);
            if ((packed as u32) & LANES_30) != 0 {
                break;
            }
            let voiced_all = ((packed >> 32) as u32) & LANES_30;
            let fw_all = if COMPAT {
                movemask_16x2_w(fw_lo, fw_hi, w) & LANES_30
            } else {
                0u32
            };
            let hits_all = voiced_all | fw_all;
            let stride = if (hits_all & (3u32 << 28)) != 0 {
                28 + (hits_all >> 28).trailing_zeros() as usize
            } else {
                30
            };
            let mask_s = (1u32 << stride) - 1;
            let mut hits = hits_all & mask_s;
            if hits == 0 {
                vst1q_u8(d, v0_lo);
                vst1q_u8(d.add(16), v0_hi);
                d = d.add(stride);
                i += stride;
                continue;
            }

            let mut prev = 0usize;
            while hits != 0 {
                let tz = hits.trailing_zeros() as usize;
                hits &= hits - 1;
                let run = tz - prev;
                if run != 0 {
                    (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                    if run > 16 {
                        (d.add(16) as *mut [u8; 16])
                            .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                    }
                    d = d.add(run);
                }
                if !COMPAT || ((voiced_all >> tz) & 1) != 0 {
                    let b1 = *p.add(tz + 1);
                    let b2 = *p.add(tz + 2);
                    let h = ((b2 & 0x3F) ^ ((b1 & 2) << 4)) as u32;
                    let delta = 1u8 + (((KANA_HANDAKUTEN_64 >> h) & 1) as u8);
                    let (o1, o2) = if b1 == 0x83 && b2 == 0x80 {
                        (0x82u8, 0xBFu8)
                    } else {
                        (b1, b2 - delta)
                    };
                    let mark = 0x98u8 + delta;
                    let word =
                        0x0000_0082_E300_00E3u64 | ((o1 as u64) << 8) | ((o2 as u64) << 16) | ((mark as u64) << 40);
                    (d as *mut u64).write_unaligned(word.to_le());
                    d = d.add(6);
                } else {
                    let b0 = *p.add(tz);
                    let ch = if b0 == 0xE3 {
                        0x20u8
                    } else {
                        ((*p.add(tz + 1) << 6) | (*p.add(tz + 2) & 0x3F)).wrapping_add(0x20)
                    };
                    *d = ch;
                    d = d.add(1);
                }
                prev = tz + 3;
            }
            let rem = stride - prev;
            if rem != 0 {
                (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                if rem > 16 {
                    (d.add(16) as *mut [u8; 16])
                        .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                }
                d = d.add(rem);
            }
            i += stride;
        }
    }

    (i, d) = unsafe { kana_nfd_exit_retract::<COMPAT>(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

// ---------------------------------------------------------------- Latin NFC & NFD streaming kernels

/// Latin (`C3..C5` = `U+00C0..=U+017F`) + Vietnamese (`C6`, `E1 BA/BB`) `NFC -> NFD/NFKD`
/// streaming kernel (AArch64 NEON): validates 30 B blocks with a single `movemask_16x4_w`
/// (1 V→GPR `fmov` per 30 B), draining decomposable `C3..C5` leads via `LATIN_NFD_UTF8` and
/// handing off Vietnamese leads to `viet::stream_viet_nfd_loop`.
#[inline(never)]
pub(crate) fn stream_latin_nfd_neon<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const OWN_30: u32 = (1u32 << 30) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;

    let (col, row) = load_hot_nib::<true, COMPAT>();
    let w = load_bit_weights();
    let c0f = b(0x0F);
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
        unsafe {
            let p = ptr.add(i);
            let v0_lo = vld(p);
            let v0_hi = vld(p.add(16));

            let hot_lo = hot_nibble_16(v0_lo, col, row, c0f);
            let hot_hi = hot_nibble_16(v0_hi, col, row, c0f);
            let lat_lo = in_range_u8(v0_lo, 0xC3, 2);
            let lat_hi = in_range_u8(v0_hi, 0xC3, 2);
            let bad_lo = vbicq_u8(hot_lo, lat_lo);
            let bad_hi = vbicq_u8(hot_hi, lat_hi);

            let packed = movemask_16x4_w(bad_lo, bad_hi, lat_lo, lat_hi, w);
            let bad = (packed as u32) & OWN_30;
            let lat_mask = (packed >> 32) as u32;

            if bad != 0 {
                let vi_lo = vorrq_u8(vceqq_u8(v0_lo, b(0xE1)), vceqq_u8(v0_lo, b(0xC6)));
                let vi_hi = vorrq_u8(vceqq_u8(v0_hi, b(0xE1)), vceqq_u8(v0_hi, b(0xC6)));
                if !is_zero(vorrq_u8(vi_lo, vi_hi)) {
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
                vst1q_u8(d, v0_lo);
                vst1q_u8(d.add(16), v0_hi);
                d = d.add(stride);
                i += stride;
                if bad != 0 {
                    break;
                }
                if is_ascii(vorrq_u8(v0_lo, v0_hi)) {
                    copy_ascii_64(ptr, len, &mut i, dst, &mut d, &mut end);
                }
                continue;
            }

            let mut prev = 0usize;
            while m != 0 {
                let off = m.trailing_zeros() as usize;
                m &= m - 1;
                let b0 = *p.add(off);
                let b1 = *p.add(off + 1);
                let word = LATIN_NFD_UTF8[(((b0 - 0xC3) as usize) << 6) | (b1 & 63) as usize];
                if word == 0 || (!COMPAT && word == 1) {
                    continue;
                }
                let run = off - prev;
                if run != 0 {
                    (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                    if run > 16 {
                        (d.add(16) as *mut [u8; 16])
                            .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                    }
                    d = d.add(run);
                }
                if COMPAT && word == 1 {
                    i += off;
                    break 'blocks;
                }
                (d as *mut u32).write_unaligned(word.to_le());
                d = d.add(3);
                prev = off + 2;
            }
            let rem = stride - prev;
            if rem != 0 {
                (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                if rem > 16 {
                    (d.add(16) as *mut [u8; 16])
                        .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                }
                d = d.add(rem);
            }
            i += stride;
            if bad != 0 {
                break;
            }
        }
    }

    if viet {
        dst.dst = d;
        super::viet::stream_viet_nfd_loop::<COMPAT>(bytes, &mut i, dst);
        d = dst.dst;
    }

    (i, d) = unsafe { latin_nfd_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

/// Latin + Vietnamese (`ASCII 40..7F + CC 80..BF [+ CC 80..BF] -> 2B/3B UTF-8`) `NFD -> NFC/NFKC`
/// streaming kernel (AArch64 NEON): computes `bad_cc` in NEON vectors via `vextq_u8` so only a
/// **single** `movemask_16x4_w` (1 V→GPR `fmov` per 28 B!) runs per iteration; runs with 3 B
/// composites or 2-mark Vietnamese bases hand off to `viet::stream_viet_nfc_loop`.
#[inline(never)]
pub(crate) fn stream_latin_nfc_neon<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const OWN_28: u32 = (1u32 << 28) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 1 || i >= len || unsafe { *ptr.add(i) } == 0xCC {
        return;
    }

    let (col, row) = load_hot_nib::<false, COMPAT>();
    let w = load_bit_weights();
    let c0f = b(0x0F);
    let c_cc = b(0xCC);
    let c_c0 = b(0xC0);
    let c_40 = b(0x40);
    let zero = b(0);
    let mut d = dst.dst;
    let mut end = dst.end;
    let mut viet = false;

    'blocks: while i + 44 <= len {
        if (end as usize - d as usize) < 64 {
            dst.dst = d;
            dst.grow(64);
            d = dst.dst;
            end = dst.end;
        }
        unsafe {
            // SAFETY: `1 <= i` and `i + 44 <= len`, so `i-1..i+44` are all in bounds.
            let p = ptr.add(i);
            let v_lo = vld(p);
            let v_hi = vld(p.add(16));
            let pm1_lo = vld(p.sub(1));
            let pm1_hi = vextq_u8::<15>(v_lo, v_hi);

            let hot_lo = hot_nibble_16(v_lo, col, row, c0f);
            let hot_hi = hot_nibble_16(v_hi, col, row, c0f);
            let cc_lo = vceqq_u8(v_lo, c_cc);
            let cc_hi = vceqq_u8(v_hi, c_cc);
            let bad_all_lo = vbicq_u8(hot_lo, cc_lo);
            let bad_all_hi = vbicq_u8(hot_hi, cc_hi);

            let prev_ok_lo = vceqq_u8(vandq_u8(pm1_lo, c_c0), c_40);
            let prev_ok_hi = vceqq_u8(vandq_u8(pm1_hi, c_c0), c_40);

            // Compute `bad_cc = cc & (!prev_ok | (cc << 2) | (cc >> 2) | (bad_all >> 2))` in vectors!
            let (cc_u2_lo, cc_u2_hi) = shift_up2_32(cc_lo, cc_hi, zero);
            let cc_d2_lo = vextq_u8::<2>(cc_lo, cc_hi);
            let cc_d2_hi = vextq_u8::<2>(cc_hi, zero);
            let ba_d2_lo = vextq_u8::<2>(bad_all_lo, bad_all_hi);
            let ba_d2_hi = vextq_u8::<2>(bad_all_hi, zero);

            let bad_cc_lo = vorrq_u8(
                vbicq_u8(cc_lo, prev_ok_lo),
                vandq_u8(cc_lo, vorrq_u8(vorrq_u8(cc_u2_lo, cc_d2_lo), ba_d2_lo)),
            );
            let bad_cc_hi = vorrq_u8(
                vbicq_u8(cc_hi, prev_ok_hi),
                vandq_u8(cc_hi, vorrq_u8(vorrq_u8(cc_u2_hi, cc_d2_hi), ba_d2_hi)),
            );
            let bcc_d1_lo = vextq_u8::<1>(bad_cc_lo, bad_cc_hi);
            let bcc_d1_hi = vextq_u8::<1>(bad_cc_hi, zero);
            let bad_lo = vorrq_u8(bad_all_lo, vorrq_u8(bad_cc_lo, bcc_d1_lo));
            let bad_hi = vorrq_u8(bad_all_hi, vorrq_u8(bad_cc_hi, bcc_d1_hi));

            let packed = movemask_16x4_w(bad_lo, bad_hi, cc_lo, cc_hi, w);
            let bad = (packed as u32) & OWN_28;
            let is_cc = (packed >> 32) as u32;

            if bad != 0 && (is_cc & (is_cc >> 2)) != 0 {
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

            // Every `is_cc` bit `< stride` already has `bad_cc == 0` because `bad` includes `bad_cc`.
            let mut m = is_cc & ((1u32 << stride) - 1);
            if m == 0 {
                vst1q_u8(d, v_lo);
                vst1q_u8(d.add(16), v_hi);
                d = d.add(stride);
                i += stride;
                if bad != 0 {
                    break;
                }
                if is_ascii(vorrq_u8(v_lo, v_hi)) {
                    copy_ascii_64(ptr, len, &mut i, dst, &mut d, &mut end);
                    // If the non-ASCII byte that broke the ASCII loop is `0xCC`, step back 1 byte
                    // onto its preceding ASCII base (copied 1:1 to `d - 1`) so `'blocks` composes it.
                    if i < len && *ptr.add(i) == 0xCC {
                        i -= 1;
                        d = d.sub(1);
                    }
                }
                continue;
            }

            let mut prev = 0usize;
            while m != 0 {
                let off = m.trailing_zeros() as usize;
                m &= m - 1;
                let a = *p.add(off - 1);
                let b2 = *p.add(off + 1);
                let u = ASCII_MARK_UTF8[(((b2 & 63) as usize) << 6) | (a & 63) as usize];
                if u == 0 {
                    continue;
                }
                let base_off = off - 1;
                let run = base_off - prev;
                if run != 0 {
                    (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                    if run > 16 {
                        (d.add(16) as *mut [u8; 16])
                            .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                    }
                    d = d.add(run);
                }
                if u == 0xFFFF {
                    i += base_off;
                    viet = true;
                    break 'blocks;
                }
                (d as *mut u16).write_unaligned(u.to_le());
                d = d.add(2);
                prev = off + 2;
            }
            let rem = stride - prev;
            if rem != 0 {
                (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                if rem > 16 {
                    (d.add(16) as *mut [u8; 16])
                        .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                }
                d = d.add(rem);
            }
            i += stride;
            if bad != 0 {
                break;
            }
        }
    }

    if viet && i >= 1 {
        dst.dst = d;
        super::viet::stream_viet_nfc_loop::<COMPAT>(bytes, &mut i, dst);
        d = dst.dst;
    }

    (i, d) = unsafe { latin_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}
