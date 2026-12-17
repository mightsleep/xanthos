//! AArch64 NEON backend (16-byte vectors with 64 B/iter unrolled scanning, 2-instruction
//! `vqtbl4q_u8` Stage-1 lookup, overlapped short-string scanner, and NEON Hangul `NFC -> NFD`
//! streaming kernel).

use alloc::borrow::Cow;
use alloc::string::String;
use core::arch::aarch64::*;

use crate::dirty::*;
use crate::portable;
use crate::tables::*;

// ---------------------------------------------------------------- NEON primitives

#[inline(always)]
fn b(x: u8) -> uint8x16_t {
    unsafe { vdupq_n_u8(x) }
}

#[inline(always)]
unsafe fn vld(p: *const u8) -> uint8x16_t {
    unsafe { vld1q_u8(p) }
}

/// True (`0xFF` lane) iff `a.wrapping_sub(lo) <= len` (2 native unsigned NEON instructions).
#[inline(always)]
fn in_range_u8(a: uint8x16_t, lo: u8, len: u8) -> uint8x16_t {
    unsafe { vcleq_u8(vsubq_u8(a, b(lo)), b(len)) }
}

/// True (`0xFF` lane) iff `a.wrapping_sub(lo) > len` (2 native unsigned NEON instructions).
#[inline(always)]
fn out_range_u8(a: uint8x16_t, lo: u8, len: u8) -> uint8x16_t {
    unsafe { vcgtq_u8(vsubq_u8(a, b(lo)), b(len)) }
}

/// Fast zero test using a single horizontal `umaxv` across 32-bit lanes.
#[inline(always)]
fn is_zero(v: uint8x16_t) -> bool {
    unsafe { vmaxvq_u32(vreinterpretq_u32_u8(v)) == 0 }
}

/// Fast pure-ASCII test (`all bytes < 0x80`) using a single `umaxv`.
#[inline(always)]
fn is_ascii(v: uint8x16_t) -> bool {
    unsafe { vmaxvq_u8(v) < 0x80 }
}

static BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// Packs the high bit of every `0xFF`/`0x00` byte lane into a 16-bit mask (single GPR transfer).
#[inline(always)]
fn movemask_16(v: uint8x16_t) -> u16 {
    unsafe {
        let m = vandq_u8(v, vld1q_u8(BIT_WEIGHTS.as_ptr()));
        let p1 = vpaddq_u8(m, m);
        let p2 = vpaddq_u8(p1, p1);
        let p3 = vpaddq_u8(p2, p2);
        vgetq_lane_u16(vreinterpretq_u16_u8(p3), 0)
    }
}

/// Packs the high bit of any byte vector (even non-`0xFF`/`0x00` bytes) into a 16-bit mask.
#[inline(always)]
fn msb_mask_16(v: uint8x16_t) -> u16 {
    unsafe { movemask_16(vcltq_s8(vreinterpretq_s8_u8(v), vdupq_n_s8(0))) }
}

/// Builds a 64-byte `vqtbl4q_u8` lookup table from a 64-bit `HOT_BITS_*` mask (`0xFF` = hot).
const fn hot_lut_64(bits: u64) -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut k = 0;
    while k < 64 {
        if ((bits >> k) & 1) != 0 {
            t[k] = 0xFF;
        }
        k += 1;
    }
    t
}

#[repr(align(16))]
struct HotLut([u8; 64]);

static HOT_LUT_NFC: HotLut = HotLut(hot_lut_64(HOT_BITS_NFC));
static HOT_LUT_NFD: HotLut = HotLut(hot_lut_64(HOT_BITS_NFD));
static HOT_LUT_NFKC: HotLut = HotLut(hot_lut_64(HOT_BITS_NFKC));
static HOT_LUT_NFKD: HotLut = HotLut(hot_lut_64(HOT_BITS_NFKD));

#[inline(always)]
fn load_hot_tbl<const NFD: bool, const COMPAT: bool>() -> uint8x16x4_t {
    let lut = match (NFD, COMPAT) {
        (false, false) => &HOT_LUT_NFC.0,
        (true, false) => &HOT_LUT_NFD.0,
        (false, true) => &HOT_LUT_NFKC.0,
        (true, true) => &HOT_LUT_NFKD.0,
    };
    unsafe { vld1q_u8_x4(lut.as_ptr()) }
}

/// Stage-1 64-entry `hot_lead` lookup in 2 NEON instructions (`sub` + `tbl`):
/// `0xC0..=0xFF` maps to `0..=63` (looked up in `tbl`), while `0x00..=0xBF` wraps to `>= 64`
/// and `vqtbl4q_u8` zeroes out-of-range indices automatically.
#[inline(always)]
fn hot_lead_vec(v0: uint8x16_t, c0: uint8x16_t, tbl: uint8x16x4_t) -> uint8x16_t {
    unsafe { vqtbl4q_u8(tbl, vsubq_u8(v0, c0)) }
}

// ---------------------------------------------------------------- NEON Hangul NFC -> NFD kernel

const HANGUL_NFD_BLOCK: usize = 8;

#[repr(align(16))]
struct HangulNfdPack([[u8; 16]; 256]);
static HANGUL_NFD_PACK: HangulNfdPack = HangulNfdPack(hangul_nfd_pack());
static HANGUL_NFD_PACK_LEN: [u8; 256] = hangul_nfd_pack_len();

const fn hangul_nfd_pack() -> [[u8; 16]; 256] {
    let mut t = [[0x80u8; 16]; 256];
    let mut idx = 0usize;
    while idx < 256 {
        let mut o = 0usize;
        let mut k = 0usize;
        while k < 4 {
            if (idx >> k) & 1 != 0 {
                let n = if (idx >> (4 + k)) & 1 != 0 { 3 } else { 1 };
                let mut b = 0;
                while b < n {
                    t[idx][o] = (4 * k + b) as u8;
                    o += 1;
                    b += 1;
                }
            }
            k += 1;
        }
        idx += 1;
    }
    t
}

const fn hangul_nfd_pack_len() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut idx = 0usize;
    while idx < 256 {
        let has = (idx & 15) as u32;
        let is3 = (idx >> 4) as u32 & has;
        t[idx] = (has.count_ones() + 2 * is3.count_ones()) as u8;
        idx += 1;
    }
    t
}

// Exhaustive compile-time proof over all 11,172 Hangul syllables for NEON `vqdmulhq_s16` flat division.
const _: () = {
    let mut s = 0u32;
    while s < S_COUNT {
        // `vqdmulhq_s16(s, k)` computes `(s * k * 2) >> 16 = (s * k) >> 15` for `0 <= s, k < 32768`.
        let l = ((s * 28_533) >> 15) >> 9;
        let q = ((s * 18_725) >> 15) >> 4;
        let t = s - 28 * q;
        let v = q - 21 * l;
        assert!(l == s / 588 && t == s % 28 && v == (s % 588) / 28);
        let jl = 0x1100 + l;
        let jv = 0x1161 + v;
        assert!(0x80 + l == (0x80 | (jl & 0x3F)) && 0x84 == (0x80 | ((jl >> 6) & 0x3F)));
        assert!(0xA1 + v == (0x80 | (jv & 0x3F)) && 0x85 == (0x80 | ((jv >> 6) & 0x3F)));
        let ct = t + 0x02A7 + if t > 24 { 0xC0 } else { 0 };
        if t == 0 {
            assert!(ct == 0x02A7);
        } else {
            let jt = 0x11A7 + t;
            assert!(ct != 0x02A7);
            assert!((ct & 0xFF) == (0x80 | (jt & 0x3F)) && (ct >> 8) + 0x84 == (0x80 | ((jt >> 6) & 0x3F)));
        }
        s += 1;
    }
    // Proof that `vqtbl4q_u8(HOT_LUT, v0 - 0xC0)` selects exactly `0xC0..=0xFF` hot leads.
    let mut x = 0u32;
    while x < 256 {
        let idx = (x as u8).wrapping_sub(0xC0) as usize;
        let got = if idx < 64 { HOT_LUT_NFC.0[idx] } else { 0 };
        let exp = if x >= 0xC0 && ((HOT_BITS_NFC >> (x & 63)) & 1) != 0 {
            0xFF
        } else {
            0
        };
        assert!(got == exp);
        x += 1;
    }
};

/// One 8 B Hangul `NFC -> NFD/NFKD` block at `i`.
///
/// # Safety
/// `i + 10 <= bytes.len()` and at least 32 writable bytes at `d`.
#[inline(always)]
unsafe fn hangul_nfd_block(
    bytes: &[u8],
    i: usize,
    mut d: *mut u8,
    carry: &mut (uint16x8_t, uint16x8_t, uint16x8_t),
) -> (usize, *mut u8) {
    unsafe {
        let p = bytes.as_ptr().add(i);
        let w0 = vmovl_u8(vld1_u8(p));
        let w1 = vmovl_u8(vld1_u8(p.add(1)));
        let w2 = vmovl_u8(vld1_u8(p.add(2)));

        let ascii = vcltq_u16(w0, vdupq_n_u16(0x80));
        let lead = vcleq_u16(vsubq_u16(w0, vdupq_n_u16(0xEA)), vdupq_n_u16(3));

        let c3f = vdupq_n_u16(0x3F);
        let cp = vorrq_u16(
            vorrq_u16(vshlq_n_u16::<12>(w0), vshlq_n_u16::<6>(vandq_u16(w1, c3f))),
            vandq_u16(w2, c3f),
        );
        let s = vsubq_u16(cp, vdupq_n_u16(S_BASE as u16));
        let valid = vcltq_u16(s, vdupq_n_u16(S_COUNT as u16));

        // Mask `s` to `0` on out-of-range lanes so signed `vqdmulhq_s16` never sees a negative lane.
        let s_safe = vreinterpretq_s16_u16(vandq_u16(s, valid));
        let l = vshrq_n_u16::<9>(vreinterpretq_u16_s16(vqdmulhq_s16(s_safe, vdupq_n_s16(28_533))));
        let q = vshrq_n_u16::<4>(vreinterpretq_u16_s16(vqdmulhq_s16(s_safe, vdupq_n_s16(18_725))));
        let t = vsubq_u16(vreinterpretq_u16_s16(s_safe), vmulq_u16(q, vdupq_n_u16(28)));
        let v = vsubq_u16(q, vmulq_u16(l, vdupq_n_u16(21)));

        let hv_lead = vaddq_u16(v, vdupq_n_u16(0xA1));
        let ct_lead = vaddq_u16(
            vaddq_u16(t, vdupq_n_u16(0x02A7)),
            vandq_u16(vcgtq_u16(t, vdupq_n_u16(24)), vdupq_n_u16(0xC0)),
        );

        let (p_lead, p_hv, p_ct) = *carry;
        let r1 = vextq_u16::<7>(p_lead, lead);
        let r2 = vextq_u16::<6>(p_lead, lead);
        let hv = vextq_u16::<7>(p_hv, hv_lead);
        let ct = vextq_u16::<6>(p_ct, ct_lead);
        *carry = (lead, hv_lead, ct_lead);

        let x = vandq_u16(r2, ct);
        let hi = vorrq_u16(
            vorrq_u16(vandq_u16(lead, vaddq_u16(l, vdupq_n_u16(0x80))), vandq_u16(r1, hv)),
            vandq_u16(x, vdupq_n_u16(0xFF)),
        );
        let lo_j = vaddq_u16(
            vdupq_n_u16(0x84E1),
            vorrq_u16(vandq_u16(r1, vdupq_n_u16(0x100)), vandq_u16(x, vdupq_n_u16(0xFF00))),
        );
        let lo = vbslq_u16(ascii, w0, lo_j);

        let roles = vorrq_u16(vorrq_u16(lead, r1), r2);
        let t_zero = vceqq_u16(ct, vdupq_n_u16(0x02A7));
        let j3 = vbicq_u16(roles, vandq_u16(r2, t_zero));
        let has = vorrq_u16(ascii, j3);
        let bad = vorrq_u16(
            vceqq_u16(vorrq_u16(ascii, roles), vdupq_n_u16(0)),
            vbicq_u16(lead, valid),
        );

        let (has, j3, adv) = if vmaxvq_u16(bad) != 0 {
            let bm = movemask_16(vmovn_high_u16(vmovn_u16(bad), vdupq_n_u16(0))) as u32;
            let f = bm.trailing_zeros();
            static IOTA: [u16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
            let own = vcltq_u16(vld1q_u16(IOTA.as_ptr()), vdupq_n_u16(f as u16));
            (vandq_u16(has, own), vandq_u16(j3, own), f as usize)
        } else {
            (has, j3, HANGUL_NFD_BLOCK)
        };

        // Pack 8 `has` bits into bits 0..8 and 8 `j3` bits into bits 8..16.
        let hj = vmovn_high_u16(vmovn_u16(has), j3);
        let m = movemask_16(hj) as usize;
        let row0 = (m & 0x0F) | ((m >> 4) & 0xF0);
        let row1 = ((m >> 4) & 0x0F) | ((m >> 8) & 0xF0);

        let items0 = vreinterpretq_u8_u16(vzip1q_u16(lo, hi));
        let items1 = vreinterpretq_u8_u16(vzip2q_u16(lo, hi));

        let sh0 = vld1q_u8(HANGUL_NFD_PACK.0.as_ptr().add(row0).cast());
        vst1q_u8(d, vqtbl1q_u8(items0, sh0));
        d = d.add(*HANGUL_NFD_PACK_LEN.get_unchecked(row0) as usize);

        let sh1 = vld1q_u8(HANGUL_NFD_PACK.0.as_ptr().add(row1).cast());
        vst1q_u8(d, vqtbl1q_u8(items1, sh1));
        d = d.add(*HANGUL_NFD_PACK_LEN.get_unchecked(row1) as usize);

        (adv, d)
    }
}

/// NEON Hangul `NFC -> NFD/NFKD` streaming kernel (8 B blocks, `vqdmulhq_s16` flat division + `tbl`).
pub(crate) fn stream_hangul_nfd_neon(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const B: usize = HANGUL_NFD_BLOCK;
    let len = bytes.len();
    let mut i = *idx;
    let mut d = dst.dst;
    let zero = unsafe { vdupq_n_u16(0) };
    let mut carry = (zero, zero, zero);
    'run: {
        while i + 2 * B + 2 <= len {
            if (dst.end as usize - d as usize) < 64 {
                dst.dst = d;
                dst.grow(64);
                d = dst.dst;
            }
            // SAFETY: `i + 18 <= len` covers both 8 B blocks' `+2` lookahead; 64 B room checked.
            let (adv, nd) = unsafe { hangul_nfd_block(bytes, i, d, &mut carry) };
            d = nd;
            if adv != B {
                i += adv;
                break 'run;
            }
            let (adv, nd) = unsafe { hangul_nfd_block(bytes, i + B, d, &mut carry) };
            d = nd;
            i += B + adv;
            if adv != B {
                break 'run;
            }
        }
        if i + B + 2 <= len {
            if (dst.end as usize - d as usize) < 32 {
                dst.dst = d;
                dst.grow(32);
                d = dst.dst;
            }
            let (adv, nd) = unsafe { hangul_nfd_block(bytes, i, d, &mut carry) };
            d = nd;
            i += adv;
        }
    }
    // A clean block may end inside a syllable (its tail bytes belong to the next block, which did
    // not run): retract the 3 B emitted per byte already taken and stop at the syllable's start.
    if i < len {
        let mut j = i;
        while (unsafe { *bytes.get_unchecked(j) } & 0xC0) == 0x80 {
            j -= 1;
        }
        d = unsafe { d.sub(3 * (i - j)) };
        i = j;
    }
    dst.dst = d;
    *idx = i;
}

// ---------------------------------------------------------------- NEON Hangul NFD -> NFC kernel

const NFC_STRIDE: usize = 24;
const NFC_OWN: u32 = !0xFF;

static HANGUL_NFC_PACK8: [[[u8; 8]; 256]; 2] = hangul_nfc_pack8();
static HANGUL_NFC_PACK8_LEN: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut m = 0usize;
    while m < 256 {
        t[m] = (m as u8).count_ones() as u8;
        m += 1;
    }
    t
};

const fn hangul_nfc_pack8() -> [[[u8; 8]; 256]; 2] {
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
    t
}

/// One 16-lane half of a 32 B Hangul `NFD -> NFC/NFKC` window.
///
/// # Safety
/// `q..q + 24` is readable.
#[inline(always)]
unsafe fn hangul_nfc_half(
    q: *const u8,
    c0: uint8x16_t,
    hot_tbl: uint8x16x4_t,
) -> (u16, u16, u16, uint8x16_t, uint8x16_t, uint8x16_t) {
    unsafe {
        let b0 = vld(q);
        let b1 = vld(q.add(1));
        let b2 = vld(q.add(2));
        let b3 = vld(q.add(3));
        let b4 = vld(q.add(4));
        let b5 = vld(q.add(5));
        let b6 = vld(q.add(6));
        let b7 = vld(q.add(7));
        let b8 = vld(q.add(8));

        let c3f = b(0x3F);
        let low = |x1: uint8x16_t, x2: uint8x16_t| vorrq_u8(vshlq_n_u8::<6>(x1), vandq_u8(x2, c3f));
        let jamo =
            |x0: uint8x16_t, x1: uint8x16_t| vandq_u8(vceqq_u8(x0, b(0xE1)), vceqq_u8(vandq_u8(x1, b(0xFC)), b(0x84)));

        let l = low(b1, b2);
        let v = vsubq_u8(low(b4, b5), b(0x61));
        let t = vsubq_u8(low(b7, b8), b(0xA7));
        let is_l = vandq_u8(jamo(b0, b1), vcleq_u8(l, b(0x12)));
        let valid_l = vandq_u8(is_l, vandq_u8(jamo(b3, b4), vcleq_u8(v, b(20))));
        let has_t = vandq_u8(valid_l, vandq_u8(jamo(b6, b7), in_range_u8(t, 1, 26)));
        let t = vandq_u8(t, has_t);

        // Compose `S_BASE + 588 * L + 28 * V + T` in 16-bit lanes using `vmlaq_n_u16` FMA.
        let compose = |l16: uint16x8_t, v16: uint16x8_t, t16: uint16x8_t| {
            let cp = vmlaq_n_u16(
                vmlaq_n_u16(vaddq_u16(vdupq_n_u16(S_BASE as u16), t16), l16, N_COUNT as u16),
                v16,
                T_COUNT as u16,
            );
            let c3f16 = vdupq_n_u16(0x3F);
            (
                vmovn_u16(vshrq_n_u16::<12>(cp)),
                vmovn_u16(vandq_u16(vshrq_n_u16::<6>(cp), c3f16)),
                vmovn_u16(vandq_u16(cp, c3f16)),
            )
        };
        let (e0l, e1l, e2l) = compose(
            vmovl_u8(vget_low_u8(l)),
            vmovl_u8(vget_low_u8(v)),
            vmovl_u8(vget_low_u8(t)),
        );
        let (e0h, e1h, e2h) = compose(vmovl_high_u8(l), vmovl_high_u8(v), vmovl_high_u8(t));
        let e0 = vorrq_u8(vcombine_u8(e0l, e0h), b(0xE0));
        let e1 = vandq_u8(vorrq_u8(vcombine_u8(e1l, e1h), b(0x80)), valid_l);
        let e2 = vandq_u8(vorrq_u8(vcombine_u8(e2l, e2h), b(0x80)), valid_l);
        let out = vbslq_u8(valid_l, e0, b0);

        let copyable = vceqq_u8(hot_lead_vec(b0, c0, hot_tbl), b(0));
        (
            movemask_16(copyable),
            movemask_16(valid_l),
            movemask_16(has_t),
            out,
            e1,
            e2,
        )
    }
}

/// Fixed-stride NEON Hangul `NFD -> NFC/NFKC` streaming kernel (24 B stride over a 32 B window).
pub(crate) fn stream_hangul_nfc_neon<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let start_i = *idx;
    let mut i = start_i;
    if i < 8 {
        return;
    }
    let hot_tbl = load_hot_tbl::<false, COMPAT>();
    let c0 = b(0xC0);
    let zero = b(0);
    let mut d = dst.dst;

    while i + 32 <= len {
        if (dst.end as usize - d as usize) < 32 {
            dst.dst = d;
            dst.grow(32);
            d = dst.dst;
        }
        // SAFETY: `8 <= i` and `i + 32 <= len`, so half `a` reads `[i - 8..i + 16)` and half `b`
        // reads `[i + 8..i + 32)` (including `+8` lookahead), all strictly within `bytes`.
        let (ca, la, ta, oa, e1a, e2a) = unsafe { hangul_nfc_half(ptr.add(i - 8), c0, hot_tbl) };
        let (cb, lb, tb, ob, e1b, e2b) = unsafe { hangul_nfc_half(ptr.add(i + 8), c0, hot_tbl) };
        let copyable = ca as u32 | ((cb as u32) << 16);
        let valid_l = la as u32 | ((lb as u32) << 16);
        let has_t = ta as u32 | ((tb as u32) << 16);

        let (oa, ob) = unsafe {
            let e1a_u = vextq_u8::<15>(zero, e1a);
            let e1b_u = vextq_u8::<15>(e1a, e1b);
            let e2a_u = vextq_u8::<14>(zero, e2a);
            let e2b_u = vextq_u8::<14>(e2a, e2b);
            let m1a = vcltq_s8(vreinterpretq_s8_u8(e1a_u), vdupq_n_s8(0));
            let m1b = vcltq_s8(vreinterpretq_s8_u8(e1b_u), vdupq_n_s8(0));
            let m2a = vcltq_s8(vreinterpretq_s8_u8(e2a_u), vdupq_n_s8(0));
            let m2b = vcltq_s8(vreinterpretq_s8_u8(e2b_u), vdupq_n_s8(0));
            (
                vbslq_u8(m2a, e2a_u, vbslq_u8(m1a, e1a_u, oa)),
                vbslq_u8(m2b, e2b_u, vbslq_u8(m1b, e1b_u, ob)),
            )
        };

        let l_bytes = valid_l.wrapping_mul(7);
        let syl_bytes = valid_l.wrapping_mul(0x3F) | has_t.wrapping_mul(0x1C0);
        let bad = !(copyable | syl_bytes) & NFC_OWN;
        let own = if bad == 0 {
            NFC_OWN
        } else {
            NFC_OWN & ((1u32 << bad.trailing_zeros()) - 1)
        };
        let keep = ((copyable & !syl_bytes) | l_bytes) & own;

        let mut emit = |x: uint8x16_t, half: usize, g: u32| {
            let m = ((keep >> (8 * g)) & 0xFF) as usize;
            // SAFETY: `m < 256`; 32 B of room cover 3 groups of at most 8 B plus one 8 B store.
            unsafe {
                let sh = vld1_u8(HANGUL_NFC_PACK8[half][m].as_ptr());
                vst1_u8(d, vqtbl1_u8(x, sh));
                d = d.add(*HANGUL_NFC_PACK8_LEN.get_unchecked(m) as usize);
            }
        };
        emit(oa, 1, 1);
        emit(ob, 0, 2);
        emit(ob, 1, 3);

        if bad != 0 {
            i += bad.trailing_zeros() as usize - 8;
            break;
        }
        i += NFC_STRIDE;
    }

    (i, d) = unsafe { hangul_nfc_exit_retract(bytes, start_i, i, d) };
    dst.dst = d;
    *idx = i;
}

// ---------------------------------------------------------------- Stage-2 16 B vector filters

#[derive(Copy, Clone)]
struct Stage2Hit16 {
    raw: u16,
    long: u16,
    v0: uint8x16_t,
    v1: uint8x16_t,
    v2: uint8x16_t,
}

impl Stage2Hit16 {
    #[inline(always)]
    fn empty(v0: uint8x16_t) -> Self {
        Self {
            raw: 0,
            long: 0,
            v0,
            v1: v0,
            v2: v0,
        }
    }
}

#[inline(always)]
fn calm_emoji_e2_ef_f0<const COMPAT: bool>(v0: uint8x16_t, v1: uint8x16_t, v2: uint8x16_t) -> uint8x16_t {
    unsafe {
        let f0_9f = vandq_u8(vceqq_u8(v0, b(0xF0)), vceqq_u8(v1, b(0x9F)));
        let f0_ok = if COMPAT {
            let bad = vorrq_u8(in_range_u8(v2, 0x84, 5), vceqq_u8(v2, b(0xAF)));
            vbicq_u8(f0_9f, bad)
        } else {
            f0_9f
        };
        let ef_ok = if COMPAT {
            vandq_u8(
                vceqq_u8(v0, b(0xEF)),
                vorrq_u8(
                    vcltq_u8(v1, b(0xA4)),
                    vandq_u8(vceqq_u8(v1, b(0xB8)), vcltq_u8(v2, b(0x90))),
                ),
            )
        } else {
            vandq_u8(vceqq_u8(v0, b(0xEF)), vcgeq_u8(v1, b(0xB9)))
        };
        let e2_80 = vandq_u8(vceqq_u8(v0, b(0xE2)), vceqq_u8(v1, b(0x80)));
        let e2_ok = if COMPAT {
            let safe = vorrq_u8(
                in_range_u8(v2, 0x8B, 5),
                vorrq_u8(in_range_u8(v2, 0x92, 4), in_range_u8(v2, 0x98, 11)),
            );
            vandq_u8(e2_80, safe)
        } else {
            vandq_u8(e2_80, out_range_u8(v2, 0x80, 1))
        };
        vorrq_u8(vorrq_u8(f0_ok, ef_ok), e2_ok)
    }
}

#[inline(always)]
fn calm_ar_nfc<const COMPAT: bool>(v0: uint8x16_t, v1: uint8x16_t) -> uint8x16_t {
    unsafe {
        let d8_ok = vandq_u8(vceqq_u8(v0, b(0xD8)), out_range_u8(v1, 0x90, 10));
        let d9_v1 = if COMPAT {
            vorrq_u8(vcltq_u8(v1, b(0x8B)), in_range_u8(v1, 0xA0, 15))
        } else {
            vorrq_u8(out_range_u8(v1, 0x8B, 37), in_range_u8(v1, 0xA0, 15))
        };
        vorrq_u8(d8_ok, vandq_u8(vceqq_u8(v0, b(0xD9)), d9_v1))
    }
}

#[inline(always)]
fn calm_e3_nfc<const COMPAT: bool>(e3_lead: uint8x16_t, v1: uint8x16_t, v2: uint8x16_t) -> uint8x16_t {
    unsafe {
        if COMPAT {
            let p80 = vandq_u8(vceqq_u8(v1, b(0x80)), in_range_u8(v2, 0x81, 0x28));
            let p81 = vceqq_u8(v1, b(0x81));
            let p82 = vandq_u8(vceqq_u8(v1, b(0x82)), out_range_u8(v2, 0x99, 6));
            let p83 = vbicq_u8(vceqq_u8(v1, b(0x83)), vceqq_u8(v2, b(0xBF)));
            let p90 = vcgeq_u8(v1, b(0x90));
            vandq_u8(e3_lead, vorrq_u8(vorrq_u8(p80, p81), vorrq_u8(vorrq_u8(p82, p83), p90)))
        } else {
            let bad80 = vandq_u8(vceqq_u8(v1, b(0x80)), in_range_u8(v2, 0xAA, 5));
            let bad82 = vandq_u8(vceqq_u8(v1, b(0x82)), in_range_u8(v2, 0x99, 1));
            vbicq_u8(e3_lead, vorrq_u8(bad80, bad82))
        }
    }
}

#[inline(always)]
fn calm_c4_c5_nfkc(v0: uint8x16_t, v1: uint8x16_t) -> uint8x16_t {
    unsafe {
        let c2 = vandq_u8(
            vceqq_u8(v0, b(0xC2)),
            vorrq_u8(
                vcltq_u8(v1, b(0xA0)),
                vorrq_u8(vceqq_u8(v1, b(0xAB)), vceqq_u8(v1, b(0xBB))),
            ),
        );
        let c4 = vandq_u8(vceqq_u8(v0, b(0xC4)), vcltq_u8(v1, b(0xB2)));
        let c5_bad = vorrq_u8(
            vceqq_u8(v1, b(0x80)),
            vorrq_u8(vceqq_u8(v1, b(0x89)), vceqq_u8(v1, b(0xBF))),
        );
        let c5 = vbicq_u8(vceqq_u8(v0, b(0xC5)), c5_bad);
        vorrq_u8(c2, vorrq_u8(c4, c5))
    }
}

#[inline(always)]
fn stage2_nfc_16<const COMPAT: bool>(v0: uint8x16_t, p: *const u8, hot_mask: u16) -> Stage2Hit16 {
    unsafe {
        let v1 = vld(p.add(1));
        let long = movemask_16(vcgeq_u8(v0, b(0xE0))) & hot_mask;
        let mut calm_mask = 0u16;

        if (hot_mask & !long) != 0 {
            let mut c2 = calm_ar_nfc::<COMPAT>(v0, v1);
            if COMPAT {
                c2 = vorrq_u8(c2, calm_c4_c5_nfkc(v0, v1));
            }
            calm_mask |= movemask_16(c2);
            if long == 0 {
                return Stage2Hit16 {
                    raw: hot_mask & !calm_mask,
                    long: 0,
                    v0,
                    v1,
                    v2: v0,
                };
            }
        }

        // Hangul `EA B0..BF` needs only `v1`.
        let ea_lead = vceqq_u8(v0, b(0xEA));
        let ea_mask = movemask_16(ea_lead) & long;
        if ea_mask != 0 {
            let ea_ok = vandq_u8(ea_lead, vcgeq_u8(v1, b(0xB0)));
            calm_mask |= movemask_16(ea_ok);
            if ea_mask == long {
                return Stage2Hit16 {
                    raw: hot_mask & !calm_mask,
                    long,
                    v0,
                    v1,
                    v2: v0,
                };
            }
        }

        let v2 = vld(p.add(2));

        // Fast Indic / Thai (`E0`) branch.
        let e0_lead = vceqq_u8(v0, b(0xE0));
        let e0_mask = movemask_16(e0_lead) & long;
        let mut c3 = b(0);
        if e0_mask != 0 {
            let hi_a4 = vbicq_u8(vceqq_u8(v1, b(0xA4)), vceqq_u8(v2, b(0xBC)));
            let hi_a5 = vbicq_u8(
                vceqq_u8(v1, b(0xA5)),
                vorrq_u8(vceqq_u8(v2, b(0x8D)), in_range_u8(v2, 0x91, 14)),
            );
            let ta_ae = vbicq_u8(vceqq_u8(v1, b(0xAE)), vceqq_u8(v2, b(0xBE)));
            let ta_af = vbicq_u8(
                vceqq_u8(v1, b(0xAF)),
                vorrq_u8(vceqq_u8(v2, b(0x8D)), vceqq_u8(v2, b(0x97))),
            );
            let th_b8_bad = if COMPAT {
                vorrq_u8(in_range_u8(v2, 0xB8, 2), vceqq_u8(v2, b(0xB3)))
            } else {
                in_range_u8(v2, 0xB8, 2)
            };
            let th_b8 = vbicq_u8(vceqq_u8(v1, b(0xB8)), th_b8_bad);
            let th_b9 = vbicq_u8(vceqq_u8(v1, b(0xB9)), in_range_u8(v2, 0x88, 3));
            c3 = vandq_u8(
                e0_lead,
                vorrq_u8(
                    vorrq_u8(hi_a4, hi_a5),
                    vorrq_u8(vorrq_u8(ta_ae, ta_af), vorrq_u8(th_b8, th_b9)),
                ),
            );
            if (e0_mask | ea_mask) == long {
                calm_mask |= movemask_16(c3);
                return Stage2Hit16 {
                    raw: hot_mask & !calm_mask,
                    long,
                    v0,
                    v1,
                    v2,
                };
            }
        }

        let e3_lead = vceqq_u8(v0, b(0xE3));
        let e3_ok = if (movemask_16(e3_lead) & long) != 0 {
            calm_e3_nfc::<COMPAT>(e3_lead, v1, v2)
        } else {
            b(0)
        };
        c3 = vorrq_u8(c3, vorrq_u8(calm_emoji_e2_ef_f0::<COMPAT>(v0, v1, v2), e3_ok));
        calm_mask |= movemask_16(c3);
        Stage2Hit16 {
            raw: hot_mask & !calm_mask,
            long,
            v0,
            v1,
            v2,
        }
    }
}

#[inline(always)]
fn calm_e3_nfd<const COMPAT: bool>(e3_lead: uint8x16_t, v1: uint8x16_t, v2: uint8x16_t) -> uint8x16_t {
    unsafe {
        let p80 = vandq_u8(
            vceqq_u8(v1, b(0x80)),
            if COMPAT {
                in_range_u8(v2, 0x81, 0x28)
            } else {
                in_range_u8(v2, 0x80, 0x29)
            },
        );
        let is_81 = vceqq_u8(v1, b(0x81));
        let is_82 = vceqq_u8(v1, b(0x82));
        let is_83 = vceqq_u8(v1, b(0x83));
        let is_kana_64 = vorrq_u8(
            is_81,
            vorrq_u8(
                vandq_u8(is_82, vcgeq_u8(v2, b(0xA0))),
                vandq_u8(is_83, vcltq_u8(v2, b(0xA0))),
            ),
        );
        // `h = (v2 & 0x3F) ^ ((v1 & 2) << 4)` aligns Hiragana & Katakana voiced pairs identically.
        let h = veorq_u8(vandq_u8(v2, b(0x3F)), vshlq_n_u8::<4>(vandq_u8(v1, b(2))));
        let odd = vtstq_u8(h, b(1));
        let h_calm = vorrq_u8(
            vorrq_u8(
                vcltq_u8(h, b(0x0C)),
                vorrq_u8(vandq_u8(in_range_u8(h, 0x0C, 0x16), odd), vceqq_u8(h, b(0x23))),
            ),
            vorrq_u8(
                vbicq_u8(in_range_u8(h, 0x24, 5), odd),
                vorrq_u8(in_range_u8(h, 0x2A, 5), vcgeq_u8(h, b(0x3E))),
            ),
        );
        let p82_tail = vandq_u8(is_82, vbicq_u8(in_range_u8(v2, 0x80, 0x18), vceqq_u8(v2, b(0x94))));
        let p83_bad = vorrq_u8(vceqq_u8(v2, b(0xB4)), in_range_u8(v2, 0xB7, 3));
        let p83_tail = vandq_u8(is_83, vbicq_u8(in_range_u8(v2, 0xA0, 0x1D), p83_bad));
        vandq_u8(
            e3_lead,
            vorrq_u8(
                vorrq_u8(p80, vandq_u8(is_kana_64, h_calm)),
                vorrq_u8(p82_tail, p83_tail),
            ),
        )
    }
}

#[inline(always)]
fn stage2_nfd_16<const COMPAT: bool>(v0: uint8x16_t, p: *const u8, hot_mask: u16) -> Stage2Hit16 {
    unsafe {
        let v1 = vld(p.add(1));
        let long = movemask_16(vcgeq_u8(v0, b(0xE0))) & hot_mask;
        let mut calm_mask = 0u16;

        if (hot_mask & !long) != 0 {
            let d0_ok = vandq_u8(
                vceqq_u8(v0, b(0xD0)),
                vbicq_u8(vcgeq_u8(v1, b(0x90)), vceqq_u8(vandq_u8(v1, b(0xDF)), b(0x99))),
            );
            let d1_ok = vandq_u8(vceqq_u8(v0, b(0xD1)), vcltq_u8(v1, b(0x90)));
            let d8_ok = vandq_u8(vceqq_u8(v0, b(0xD8)), vcgeq_u8(v1, b(0xA7)));
            let d9_ok = vandq_u8(vceqq_u8(v0, b(0xD9)), vcltq_u8(v1, b(0x8B)));
            let mut c2 = vorrq_u8(vorrq_u8(d0_ok, d1_ok), vorrq_u8(d8_ok, d9_ok));
            if COMPAT {
                let c2_ok = vandq_u8(
                    vceqq_u8(v0, b(0xC2)),
                    vorrq_u8(
                        vcltq_u8(v1, b(0xA0)),
                        vorrq_u8(vceqq_u8(v1, b(0xAB)), vceqq_u8(v1, b(0xBB))),
                    ),
                );
                c2 = vorrq_u8(c2, c2_ok);
            }
            calm_mask |= movemask_16(c2);
            if long == 0 {
                return Stage2Hit16 {
                    raw: hot_mask & !calm_mask,
                    long: 0,
                    v0,
                    v1,
                    v2: v0,
                };
            }
        }

        let v2 = vld(p.add(2));

        let e0_lead = vceqq_u8(v0, b(0xE0));
        let e0_mask = movemask_16(e0_lead) & long;
        let mut c3 = b(0);
        if e0_mask != 0 {
            let hi_a4_bad = vorrq_u8(
                vorrq_u8(vceqq_u8(v2, b(0xA9)), vceqq_u8(v2, b(0xB1))),
                vorrq_u8(vceqq_u8(v2, b(0xB4)), vceqq_u8(v2, b(0xBC))),
            );
            let hi_a4 = vbicq_u8(vceqq_u8(v1, b(0xA4)), hi_a4_bad);
            let hi_a5 = vbicq_u8(
                vceqq_u8(v1, b(0xA5)),
                vorrq_u8(vceqq_u8(v2, b(0x8D)), in_range_u8(v2, 0x91, 14)),
            );
            let ta_ae = vbicq_u8(vceqq_u8(v1, b(0xAE)), vceqq_u8(v2, b(0x94)));
            let ta_af = vbicq_u8(vceqq_u8(v1, b(0xAF)), in_range_u8(v2, 0x8A, 3));
            let th_b8_bad = if COMPAT {
                vorrq_u8(in_range_u8(v2, 0xB8, 2), vceqq_u8(v2, b(0xB3)))
            } else {
                in_range_u8(v2, 0xB8, 2)
            };
            let th_b8 = vbicq_u8(vceqq_u8(v1, b(0xB8)), th_b8_bad);
            let th_b9 = vbicq_u8(vceqq_u8(v1, b(0xB9)), in_range_u8(v2, 0x88, 3));
            c3 = vandq_u8(
                e0_lead,
                vorrq_u8(
                    vorrq_u8(hi_a4, hi_a5),
                    vorrq_u8(vorrq_u8(ta_ae, ta_af), vorrq_u8(th_b8, th_b9)),
                ),
            );
            if e0_mask == long {
                calm_mask |= movemask_16(c3);
                return Stage2Hit16 {
                    raw: hot_mask & !calm_mask,
                    long,
                    v0,
                    v1,
                    v2,
                };
            }
        }

        // Hangul Jamo `E1 84..87` (`U+1100..11FF`) are 100% NFD/NFKD-calm.
        c3 = vorrq_u8(c3, vandq_u8(vceqq_u8(v0, b(0xE1)), in_range_u8(v1, 0x84, 3)));
        let e3_lead = vceqq_u8(v0, b(0xE3));
        let e3_ok = if (movemask_16(e3_lead) & long) != 0 {
            calm_e3_nfd::<COMPAT>(e3_lead, v1, v2)
        } else {
            b(0)
        };
        c3 = vorrq_u8(c3, vorrq_u8(calm_emoji_e2_ef_f0::<COMPAT>(v0, v1, v2), e3_ok));
        calm_mask |= movemask_16(c3);
        Stage2Hit16 {
            raw: hot_mask & !calm_mask,
            long,
            v0,
            v1,
            v2,
        }
    }
}

#[inline(always)]
fn filter_safe_e0_hits_neon(ptr: *const u8, base: usize, h: &Stage2Hit16, prev_raw: u16, next_raw: u16) -> u16 {
    let hit = h.raw;
    if base < 3 {
        return hit;
    }
    unsafe {
        let e0_hit = hit & movemask_16(vceqq_u8(h.v0, b(0xE0)));
        if e0_hit == 0 {
            return hit;
        }
        let p = ptr.add(base);
        let pm3 = vld(p.sub(3));
        let pm2 = vld(p.sub(2));
        let pm1 = vld(p.sub(1));

        let prev_adj = (hit << 2) | (hit << 3) | (hit << 4) | (prev_raw >> 14) | (prev_raw >> 13) | (prev_raw >> 12);
        let next_adj = (hit >> 3) | (next_raw << 13);
        let start_ok = e0_hit & !prev_adj;
        let iso = start_ok & !next_adj;

        let prev_ascii = start_ok & !msb_mask_16(pm1);
        let prev_e0 = start_ok & movemask_16(vceqq_u8(pm3, b(0xE0)));
        let mut rem_e0 = e0_hit;

        // 1. Tamil `0BCD` & `0BBE` after inert `E0 AE 95..=BD` or ASCII.
        let ta_mark = iso
            & movemask_16(vorrq_u8(
                vandq_u8(vceqq_u8(h.v1, b(0xAF)), vceqq_u8(h.v2, b(0x8D))),
                vandq_u8(vceqq_u8(h.v1, b(0xAE)), vceqq_u8(h.v2, b(0xBE))),
            ));
        if ta_mark != 0 {
            let prev_ta =
                prev_e0 & ta_mark & movemask_16(vandq_u8(vceqq_u8(pm2, b(0xAE)), in_range_u8(pm1, 0x95, 0xBD - 0x95)));
            rem_e0 &= !(ta_mark & (prev_ascii | prev_ta));
            if rem_e0 == 0 {
                return hit & !e0_hit;
            }
        }

        // 2. Devanagari virama `094D` & nukta `093C`.
        let hi_v = iso & rem_e0 & movemask_16(vandq_u8(vceqq_u8(h.v1, b(0xA5)), vceqq_u8(h.v2, b(0x8D))));
        let hi_n = iso & rem_e0 & movemask_16(vandq_u8(vceqq_u8(h.v1, b(0xA4)), vceqq_u8(h.v2, b(0xBC))));
        let hi_any = hi_v | hi_n;
        if hi_any != 0 {
            let pa4 = prev_e0 & hi_any & movemask_16(vceqq_u8(pm2, b(0xA4)));
            let bad_d = vorrq_u8(
                vorrq_u8(vceqq_u8(pm1, b(0xA9)), vceqq_u8(pm1, b(0xB1))),
                vorrq_u8(vceqq_u8(pm1, b(0xB4)), vceqq_u8(pm1, b(0xBC))),
            );
            let bad_d_m = pa4 & movemask_16(bad_d);
            let ok_v = hi_v & (prev_ascii | (pa4 & !bad_d_m));
            let ok_n = if hi_n != 0 {
                let bad_c = vorrq_u8(
                    vceqq_u8(pm1, b(0xA8)),
                    vorrq_u8(vceqq_u8(pm1, b(0xB0)), vceqq_u8(pm1, b(0xB3))),
                );
                let bad_c_m = bad_d_m | (pa4 & movemask_16(bad_c));
                hi_n & (prev_ascii | (pa4 & !bad_c_m))
            } else {
                0
            };
            rem_e0 &= !(ok_v | ok_n);
            if rem_e0 == 0 {
                return hit & !e0_hit;
            }
        }

        // 3. Thai marks `0E38..0E3A` and `0E48..0E4B` (isolated and 2-mark clusters).
        let th_lo = rem_e0 & movemask_16(vandq_u8(vceqq_u8(h.v1, b(0xB8)), in_range_u8(h.v2, 0xB8, 2)));
        let th_hi = rem_e0 & movemask_16(vandq_u8(vceqq_u8(h.v1, b(0xB9)), in_range_u8(h.v2, 0x88, 3)));
        if (th_lo | th_hi) != 0 {
            let prev_th = prev_ascii | (prev_e0 & movemask_16(vceqq_u8(vandq_u8(pm2, b(0xFE)), b(0xB8))));
            let mut ok_th = (th_lo | th_hi) & iso & prev_th;
            let pair = th_lo & start_ok & prev_th & (th_hi >> 3) & !(hit >> 6) & 0x03FFu16;
            ok_th |= pair | (pair << 3);
            rem_e0 &= !ok_th;
        }

        (hit & !e0_hit) | rem_e0
    }
}

#[inline(always)]
fn filter_safe_nfd_marks_neon(ptr: *const u8, base: usize, h: &Stage2Hit16, prev_raw: u16, next_raw: u16) -> u16 {
    let hit = h.raw;
    unsafe {
        let cc_mark = hit & movemask_16(vceqq_u8(h.v0, b(0xCC)));
        let mut pure_mark = cc_mark;
        let mut th_lo = 0u16;
        let mut th_hi = 0u16;

        if (hit & h.long) != 0 {
            let e3_m = hit
                & movemask_16(vandq_u8(
                    vandq_u8(vceqq_u8(h.v0, b(0xE3)), vceqq_u8(h.v1, b(0x82))),
                    in_range_u8(h.v2, 0x99, 1),
                ));
            pure_mark |= e3_m;

            let e0_hit = hit & movemask_16(vceqq_u8(h.v0, b(0xE0)));
            if e0_hit != 0 {
                let ind = vorrq_u8(
                    vandq_u8(
                        vorrq_u8(vceqq_u8(h.v1, b(0xA5)), vceqq_u8(h.v1, b(0xAF))),
                        vceqq_u8(h.v2, b(0x8D)),
                    ),
                    vandq_u8(vceqq_u8(h.v1, b(0xA4)), vceqq_u8(h.v2, b(0xBC))),
                );
                th_lo = e0_hit & movemask_16(vandq_u8(vceqq_u8(h.v1, b(0xB8)), in_range_u8(h.v2, 0xB8, 2)));
                th_hi = e0_hit & movemask_16(vandq_u8(vceqq_u8(h.v1, b(0xB9)), in_range_u8(h.v2, 0x88, 3)));
                pure_mark |= (e0_hit & movemask_16(ind)) | th_lo | th_hi;
            }
        }

        if pure_mark == 0 {
            return hit;
        }

        let mut prev_adj =
            (hit << 2) | (hit << 3) | (hit << 4) | (prev_raw >> 14) | (prev_raw >> 13) | (prev_raw >> 12);
        if base >= 1 {
            let pm1 = vld(ptr.add(base - 1));
            let prev_ascii = pure_mark & !msb_mask_16(pm1);
            prev_adj &= !prev_ascii;
        }
        let next_adj_3 = (hit >> 3) | (next_raw << 13);
        let next_adj_2 = (hit >> 2) | (next_raw << 14);
        let next_adj = (next_adj_3 & h.long) | (next_adj_2 & !h.long);
        let start_ok = pure_mark & !prev_adj;
        let mut safe = start_ok & !next_adj;

        if (th_lo & th_hi.wrapping_shr(3)) != 0 {
            let pair = th_lo & start_ok & (th_hi >> 3) & !(hit >> 6) & 0x03FFu16;
            safe |= pair | (pair << 3);
        }

        hit & !safe
    }
}

#[inline(always)]
fn stage2_eval_16<const NFD: bool, const COMPAT: bool>(v0: uint8x16_t, p: *const u8, hot_mask: u16) -> Stage2Hit16 {
    if NFD {
        stage2_nfd_16::<COMPAT>(v0, p, hot_mask)
    } else {
        stage2_nfc_16::<COMPAT>(v0, p, hot_mask)
    }
}

#[inline(always)]
fn stage2_filter_16<const NFD: bool>(
    ptr: *const u8,
    base: usize,
    h: &Stage2Hit16,
    prev_raw: u16,
    next_raw: u16,
) -> u16 {
    if NFD {
        filter_safe_nfd_marks_neon(ptr, base, h, prev_raw, next_raw)
    } else {
        filter_safe_e0_hits_neon(ptr, base, h, prev_raw, next_raw)
    }
}

// ---------------------------------------------------------------- Sticky 32 B/iter loops

#[inline(always)]
fn scan_sticky_pair(
    ptr: *const u8,
    b_pos: &mut usize,
    limit: usize,
    prev_raw: &mut u16,
    mut bad_chunk: impl FnMut(*const u8, uint8x16_t) -> uint8x16_t,
) {
    unsafe {
        while *b_pos + 16 <= limit {
            let p0 = ptr.add(*b_pos);
            let p1 = ptr.add(*b_pos + 16);
            let a0 = vld(p0);
            let a1 = vld(p1);
            let b0 = bad_chunk(p0, a0);
            let b1 = bad_chunk(p1, a1);
            if !is_zero(vorrq_u8(b0, b1)) {
                if is_zero(b0) {
                    *prev_raw = 0;
                    *b_pos += 16;
                }
                break;
            }
            *prev_raw = 0;
            *b_pos += 32;
            if is_ascii(vorrq_u8(a0, a1)) {
                break;
            }
        }
    }
}

#[inline(always)]
fn scan_sticky_32<const NFD: bool, const COMPAT: bool>(
    ptr: *const u8,
    b_pos: &mut usize,
    limit: usize,
    prev_raw: &mut u16,
    lead: u8,
) -> bool {
    let start = *b_pos;
    let c0 = b(0xC0);
    unsafe {
        if NFD {
            if lead == 0xE1 {
                scan_sticky_pair(ptr, b_pos, limit, prev_raw, |p, v0| {
                    let v1 = vld(p.add(1));
                    let ok = vorrq_u8(
                        vandq_u8(vceqq_u8(v0, b(0xE1)), in_range_u8(v1, 0x84, 3)),
                        in_range_u8(v0, 0xE4, 5),
                    );
                    vbicq_u8(vcgeq_u8(v0, c0), ok)
                });
            }
            return *b_pos > start;
        }
        match lead {
            0xEA => scan_sticky_pair(ptr, b_pos, limit, prev_raw, |p, v0| {
                let v1 = vld(p.add(1));
                vorrq_u8(
                    vbicq_u8(vcgeq_u8(v0, c0), in_range_u8(v0, 0xE4, 9)),
                    vbicq_u8(vceqq_u8(v0, b(0xEA)), vcgeq_u8(v1, b(0xB0))),
                )
            }),
            0xD8 | 0xD9 => scan_sticky_pair(ptr, b_pos, limit, prev_raw, |p, v0| {
                let v1 = vld(p.add(1));
                vbicq_u8(vcgeq_u8(v0, c0), calm_ar_nfc::<COMPAT>(v0, v1))
            }),
            0xE3 => scan_sticky_pair(ptr, b_pos, limit, prev_raw, |p, v0| {
                let v1 = vld(p.add(1));
                let v2 = vld(p.add(2));
                let ok = if COMPAT {
                    vorrq_u8(
                        in_range_u8(v0, 0xE4, 5),
                        calm_e3_nfc::<true>(vceqq_u8(v0, b(0xE3)), v1, v2),
                    )
                } else {
                    let e3_bad = vandq_u8(
                        vceqq_u8(v0, b(0xE3)),
                        vorrq_u8(
                            vandq_u8(vceqq_u8(v1, b(0x80)), in_range_u8(v2, 0xAA, 5)),
                            vandq_u8(vceqq_u8(v1, b(0x82)), in_range_u8(v2, 0x99, 1)),
                        ),
                    );
                    let ef_ok = vandq_u8(vceqq_u8(v0, b(0xEF)), vcgeq_u8(v1, b(0xB9)));
                    vbicq_u8(vorrq_u8(in_range_u8(v0, 0xE3, 6), ef_ok), e3_bad)
                };
                vbicq_u8(vcgeq_u8(v0, c0), ok)
            }),
            0xC4 | 0xC5 if COMPAT => scan_sticky_pair(ptr, b_pos, limit, prev_raw, |p, v0| {
                let v1 = vld(p.add(1));
                let ok = vorrq_u8(vceqq_u8(v0, b(0xC3)), calm_c4_c5_nfkc(v0, v1));
                vbicq_u8(vcgeq_u8(v0, c0), ok)
            }),
            _ => {}
        }
    }
    *b_pos > start
}

// ---------------------------------------------------------------- Main scanner + short path

#[inline(always)]
fn find_next_hit<const NFD: bool, const COMPAT: bool>(bytes: &[u8], base: &mut usize, limit: usize) -> u16 {
    let hot_tbl = load_hot_tbl::<NFD, COMPAT>();
    let c0 = b(0xC0);
    let ptr = bytes.as_ptr();
    let mut b_pos = *base;
    let mut prev_raw = !0u16;

    unsafe {
        while b_pos <= limit {
            // 1. Sticky 64 B/iter pure ASCII and Stage-1 `vqtbl4q_u8` loops.
            if b_pos + 48 <= limit {
                let v0 = vld(ptr.add(b_pos));
                let v1 = vld(ptr.add(b_pos + 16));
                let v2 = vld(ptr.add(b_pos + 32));
                let v3 = vld(ptr.add(b_pos + 48));
                if is_ascii(vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3))) {
                    prev_raw = 0;
                    b_pos += 64;
                    while b_pos + 48 <= limit {
                        let a0 = vld(ptr.add(b_pos));
                        let a1 = vld(ptr.add(b_pos + 16));
                        let a2 = vld(ptr.add(b_pos + 32));
                        let a3 = vld(ptr.add(b_pos + 48));
                        if !is_ascii(vorrq_u8(vorrq_u8(a0, a1), vorrq_u8(a2, a3))) {
                            break;
                        }
                        b_pos += 64;
                    }
                    continue;
                }
                let h0 = hot_lead_vec(v0, c0, hot_tbl);
                let h1 = hot_lead_vec(v1, c0, hot_tbl);
                let h2 = hot_lead_vec(v2, c0, hot_tbl);
                let h3 = hot_lead_vec(v3, c0, hot_tbl);
                if is_zero(vorrq_u8(vorrq_u8(h0, h1), vorrq_u8(h2, h3))) {
                    prev_raw = 0;
                    b_pos += 64;
                    while b_pos + 48 <= limit {
                        let a0 = vld(ptr.add(b_pos));
                        let a1 = vld(ptr.add(b_pos + 16));
                        let a2 = vld(ptr.add(b_pos + 32));
                        let a3 = vld(ptr.add(b_pos + 48));
                        let ha0 = hot_lead_vec(a0, c0, hot_tbl);
                        let ha1 = hot_lead_vec(a1, c0, hot_tbl);
                        let ha2 = hot_lead_vec(a2, c0, hot_tbl);
                        let ha3 = hot_lead_vec(a3, c0, hot_tbl);
                        if !is_zero(vorrq_u8(vorrq_u8(ha0, ha1), vorrq_u8(ha2, ha3))) {
                            if is_zero(vorrq_u8(ha0, ha1)) {
                                b_pos += 32;
                            }
                            break;
                        }
                        b_pos += 64;
                        if is_ascii(vorrq_u8(vorrq_u8(a0, a1), vorrq_u8(a2, a3))) {
                            break;
                        }
                    }
                    continue;
                }
            }

            if b_pos + 16 <= limit {
                let p0 = ptr.add(b_pos);
                let p1 = ptr.add(b_pos + 16);
                let v0 = vld(p0);
                let v1 = vld(p1);
                let h0 = hot_lead_vec(v0, c0, hot_tbl);
                let h1 = hot_lead_vec(v1, c0, hot_tbl);
                if is_zero(vorrq_u8(h0, h1)) {
                    prev_raw = 0;
                    b_pos += 32;
                    continue;
                }
                let m0 = movemask_16(h0);
                let m1 = movemask_16(h1);
                let first_lead = if m0 != 0 {
                    *ptr.add(b_pos + m0.trailing_zeros() as usize)
                } else {
                    *ptr.add(b_pos + 16 + m1.trailing_zeros() as usize)
                };
                if scan_sticky_32::<NFD, COMPAT>(ptr, &mut b_pos, limit, &mut prev_raw, first_lead) {
                    continue;
                }
                let s0 = if m0 != 0 {
                    stage2_eval_16::<NFD, COMPAT>(v0, p0, m0)
                } else {
                    Stage2Hit16::empty(v0)
                };
                let s1 = if m1 != 0 {
                    stage2_eval_16::<NFD, COMPAT>(v1, p1, m1)
                } else {
                    Stage2Hit16::empty(v1)
                };
                if s0.raw != 0 {
                    let f0 = stage2_filter_16::<NFD>(ptr, b_pos, &s0, prev_raw, s1.raw);
                    if f0 != 0 {
                        *base = b_pos;
                        return f0;
                    }
                }
                if s1.raw != 0 {
                    let f1 = stage2_filter_16::<NFD>(ptr, b_pos + 16, &s1, s0.raw, !0u16);
                    if f1 != 0 {
                        if (f1 & 0x1FFFu16) == 0 && b_pos + 32 <= limit {
                            prev_raw = s0.raw;
                            b_pos += 16;
                        } else {
                            *base = b_pos + 16;
                            return f1;
                        }
                    } else {
                        prev_raw = s1.raw;
                        b_pos += 32;
                    }
                } else {
                    prev_raw = 0;
                    b_pos += 32;
                }
                continue;
            }

            let p = ptr.add(b_pos);
            let v0 = vld(p);
            let m = movemask_16(hot_lead_vec(v0, c0, hot_tbl));
            let hit = if m != 0 {
                let s = stage2_eval_16::<NFD, COMPAT>(v0, p, m);
                if s.raw != 0 {
                    let f = stage2_filter_16::<NFD>(ptr, b_pos, &s, prev_raw, !0u16);
                    if f != 0 {
                        *base = b_pos;
                        return f;
                    }
                }
                s.raw
            } else {
                0
            };
            prev_raw = hit;
            b_pos += 16;
        }
    }
    *base = b_pos;
    0
}

const SHORT_MAX: usize = 64;

#[repr(align(16))]
struct ShortBuf([u8; 96]);

#[inline(always)]
fn short_stage2_64<const NFD: bool, const COMPAT: bool>(tmp: &ShortBuf, len: usize) -> usize {
    let hot_tbl = load_hot_tbl::<NFD, COMPAT>();
    let c0 = b(0xC0);
    let tp = tmp.0.as_ptr();
    let chunks = len.div_ceil(16);
    debug_assert!((1..=4).contains(&chunks));

    unsafe {
        let mut hits = [Stage2Hit16::empty(b(0)); 4];
        for (k, slot) in hits.iter_mut().take(chunks).enumerate() {
            let p = tp.add(4 + k * 16);
            let v = vld(p);
            let m = movemask_16(hot_lead_vec(v, c0, hot_tbl));
            *slot = if m != 0 {
                stage2_eval_16::<NFD, COMPAT>(v, p, m)
            } else {
                Stage2Hit16::empty(v)
            };
        }
        for k in 0..chunks {
            if hits[k].raw == 0 {
                continue;
            }
            let prev_raw = if k > 0 { hits[k - 1].raw } else { 0 };
            let next_raw = if k + 1 < chunks { hits[k + 1].raw } else { 0 };
            let f = stage2_filter_16::<NFD>(tp, 4 + k * 16, &hits[k], prev_raw, next_raw);
            if f != 0 {
                return k * 16 + f.trailing_zeros() as usize;
            }
        }
    }
    len
}

/// Branchless-leaning NEON + 64-bit SWAR scanner for short strings (`0..=64 B`).
/// Returns `bytes.len()` if proven already normalized, or the byte offset of the first Stage-2 hit.
#[inline(always)]
fn short_scan_64<const NFD: bool, const COMPAT: bool>(bytes: &[u8]) -> usize {
    let len = bytes.len();
    debug_assert!(len <= SHORT_MAX);
    if len == 0 {
        return 0;
    }
    let p = bytes.as_ptr();
    unsafe {
        if len >= 32 {
            let v0 = vld(p);
            let v1 = vld(p.add(16));
            let v2 = vld(p.add(len - 32));
            let v3 = vld(p.add(len - 16));
            if is_ascii(vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3))) {
                return len;
            }
            let hot_tbl = load_hot_tbl::<NFD, COMPAT>();
            let c0 = b(0xC0);
            let h = vorrq_u8(
                vorrq_u8(hot_lead_vec(v0, c0, hot_tbl), hot_lead_vec(v1, c0, hot_tbl)),
                vorrq_u8(hot_lead_vec(v2, c0, hot_tbl), hot_lead_vec(v3, c0, hot_tbl)),
            );
            if is_zero(h) {
                return len;
            }
            let mut tmp = ShortBuf([0u8; 96]);
            let dp = tmp.0.as_mut_ptr();
            vst1q_u8(dp.add(4), v0);
            vst1q_u8(dp.add(20), v1);
            vst1q_u8(dp.add(4 + len - 32), v2);
            vst1q_u8(dp.add(4 + len - 16), v3);
            short_stage2_64::<NFD, COMPAT>(&tmp, len)
        } else if len >= 16 {
            let v0 = vld(p);
            let v1 = vld(p.add(len - 16));
            if is_ascii(vorrq_u8(v0, v1)) {
                return len;
            }
            let hot_tbl = load_hot_tbl::<NFD, COMPAT>();
            let c0 = b(0xC0);
            if is_zero(vorrq_u8(hot_lead_vec(v0, c0, hot_tbl), hot_lead_vec(v1, c0, hot_tbl))) {
                return len;
            }
            let mut tmp = ShortBuf([0u8; 96]);
            let dp = tmp.0.as_mut_ptr();
            vst1q_u8(dp.add(4), v0);
            vst1q_u8(dp.add(4 + len - 16), v1);
            short_stage2_64::<NFD, COMPAT>(&tmp, len)
        } else {
            let (w0, w1) = if len >= 8 {
                (portable::read_u64_le(bytes, 0), portable::read_u64_le(bytes, len - 8))
            } else {
                (portable::load_partial_u64(p, len), 0u64)
            };
            if ((w0 | w1) & 0x8080_8080_8080_8080) == 0 {
                return len;
            }
            let h = if NFD {
                portable::hot_stage1_nfd::<COMPAT>(w0) | portable::hot_stage1_nfd::<COMPAT>(w1)
            } else {
                portable::hot_stage1_nfc::<COMPAT>(w0) | portable::hot_stage1_nfc::<COMPAT>(w1)
            };
            if h == 0 {
                return len;
            }
            let mut tmp = ShortBuf([0u8; 96]);
            let dp = tmp.0.as_mut_ptr();
            (dp.add(4) as *mut u64).write_unaligned(w0.to_le());
            if len >= 8 {
                (dp.add(4 + len - 8) as *mut u64).write_unaligned(w1.to_le());
            }
            short_stage2_64::<NFD, COMPAT>(&tmp, len)
        }
    }
}

/// Fast overlapped NEON Stage-0/1 check for the `1..=17 B` tail after the main 16 B loop.
#[inline(always)]
fn tail_is_stage1_calm<const NFD: bool, const COMPAT: bool>(bytes: &[u8], base: usize) -> bool {
    let len = bytes.len();
    let rem = len - base;
    if rem > 17 || len < 18 {
        return false;
    }
    let p = bytes.as_ptr();
    let hot_tbl = load_hot_tbl::<NFD, COMPAT>();
    let c0 = b(0xC0);
    unsafe {
        if rem <= 16 {
            let shift = base - (len - 16);
            let v = vld(p.add(len - 16));
            if (msb_mask_16(v) >> shift) == 0 {
                return true;
            }
            return (movemask_16(hot_lead_vec(v, c0, hot_tbl)) >> shift) == 0;
        }
        // `rem == 17` (`base == len - 17`): two overlapped 16 B loads cover `[base..len)`.
        let v0 = vld(p.add(base));
        let v1 = vld(p.add(len - 16));
        if is_ascii(vorrq_u8(v0, v1)) {
            return true;
        }
        is_zero(vorrq_u8(hot_lead_vec(v0, c0, hot_tbl), hot_lead_vec(v1, c0, hot_tbl)))
    }
}

// ---------------------------------------------------------------- Public entry points

fn nfc_compat_opt<const COMPAT: bool>(text: &str, out: &mut Option<String>) {
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut written = 0usize;

    let limit = len - 18;
    let mut base = 0usize;

    'chunks: loop {
        let mut hit = find_next_hit::<false, COMPAT>(bytes, &mut base, limit);
        if hit == 0 {
            break;
        }

        while hit != 0 {
            let tz = hit.trailing_zeros() as usize;
            let pos = base + tz;
            let (c, next_pos) = decode_utf8(bytes, pos);
            let id = prop_id(c);
            if id <= max_calm {
                hit &= hit - 1;
                continue;
            }
            let next_rel = next_pos - base;
            if next_rel < 16 && ((hit >> next_rel) & 1) == 0 {
                if COMPAT
                    && (prop_meta(id).1 & FLAG_COMPAT_DECOMP) != 0
                    && let Some((off, dlen, first, cf)) = compat_table(c)
                    && (cf & (COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC)) == (COMPAT_LEFT_RESET | COMPAT_ALREADY_NFC)
                {
                    let s = out.get_or_insert_with(|| {
                        let mut s = String::with_capacity(len + 32);
                        s.push_str(&text[..pos]);
                        written = pos;
                        s
                    });
                    let v = unsafe { s.as_mut_vec() };
                    let mut dst = DstBuf::new(v);
                    if written < pos {
                        dst.push_range(bytes, written, pos);
                    }
                    push_compat_seq_dst(&mut dst, off, dlen, first);
                    written = next_pos;
                    hit &= hit - 1;
                    continue;
                }
                match verify_isolated::<COMPAT>(bytes, pos, c, id) {
                    Ok(()) => {
                        hit &= hit - 1;
                        continue;
                    }
                    Err((span_start, known_comp)) => {
                        let new_pos = normalize_dirty_run::<COMPAT, TIER_NEON>(
                            text,
                            span_start,
                            next_pos,
                            known_comp,
                            out,
                            &mut written,
                        );
                        if new_pos >= base + 16 {
                            base = new_pos;
                            continue 'chunks;
                        }
                        hit &= !0u16 << (new_pos - base);
                        continue;
                    }
                }
            }
            let (span_start, span_end, already_norm) = verify_span::<COMPAT>(bytes, pos, c, id, next_pos);
            let new_pos = if !already_norm {
                normalize_dirty_run::<COMPAT, TIER_NEON>(text, span_start, span_end, None, out, &mut written)
            } else {
                span_end
            };
            if new_pos >= base + 16 {
                base = new_pos;
                continue 'chunks;
            }
            hit &= !0u16 << (new_pos - base);
        }
        base += 16;
    }

    if base < len && !tail_is_stage1_calm::<false, COMPAT>(bytes, base) {
        portable::nfc_from::<COMPAT>(text, base, out, &mut written);
    }

    if let Some(s) = out.as_mut() {
        s.push_str(&text[written..]);
    }
}

pub(crate) fn nfc_compat<const COMPAT: bool>(text: &str) -> Cow<'_, str> {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<false, COMPAT>(text.as_bytes());
        if hit == text.len() {
            return Cow::Borrowed(text);
        }
        let mut out: Option<String> = None;
        let mut written = 0usize;
        portable::nfc_from::<COMPAT>(text, hit, &mut out, &mut written);
        return match out {
            None => Cow::Borrowed(text),
            Some(mut s) => {
                s.push_str(&text[written..]);
                Cow::Owned(s)
            }
        };
    }
    let mut out: Option<String> = None;
    nfc_compat_opt::<COMPAT>(text, &mut out);
    match out {
        None => Cow::Borrowed(text),
        Some(s) => Cow::Owned(s),
    }
}

pub(crate) fn nfc_compat_into<const COMPAT: bool>(text: &str, dst: &mut String) {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<false, COMPAT>(text.as_bytes());
        if hit == text.len() {
            dst.push_str(text);
            return;
        }
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        let mut written = 0usize;
        portable::nfc_from::<COMPAT>(text, hit, &mut out, &mut written);
        let mut s = out.unwrap();
        s.push_str(&text[written..]);
        *dst = s;
        return;
    }
    dst.reserve(text.len());
    let mut out = Some(core::mem::take(dst));
    nfc_compat_opt::<COMPAT>(text, &mut out);
    *dst = out.unwrap();
}

pub(crate) fn is_nfc_compat<const COMPAT: bool>(text: &str) -> bool {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<false, COMPAT>(text.as_bytes());
        return hit == text.len() || portable::is_nfc_from::<COMPAT>(text, hit);
    }
    let max_calm = if COMPAT { MAX_NFKC_CALM_ID } else { MAX_NFC_CALM_ID };
    let bytes = text.as_bytes();
    let len = bytes.len();
    let limit = len - 18;
    let mut base = 0usize;

    'chunks: loop {
        let mut hit = find_next_hit::<false, COMPAT>(bytes, &mut base, limit);
        if hit == 0 {
            break;
        }

        while hit != 0 {
            let tz = hit.trailing_zeros() as usize;
            let pos = base + tz;
            let (c, next_pos) = decode_utf8(bytes, pos);
            let id = prop_id(c);
            if id <= max_calm {
                hit &= hit - 1;
                continue;
            }
            let (_, flags) = prop_meta(id);
            if (flags & 3) == QC_NO || (COMPAT && (flags & FLAG_COMPAT_DECOMP) != 0) {
                return false;
            }
            let next_rel = next_pos - base;
            if next_rel < 16 && ((hit >> next_rel) & 1) == 0 {
                match verify_isolated::<COMPAT>(bytes, pos, c, id) {
                    Ok(()) => {
                        hit &= hit - 1;
                        continue;
                    }
                    Err((span_start, known_comp)) => {
                        if known_comp.is_some() || !span_is_nfc_exact::<COMPAT>(bytes, span_start, next_pos) {
                            return false;
                        }
                        hit &= hit - 1;
                        continue;
                    }
                }
            }
            let (span_start, span_end, already_norm) = verify_span::<COMPAT>(bytes, pos, c, id, next_pos);
            if !already_norm && !span_is_nfc_exact::<COMPAT>(bytes, span_start, span_end) {
                return false;
            }
            if span_end >= base + 16 {
                base = span_end;
                continue 'chunks;
            }
            hit &= !0u16 << (span_end - base);
        }
        base += 16;
    }

    if base < len && !tail_is_stage1_calm::<false, COMPAT>(bytes, base) {
        return portable::is_nfc_from::<COMPAT>(text, base);
    }
    true
}

fn nfd_compat_opt<const COMPAT: bool>(text: &str, out: &mut Option<String>) {
    let decomp_mask = if COMPAT {
        FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        FLAG_DECOMP
    };
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut written = 0usize;

    let limit = len - 18;
    let mut base = 0usize;

    'chunks: loop {
        let mut hit = find_next_hit::<true, COMPAT>(bytes, &mut base, limit);
        if hit == 0 {
            break;
        }

        while hit != 0 {
            let tz = hit.trailing_zeros() as usize;
            let pos = base + tz;
            let (c, next_pos) = decode_utf8(bytes, pos);
            let id = prop_id(c);
            let calm = if COMPAT { is_nfkd_calm(id) } else { is_nfd_calm(id) };
            if calm {
                hit &= hit - 1;
                continue;
            }
            let next_rel = next_pos - base;
            if next_rel < 16 && ((hit >> next_rel) & 1) == 0 {
                let (_, flags) = prop_meta(id);
                if (flags & decomp_mask) == 0 {
                    hit &= hit - 1;
                    continue;
                }
                if c.wrapping_sub(0xC0) >= 192 && c.wrapping_sub(S_BASE) >= S_COUNT && c.wrapping_sub(0x3040) >= 0xC0 {
                    let s = out.get_or_insert_with(|| {
                        let mut s = String::with_capacity(len + len / 4 + 32);
                        s.push_str(&text[..pos]);
                        written = pos;
                        s
                    });
                    let v = unsafe { s.as_mut_vec() };
                    let mut dst = DstBuf::new(v);
                    if written < pos {
                        dst.push_range(bytes, written, pos);
                    }
                    push_decomp_cp_dst::<COMPAT>(&mut dst, c);
                    written = next_pos;
                    hit &= hit - 1;
                    continue;
                }
                let new_pos = normalize_nfd_dirty_run::<COMPAT, TIER_NEON>(text, pos, next_pos, out, &mut written);
                if new_pos >= base + 16 {
                    base = new_pos;
                    continue 'chunks;
                }
                hit &= !0u16 << (new_pos - base);
                continue;
            }
            let (span_end, already_norm) = verify_nfd_span::<COMPAT>(bytes, id, next_pos);
            let new_pos = if !already_norm {
                normalize_nfd_dirty_run::<COMPAT, TIER_NEON>(text, pos, span_end, out, &mut written)
            } else {
                span_end
            };
            if new_pos >= base + 16 {
                base = new_pos;
                continue 'chunks;
            }
            hit &= !0u16 << (new_pos - base);
        }
        base += 16;
    }

    if base < len && !tail_is_stage1_calm::<true, COMPAT>(bytes, base) {
        portable::nfd_from::<COMPAT>(text, base, out, &mut written);
    }

    if let Some(s) = out.as_mut() {
        s.push_str(&text[written..]);
    }
}

pub(crate) fn nfd_compat<const COMPAT: bool>(text: &str) -> Cow<'_, str> {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<true, COMPAT>(text.as_bytes());
        if hit == text.len() {
            return Cow::Borrowed(text);
        }
        let mut out: Option<String> = None;
        let mut written = 0usize;
        portable::nfd_from::<COMPAT>(text, hit, &mut out, &mut written);
        return match out {
            None => Cow::Borrowed(text),
            Some(mut s) => {
                s.push_str(&text[written..]);
                Cow::Owned(s)
            }
        };
    }
    let mut out: Option<String> = None;
    nfd_compat_opt::<COMPAT>(text, &mut out);
    match out {
        None => Cow::Borrowed(text),
        Some(s) => Cow::Owned(s),
    }
}

pub(crate) fn nfd_compat_into<const COMPAT: bool>(text: &str, dst: &mut String) {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<true, COMPAT>(text.as_bytes());
        if hit == text.len() {
            dst.push_str(text);
            return;
        }
        dst.reserve(text.len());
        let mut out = Some(core::mem::take(dst));
        let mut written = 0usize;
        portable::nfd_from::<COMPAT>(text, hit, &mut out, &mut written);
        let mut s = out.unwrap();
        s.push_str(&text[written..]);
        *dst = s;
        return;
    }
    dst.reserve(text.len());
    let mut out = Some(core::mem::take(dst));
    nfd_compat_opt::<COMPAT>(text, &mut out);
    *dst = out.unwrap();
}

pub(crate) fn is_nfd_compat<const COMPAT: bool>(text: &str) -> bool {
    if text.len() <= SHORT_MAX {
        let hit = short_scan_64::<true, COMPAT>(text.as_bytes());
        return hit == text.len() || portable::is_nfd_from::<COMPAT>(text, hit);
    }
    let decomp_mask = if COMPAT {
        FLAG_DECOMP | FLAG_COMPAT_DECOMP
    } else {
        FLAG_DECOMP
    };
    let bytes = text.as_bytes();
    let len = bytes.len();
    let limit = len - 18;
    let mut base = 0usize;

    'chunks: loop {
        let mut hit = find_next_hit::<true, COMPAT>(bytes, &mut base, limit);
        if hit == 0 {
            break;
        }

        while hit != 0 {
            let tz = hit.trailing_zeros() as usize;
            let pos = base + tz;
            let (c, next_pos) = decode_utf8(bytes, pos);
            let id = prop_id(c);
            let calm = if COMPAT { is_nfkd_calm(id) } else { is_nfd_calm(id) };
            if calm {
                hit &= hit - 1;
                continue;
            }
            let next_rel = next_pos - base;
            if next_rel < 16 && ((hit >> next_rel) & 1) == 0 {
                let (_, flags) = prop_meta(id);
                if (flags & decomp_mask) != 0 {
                    return false;
                }
                hit &= hit - 1;
                continue;
            }
            let (span_end, already_norm) = verify_nfd_span::<COMPAT>(bytes, id, next_pos);
            if !already_norm {
                return false;
            }
            if span_end >= base + 16 {
                base = span_end;
                continue 'chunks;
            }
            hit &= !0u16 << (span_end - base);
        }
        base += 16;
    }

    if base < len && !tail_is_stage1_calm::<true, COMPAT>(bytes, base) {
        return portable::is_nfd_from::<COMPAT>(text, base);
    }
    true
}
