//! AArch64 NEON Hangul `NFC <-> NFD/NFKD` streaming kernels.

use core::arch::aarch64::*;

use super::*;
use crate::dirty::*;
use crate::tables::*;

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
