//! AArch64 NEON Vietnamese + Latin-1 `NFC <-> NFD/NFKD` streaming kernels.
//!
//! - `stream_viet_nfd_loop`: full-vector 16 B/iter NFD kernel using native `vqtbl3q_u8`/`vqtbl2q_u8`
//!   (preserving 100% lane utilization while keeping all 5 LUTs resident with minimal register pressure)
//!   and a single `movemask_16x2_w` (1 V→GPR `fmov` per 16 B).
//! - `stream_viet_nfc_loop`: hybrid 28 B/iter NEON NFC kernel that validates ASCII, calm bytes, and
//!   1-mark / 2-mark `CC` clusters in ~25 cycles (single `movemask_16x4_w` = 1 `fmov`, zero spills)
//!   and drains only the sparse `CC` cluster starts via `ASCII_MARK_UTF8` / `compose_viet_1m_3b` /
//!   `compose_viet_2m`, avoiding the heavy 2-pipe Neoverse-N2 cost of full-vector 3-reg `tbl` NFC.

use core::arch::aarch64::*;

use super::stream::{
    copy_ascii_64, emit_exp2_16, hot_nibble_16, load_bit_weights, load_hot_nib, movemask_16x2_w, movemask_16x4_w,
    shift_up2_32,
};
use super::{b, in_range_u8, is_ascii, vld};
use crate::dirty::*;
use crate::tables::*;

#[repr(align(16))]
struct Align32([u8; 32]);

/// Case-symmetric 32-entry Latin-1 (`C3 80..BF`) NFD tables indexed by `b1 & 31` (`vqtbl2q_u8`):
/// `C3_NFD_BASE` holds uppercase ASCII base (`A..Z`, or `0` if calm); `C3_NFD_MARK` holds the
/// combining mark byte `0x80..=0xBF` (or `0` if calm). Slot 31 holds `Y + 0x88` for `ÿ` (`C3 BF`);
/// the kernel masks out `ß` (`C3 9F`) as the lone case-asymmetry.
const fn build_c3_nfd() -> (Align32, Align32) {
    let mut base = [0u8; 32];
    let mut mark = [0u8; 32];
    let mut k = 0usize;
    while k < 32 {
        let w = LATIN_NFD_UTF8[32 + k];
        if w > 1 {
            let bytes = w.to_le_bytes();
            assert!(bytes[1] == 0xCC);
            base[k] = bytes[0] & !0x20;
            mark[k] = bytes[2];
        }
        k += 1;
    }
    (Align32(base), Align32(mark))
}

const C3_NFD_BUILT: (Align32, Align32) = build_c3_nfd();
static C3_NFD_BASE: Align32 = C3_NFD_BUILT.0;
static C3_NFD_MARK: Align32 = C3_NFD_BUILT.1;

/// Compact `(vowel_id, mark_slot)` lookup table for all 1-mark Vietnamese 3-byte composites
/// (`U+1EA0..=U+1EF9`): stores `(b1 as u16) | ((b2_upper as u16) << 8)` or `0` if none.
/// Lowercase adds `1` to `b2_upper`.
static VIET_1M_3B_LUT: [[u16; 4]; 6] = {
    const VOWELS: [u8; 6] = *b"AEIOUY";
    const MARKS: [u8; 4] = [0x80, 0x83, 0x89, 0xA3];
    let mut t = [[0u16; 4]; 6];
    let mut v = 0usize;
    while v < 6 {
        let mut m = 0usize;
        while m < 4 {
            let cp = compose_const(VOWELS[v] as u32, 0x0300 | (MARKS[m] & 63) as u32);
            if cp >= 0x1EA0 && cp <= 0x1EF9 {
                let b1 = (0x80 | ((cp >> 6) & 63)) as u16;
                let b2 = (0x80 | (cp & 63)) as u16;
                t[v][m] = b1 | (b2 << 8);
            }
            m += 1;
        }
        v += 1;
    }
    t
};

/// Fast table-driven 1-mark Vietnamese 3-byte composition (`[a, CC, m] -> [E1, b1, b2]`).
#[inline(always)]
const fn compose_viet_1m_3b(a: u8, m: u8) -> Option<(u8, u8)> {
    let v = match a & !0x20 {
        b'A' => 0,
        b'E' => 1,
        b'I' => 2,
        b'O' => 3,
        b'U' => 4,
        b'Y' => 5,
        _ => return None,
    };
    let slot = match m {
        0x80 => 0,
        0x83 => 1,
        0x89 => 2,
        0xA3 => 3,
        _ => return None,
    };
    let w = VIET_1M_3B_LUT[v][slot];
    if w == 0 {
        return None;
    }
    let lower = (a >> 5) & 1;
    Some((w as u8, (w >> 8) as u8 + lower))
}

// Exhaustive compile-time proofs for every table in this module.
const _: () = {
    let mut b1 = 0x80u8;
    while b1 < 0xC0 {
        let k = (b1 & 31) as usize;
        let w = LATIN_NFD_UTF8[(b1 & 63) as usize];
        assert!(w != 1);
        if b1 == 0x9F {
            assert!(w == 0);
        } else {
            let mk = C3_NFD_MARK.0[k];
            if mk == 0 {
                assert!(w == 0);
            } else {
                let base = C3_NFD_BASE.0[k] | (b1 & 0x20);
                let expected = (base as u32) | (0xCC << 8) | ((mk as u32) << 16);
                assert!(w == expected);
            }
        }
        b1 += 1;
    }

    assert!(LATIN_NFD_UTF8[64 + (0x82 & 63)] == (b'A' as u32) | (0xCC << 8) | (0x86 << 16));
    assert!(LATIN_NFD_UTF8[64 + (0x83 & 63)] == (b'a' as u32) | (0xCC << 8) | (0x86 << 16));
    assert!(LATIN_NFD_UTF8[64 + (0x90 & 63)] == 0);
    assert!(LATIN_NFD_UTF8[64 + (0x91 & 63)] == 0);
    assert!(LATIN_NFD_UTF8[64 + (0xA8 & 63)] == (b'I' as u32) | (0xCC << 8) | (0x83 << 16));
    assert!(LATIN_NFD_UTF8[64 + (0xA9 & 63)] == (b'i' as u32) | (0xCC << 8) | (0x83 << 16));
    assert!(LATIN_NFD_UTF8[128 + (0xA8 & 63)] == (b'U' as u32) | (0xCC << 8) | (0x83 << 16));
    assert!(LATIN_NFD_UTF8[128 + (0xA9 & 63)] == (b'u' as u32) | (0xCC << 8) | (0x83 << 16));

    // Exhaustive proof that `compose_viet_1m_3b` matches `compose_const` over all `ASCII × CC 80..BF`
    // for every Vietnamese 3-byte composite (`U+1EA0..=U+1EF9`) and returns `None` outside it.
    let mut a = 0x40u8;
    while a < 0x80 {
        let mut m = 0x80u8;
        while m < 0xC0 {
            let cp = compose_const(a as u32, 0x0300 | (m & 63) as u32);
            let got = compose_viet_1m_3b(a, m);
            if cp >= 0x1EA0 && cp <= 0x1EF9 {
                let Some((o1, o2)) = got else {
                    panic!("missing 1-mark Vietnamese 3B composite");
                };
                assert!(o1 == (0x80 | ((cp >> 6) & 63)) as u8);
                assert!(o2 == (0x80 | (cp & 63)) as u8);
            } else {
                assert!(got.is_none());
            }
            m += 1;
        }
        a += 1;
    }
};

/// Core loop of the full-vector AArch64 NEON Vietnamese + Latin-1 `NFC -> NFD/NFKD` streaming
/// kernel (16 B/iter via `vqtbl3q_u8`/`vqtbl2q_u8`, single `movemask_16x2_w`, and `emit_exp2_16`).
/// Processing 16 B/iter preserves 100% vector lane utilization while keeping all 5 LUTs resident
/// without register spilling. Does not run `latin_nfd_exit_retract`; callers run it once on exit.
#[inline(never)]
pub(super) fn stream_viet_nfd_loop<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let mut i = *idx;

    let (col, row) = load_hot_nib::<true, COMPAT>();
    let w = load_bit_weights();
    let vb_tbl = unsafe { vld1q_u8_x3(VIET_NFD_BASE.0.as_ptr()) };
    let vm1_tbl = unsafe { vld1q_u8_x3(VIET_NFD_M1.0.as_ptr()) };
    let vm2_tbl = unsafe { vld1q_u8_x3(VIET_NFD_M2.0.as_ptr()) };
    let c3b_tbl = unsafe { vld1q_u8_x2(C3_NFD_BASE.0.as_ptr()) };
    let c3m_tbl = unsafe { vld1q_u8_x2(C3_NFD_MARK.0.as_ptr()) };
    let c0f = b(0x0F);
    let c_cc = b(0xCC);
    let zero = b(0);
    let zero_s = unsafe { vdupq_n_s8(0) };

    let mut prev_b1_lo = zero;
    let mut prev_vi2m = zero;
    let mut prev_vi_m2 = zero;

    let mut d = dst.dst;
    let mut end = dst.end;

    while i + 18 <= len {
        if (end as usize - d as usize) < 48 {
            dst.dst = d;
            dst.grow(48);
            d = dst.dst;
            end = dst.end;
        }
        unsafe {
            // SAFETY: `i + 18 <= len`, so `i..i+18` are all in bounds.
            let p = ptr.add(i);
            let v0 = vld(p);
            let v1 = vld(p.add(1));
            let v2 = vld(p.add(2));

            let hot = hot_nibble_16(v0, col, row, c0f);

            // 1. Vietnamese `E1 BA A0..E1 BB B9` (all 90 chars).
            let vi_lead = vandq_u8(
                vceqq_u8(v0, b(0xE1)),
                vorrq_u8(
                    vandq_u8(vceqq_u8(v1, b(0xBA)), vcgeq_u8(v2, b(0xA0))),
                    vandq_u8(vceqq_u8(v1, b(0xBB)), vcltq_u8(v2, b(0xBA))),
                ),
            );

            // 2. `C3` Latin-1, `C6` horn (`Ơ/ơ/Ư/ư`), and Vietnamese `C4/C5` (`Ă/ă`, `Đ/đ`, `Ĩ/ĩ`, `Ũ/ũ`).
            let is_c3 = vceqq_u8(v0, b(0xC3));
            let is_c6 = vceqq_u8(v0, b(0xC6));
            let v1_even = vandq_u8(v1, b(0xFE));
            let is_c6_o = vandq_u8(is_c6, vceqq_u8(v1_even, b(0xA0)));
            let is_c6_u = vandq_u8(is_c6, in_range_u8(v1, 0xAF, 1));
            let is_c4 = vceqq_u8(v0, b(0xC4));
            let is_c4_a = vandq_u8(is_c4, vceqq_u8(v1_even, b(0x82)));
            let is_c4_d = vandq_u8(is_c4, vceqq_u8(v1_even, b(0x90)));
            let is_c4_i = vandq_u8(is_c4, vceqq_u8(v1_even, b(0xA8)));
            let is_c5_u = vandq_u8(vceqq_u8(v0, b(0xC5)), vceqq_u8(v1_even, b(0xA8)));

            let is_2b_spec = vorrq_u8(
                vorrq_u8(is_c6_o, is_c6_u),
                vorrq_u8(vorrq_u8(is_c4_a, is_c4_i), is_c5_u),
            );
            let allowed = vorrq_u8(vi_lead, vorrq_u8(vorrq_u8(is_c3, is_c4_d), is_2b_spec));
            let bad = vbicq_u8(hot, allowed);

            // `E1 BA/BB` NFD via single `vqtbl3q_u8` per table!
            let vidx = vsubq_u8(
                vorrq_u8(
                    vandq_u8(vshlq_n_u8::<5>(v1), b(0x20)),
                    vandq_u8(vshrq_n_u8::<1>(v2), b(0x1F)),
                ),
                b(16),
            );
            let vi_lower = vandq_u8(vshlq_n_u8::<5>(v2), b(0x20));
            let vi_base = vorrq_u8(vqtbl3q_u8(vb_tbl, vidx), vi_lower);
            let vi_m1 = vqtbl3q_u8(vm1_tbl, vidx);
            let vi_m2 = vandq_u8(vi_lead, vqtbl3q_u8(vm2_tbl, vidx));
            let vi_2m = vbicq_u8(vi_lead, vceqq_u8(vi_m1, c_cc));

            // `C3` NFD via single `vqtbl2q_u8` per table!
            let c3_idx = vandq_u8(v1, b(31));
            let not_ss = vbicq_u8(is_c3, vceqq_u8(v1, b(0x9F)));
            let c3_mark = vandq_u8(not_ss, vqtbl2q_u8(c3m_tbl, c3_idx));
            let is_c3_dec = vcltq_s8(vreinterpretq_s8_u8(c3_mark), zero_s);
            let c3_base = vorrq_u8(vqtbl2q_u8(c3b_tbl, c3_idx), vandq_u8(v1, b(0x20)));

            // `C6` horn + `C4/C5` (`Ă/ă`, `Ĩ/ĩ`, `Ũ/ũ`) base and mark (factored lowercase bit).
            let v1_bit0_l = vandq_u8(vshlq_n_u8::<5>(v1), b(0x20));
            let spec_lower = veorq_u8(v1_bit0_l, vandq_u8(is_c6_u, b(0x20)));
            let spec_upper = vorrq_u8(
                vorrq_u8(
                    vandq_u8(is_c6_o, b(b'O')),
                    vandq_u8(vorrq_u8(is_c6_u, is_c5_u), b(b'U')),
                ),
                vorrq_u8(vandq_u8(is_c4_a, b(b'A')), vandq_u8(is_c4_i, b(b'I'))),
            );
            let spec_base = vorrq_u8(spec_upper, spec_lower);
            let spec_mark = vorrq_u8(
                vandq_u8(vorrq_u8(is_c6_o, is_c6_u), b(0x9B)),
                vorrq_u8(
                    vandq_u8(is_c4_a, b(0x86)),
                    vandq_u8(vorrq_u8(is_c4_i, is_c5_u), b(0x83)),
                ),
            );

            let is_2b_dec = vorrq_u8(is_c3_dec, is_2b_spec);
            let lat_base = vbslq_u8(is_2b_spec, spec_base, c3_base);
            let lat_mark = vorrq_u8(c3_mark, spec_mark);

            let is_lead = vorrq_u8(is_2b_dec, vi_lead);
            let lead_base = vbslq_u8(vi_lead, vi_base, lat_base);
            let b1_lo = vbslq_u8(vi_lead, vi_m1, lat_mark);

            let b1_sh1 = vextq_u8::<15>(prev_b1_lo, b1_lo);
            let v2m_sh1 = vextq_u8::<15>(prev_vi2m, vi_2m);
            let m2_sh2 = vextq_u8::<14>(prev_vi_m2, vi_m2);

            let is2 = vorrq_u8(is_2b_dec, vorrq_u8(vi_2m, v2m_sh1));
            let packed = movemask_16x2_w(bad, is2, w);
            if (packed & 0xFFFF) != 0 {
                break;
            }
            prev_b1_lo = b1_lo;
            prev_vi2m = vi_2m;
            prev_vi_m2 = vi_m2;

            let m_b1 = vcltq_s8(vreinterpretq_s8_u8(b1_sh1), zero_s);
            let m_m2 = vcltq_s8(vreinterpretq_s8_u8(m2_sh2), zero_s);
            let lo = vbslq_u8(m_m2, m2_sh2, vbslq_u8(m_b1, b1_sh1, vbslq_u8(is_lead, lead_base, v0)));
            // SAFETY: at least 48 B are reserved at `d`.
            d = emit_exp2_16(lo, c_cc, packed >> 16, d);
        }
        i += 16;
    }

    dst.dst = d;
    *idx = i;
}

/// Full-vector AArch64 NEON Vietnamese + Latin-1 `NFC -> NFD/NFKD` streaming kernel entry point.
#[inline(never)]
pub(crate) fn stream_viet_nfd_neon<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    let start_i = *idx;
    stream_viet_nfd_loop::<COMPAT>(bytes, idx, dst);
    let (i, d) = unsafe { latin_nfd_exit_retract(bytes, start_i, *idx, dst.dst) };
    dst.dst = d;
    *idx = i;
}

/// Hybrid AArch64 NEON Vietnamese `NFD -> NFC/NFKC` streaming kernel:
/// validates 28 B blocks of ASCII, calm bytes, and 1-mark / 2-mark `CC` clusters using a single
/// `movemask_16x4_w` (1 V→GPR `fmov` per 28 B, zero spills) and drains only cluster starts (`cc1`)
/// via `ASCII_MARK_UTF8`, `compose_viet_1m_3b`, and `compose_viet_2m`.
/// Does not run `latin_nfc_exit_retract`; the caller (`stream_latin_nfc_neon`) runs it once on exit.
#[inline(never)]
pub(super) fn stream_viet_nfc_loop<const COMPAT: bool>(bytes: &[u8], idx: &mut usize, dst: &mut DstBuf<'_>) {
    const OWN_28: u32 = (1u32 << 28) - 1;
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let mut i = *idx;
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

            // `cc1` = first `CC` mark right after ASCII `0x40..=0x7F`; `cc2` = second `CC` at `cc1 + 2`.
            let prev_ok_lo = vceqq_u8(vandq_u8(pm1_lo, c_c0), c_40);
            let prev_ok_hi = vceqq_u8(vandq_u8(pm1_hi, c_c0), c_40);
            let cc1_lo = vandq_u8(cc_lo, prev_ok_lo);
            let cc1_hi = vandq_u8(cc_hi, prev_ok_hi);
            let (cc1_u2_lo, cc1_u2_hi) = shift_up2_32(cc1_lo, cc1_hi, zero);
            let cc2_lo = vandq_u8(cc_lo, cc1_u2_lo);
            let cc2_hi = vandq_u8(cc_hi, cc1_u2_hi);

            // Reject any `CC` that is neither `cc1` nor `cc2` (catches orphans and 3rd marks!)
            // or is immediately followed by a non-`CC` hot byte (`bad_all >> 2`).
            let ba_d2_lo = vextq_u8::<2>(bad_all_lo, bad_all_hi);
            let ba_d2_hi = vextq_u8::<2>(bad_all_hi, zero);
            let bad_cc_lo = vorrq_u8(vbicq_u8(cc_lo, vorrq_u8(cc1_lo, cc2_lo)), vandq_u8(cc_lo, ba_d2_lo));
            let bad_cc_hi = vorrq_u8(vbicq_u8(cc_hi, vorrq_u8(cc1_hi, cc2_hi)), vandq_u8(cc_hi, ba_d2_hi));

            // Spread `bad_cc` down by `0..=5` lanes so any 3rd mark or trailing hot byte stops
            // `stride` before the cluster's ASCII base (`k - 5`).
            let bc01_lo = vorrq_u8(bad_cc_lo, vextq_u8::<1>(bad_cc_lo, bad_cc_hi));
            let bc01_hi = vorrq_u8(bad_cc_hi, vextq_u8::<1>(bad_cc_hi, zero));
            let bc03_lo = vorrq_u8(bc01_lo, vextq_u8::<2>(bc01_lo, bc01_hi));
            let bc03_hi = vorrq_u8(bc01_hi, vextq_u8::<2>(bc01_hi, zero));
            let bc05_lo = vorrq_u8(bc03_lo, vextq_u8::<4>(bc01_lo, bc01_hi));
            let bc05_hi = vorrq_u8(bc03_hi, vextq_u8::<4>(bc01_hi, zero));

            let bad_lo = vorrq_u8(bad_all_lo, bc05_lo);
            let bad_hi = vorrq_u8(bad_all_hi, bc05_hi);

            let packed = movemask_16x4_w(bad_lo, bad_hi, cc1_lo, cc1_hi, w);
            let bad = (packed as u32) & OWN_28;
            let cc1 = (packed >> 32) as u32;

            if (cc1 & 1) != 0 {
                break;
            }
            let mut stride = if bad == 0 { 28 } else { bad.trailing_zeros() as usize };
            // Exclude any `cc1` in `stride.saturating_sub(3)..=stride` so no 1-mark (`off-1..off+2`)
            // or 2-mark (`off-1..off+4`) cluster can straddle `stride`.
            let cut_lo = stride.saturating_sub(3);
            let tail = cc1 & (0xFu32 << cut_lo);
            if tail != 0 {
                stride = stride.min((tail.trailing_zeros() as usize).saturating_sub(1));
            }
            if stride == 0 {
                break;
            }

            let mut m = cc1 & ((1u32 << stride) - 1);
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
                let m1 = *p.add(off + 1);
                let base_off = off - 1;
                if *p.add(off + 2) == 0xCC {
                    // 2-mark Vietnamese cluster: `[a, CC, m1, CC, m2] -> [E1, b1, b2]`.
                    let m2 = *p.add(off + 3);
                    let run = base_off - prev;
                    if run != 0 {
                        (d as *mut [u8; 16]).write_unaligned((p.add(prev) as *const [u8; 16]).read_unaligned());
                        if run > 16 {
                            (d.add(16) as *mut [u8; 16])
                                .write_unaligned((p.add(prev + 16) as *const [u8; 16]).read_unaligned());
                        }
                        d = d.add(run);
                    }
                    if let Some((b1, b2)) = compose_viet_2m(a, m1, m2) {
                        let word = 0xE1u32 | ((b1 as u32) << 8) | ((b2 as u32) << 16);
                        (d as *mut u32).write_unaligned(word.to_le());
                        d = d.add(3);
                        prev = off + 4;
                    } else {
                        i += base_off;
                        break 'blocks;
                    }
                } else {
                    // 1-mark Latin or Vietnamese cluster: `[a, CC, m1] -> 2 B or 3 B`.
                    let u = ASCII_MARK_UTF8[(((m1 & 63) as usize) << 6) | (a & 63) as usize];
                    if u == 0 {
                        continue;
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
                    if u != 0xFFFF {
                        (d as *mut u16).write_unaligned(u.to_le());
                        d = d.add(2);
                    } else if let Some((b1, b2)) = compose_viet_1m_3b(a, m1) {
                        let word = 0xE1u32 | ((b1 as u32) << 8) | ((b2 as u32) << 16);
                        (d as *mut u32).write_unaligned(word.to_le());
                        d = d.add(3);
                    } else {
                        i += base_off;
                        break 'blocks;
                    }
                    prev = off + 2;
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
            if bad != 0 {
                break;
            }
        }
    }

    dst.dst = d;
    *idx = i;
}
