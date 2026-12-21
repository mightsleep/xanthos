//! AArch64 NEON 16-byte Stage-2 calm filters, safe-mark refiners, sticky loops, and main scanner.

use core::arch::aarch64::*;

use super::stream::{load_bit_weights, movemask_16x4_w};
use super::*;

// ---------------------------------------------------------------- Stage-2 16 B vector filters

#[derive(Copy, Clone)]
pub(super) struct Stage2Hit16 {
    pub(super) raw: u16,
    long: u16,
    v0: uint8x16_t,
    v1: uint8x16_t,
    v2: uint8x16_t,
}

impl Stage2Hit16 {
    #[inline(always)]
    pub(super) fn empty(v0: uint8x16_t) -> Self {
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
fn calm_2b_nfc<const COMPAT: bool>(v0: uint8x16_t, v1: uint8x16_t) -> uint8x16_t {
    unsafe {
        let d8_ok = vandq_u8(vceqq_u8(v0, b(0xD8)), out_range_u8(v1, 0x90, 10));
        let d9_v1 = if COMPAT {
            vorrq_u8(vcltq_u8(v1, b(0x8B)), in_range_u8(v1, 0xA0, 15))
        } else {
            vorrq_u8(out_range_u8(v1, 0x8B, 37), in_range_u8(v1, 0xA0, 15))
        };
        let d9_ok = vandq_u8(vceqq_u8(v0, b(0xD9)), d9_v1);
        let db_ok = vandq_u8(vceqq_u8(v0, b(0xDB)), out_range_u8(v1, 0x96, 0x17));
        let d7_ok = vandq_u8(vceqq_u8(v0, b(0xD7)), vcgeq_u8(v1, b(0x8A)));
        let ce_ok = if COMPAT {
            vandq_u8(vceqq_u8(v0, b(0xCE)), vcgeq_u8(v1, b(0x88)))
        } else {
            vbicq_u8(vceqq_u8(v0, b(0xCE)), vceqq_u8(v1, b(0x87)))
        };
        let mut out = vorrq_u8(vorrq_u8(d8_ok, d9_ok), vorrq_u8(db_ok, vorrq_u8(d7_ok, ce_ok)));
        if COMPAT {
            let cf_ok = vandq_u8(vceqq_u8(v0, b(0xCF)), vcltq_u8(v1, b(0x90)));
            out = vorrq_u8(out, cf_ok);
        }
        out
    }
}

#[inline(always)]
fn calm_e0_nfc<const COMPAT: bool>(e0_lead: uint8x16_t, v1: uint8x16_t, v2: uint8x16_t) -> uint8x16_t {
    unsafe {
        let odd_bit = vtstq_u8(v1, b(1));
        let even_ind = vbicq_u8(in_range_u8(v1, 0xA4, 0x12), odd_bit);
        let even_bad = vorrq_u8(
            vorrq_u8(vceqq_u8(v2, b(0xBC)), vceqq_u8(v2, b(0xBE))),
            vorrq_u8(
                vandq_u8(
                    vceqq_u8(v1, b(0xA8)),
                    vorrq_u8(vceqq_u8(v2, b(0xB3)), vceqq_u8(v2, b(0xB6))),
                ),
                vandq_u8(vceqq_u8(v1, b(0xB4)), vceqq_u8(v2, b(0xBB))),
            ),
        );
        let even_ok = vbicq_u8(even_ind, even_bad);

        let odd_ind = vandq_u8(odd_bit, in_range_u8(v1, 0xA5, 0x10));
        let lt_8d = vbicq_u8(
            vcltq_u8(v2, b(0x8D)),
            vandq_u8(vceqq_u8(v1, b(0xB3)), vceqq_u8(v2, b(0x82))),
        );
        let ge_a0 = vbicq_u8(
            vcgeq_u8(v2, b(0xA0)),
            vandq_u8(vceqq_u8(v1, b(0xA7)), vceqq_u8(v2, b(0xBE))),
        );
        let odd_ok = vandq_u8(odd_ind, vorrq_u8(lt_8d, vorrq_u8(in_range_u8(v2, 0x8E, 2), ge_a0)));

        let si_bad = vorrq_u8(
            vceqq_u8(v2, b(0x8A)),
            vorrq_u8(vceqq_u8(v2, b(0x8F)), vceqq_u8(v2, b(0x9F))),
        );
        let si_ok = vbicq_u8(vceqq_u8(v1, b(0xB7)), si_bad);

        let v1_tl = vandq_u8(v1, b(0xFD));
        let tl_even_bad = if COMPAT {
            vorrq_u8(in_range_u8(v2, 0xB8, 2), vceqq_u8(v2, b(0xB3)))
        } else {
            in_range_u8(v2, 0xB8, 2)
        };
        let tl_even = vbicq_u8(vceqq_u8(v1_tl, b(0xB8)), tl_even_bad);
        let tl_odd_bad = if COMPAT {
            vorrq_u8(
                in_range_u8(v2, 0x88, 3),
                vandq_u8(vceqq_u8(v1, b(0xBB)), in_range_u8(v2, 0x9C, 1)),
            )
        } else {
            in_range_u8(v2, 0x88, 3)
        };
        let tl_odd = vbicq_u8(vceqq_u8(v1_tl, b(0xB9)), tl_odd_bad);

        vandq_u8(
            e0_lead,
            vorrq_u8(vorrq_u8(even_ok, odd_ok), vorrq_u8(si_ok, vorrq_u8(tl_even, tl_odd))),
        )
    }
}

#[inline(always)]
fn calm_e1_nfc<const COMPAT: bool>(e1_lead: uint8x16_t, v1: uint8x16_t, v2: uint8x16_t) -> uint8x16_t {
    unsafe {
        let my_80_bad = vorrq_u8(
            vorrq_u8(vceqq_u8(v2, b(0xAE)), vceqq_u8(v2, b(0xB7))),
            in_range_u8(v2, 0xB9, 1),
        );
        let my = vorrq_u8(vbicq_u8(vceqq_u8(v1, b(0x80)), my_80_bad), vceqq_u8(v1, b(0x81)));
        let ka_83 = if COMPAT {
            vbicq_u8(vceqq_u8(v1, b(0x83)), vceqq_u8(v2, b(0xBC)))
        } else {
            vceqq_u8(v1, b(0x83))
        };
        let ka = vorrq_u8(vbicq_u8(vceqq_u8(v1, b(0x82)), vceqq_u8(v2, b(0x8D))), ka_83);
        let am = vorrq_u8(
            in_range_u8(v1, 0x88, 4),
            vandq_u8(vceqq_u8(v1, b(0x8D)), out_range_u8(v2, 0x9D, 2)),
        );
        let km = vorrq_u8(
            vceqq_u8(v1, b(0x9E)),
            vbicq_u8(
                vceqq_u8(v1, b(0x9F)),
                vorrq_u8(vceqq_u8(v2, b(0x92)), vceqq_u8(v2, b(0x9D))),
            ),
        );
        let vi = if COMPAT {
            vbicq_u8(
                in_range_u8(v1, 0xB8, 3),
                vandq_u8(vceqq_u8(v1, b(0xBA)), in_range_u8(v2, 0x9A, 1)),
            )
        } else {
            in_range_u8(v1, 0xB8, 3)
        };
        vandq_u8(e1_lead, vorrq_u8(vorrq_u8(my, ka), vorrq_u8(am, vorrq_u8(km, vi))))
    }
}

#[inline(always)]
pub(super) fn calm_e3_nfc<const COMPAT: bool>(e3_lead: uint8x16_t, v1: uint8x16_t, v2: uint8x16_t) -> uint8x16_t {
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
            let mut c2 = calm_2b_nfc::<COMPAT>(v0, v1);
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

        // Pack all four 3-byte script lead masks (`EA`, `E0`, `E1`, `E3`) in one `movemask_16x4_w`
        // (1 `fmov x, d` instead of up to 4× `movemask_16` = 12 `addp` + 4 `umov`).
        let ea_lead = vceqq_u8(v0, b(0xEA));
        let e0_lead = vceqq_u8(v0, b(0xE0));
        let e1_lead = vceqq_u8(v0, b(0xE1));
        let e3_lead = vceqq_u8(v0, b(0xE3));
        let leads = movemask_16x4_w(ea_lead, e0_lead, e1_lead, e3_lead, load_bit_weights());
        let ea_mask = (leads as u16) & long;
        let e0_mask = ((leads >> 16) as u16) & long;
        let e1_mask = ((leads >> 32) as u16) & long;
        let e3_mask = ((leads >> 48) as u16) & long;

        // Hangul `EA B0..BF` needs only `v1`.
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

        // Fast Indic / Sinhala / Thai / Lao (`E0`) branch.
        let mut c3 = b(0);
        if e0_mask != 0 {
            c3 = calm_e0_nfc::<COMPAT>(e0_lead, v1, v2);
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

        if e1_mask != 0 {
            c3 = vorrq_u8(c3, calm_e1_nfc::<COMPAT>(e1_lead, v1, v2));
            if (e0_mask | ea_mask | e1_mask) == long {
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

        let e3_ok = if e3_mask != 0 {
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
pub(super) fn calm_e3_nfd<const COMPAT: bool>(e3_lead: uint8x16_t, v1: uint8x16_t, v2: uint8x16_t) -> uint8x16_t {
    unsafe {
        let p80 = vandq_u8(
            vceqq_u8(v1, b(0x80)),
            if COMPAT {
                in_range_u8(v2, 0x81, 0x28)
            } else {
                in_range_u8(v2, 0x80, 0x29)
            },
        );
        let p90 = vcgeq_u8(v1, b(0x90));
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
                vorrq_u8(vorrq_u8(p80, p90), vandq_u8(is_kana_64, h_calm)),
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
            let d7_ok = vandq_u8(vceqq_u8(v0, b(0xD7)), vcgeq_u8(v1, b(0x8A)));
            let db_ok = vandq_u8(
                vceqq_u8(v0, b(0xDB)),
                vorrq_u8(in_range_u8(v1, 0x83, 0x0F), vcgeq_u8(v1, b(0xAE))),
            );
            let ce_ok = vandq_u8(
                vceqq_u8(v0, b(0xCE)),
                vorrq_u8(in_range_u8(v1, 0x91, 0x18), vcgeq_u8(v1, b(0xB1))),
            );
            let cf_ok = vandq_u8(vceqq_u8(v0, b(0xCF)), vcltq_u8(v1, b(0x8A)));
            let mut c2 = vorrq_u8(
                vorrq_u8(vorrq_u8(d0_ok, d1_ok), vorrq_u8(d8_ok, d9_ok)),
                vorrq_u8(vorrq_u8(d7_ok, db_ok), vorrq_u8(ce_ok, cf_ok)),
            );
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
            let odd_bit = vtstq_u8(v1, b(1));
            let even_ind = vbicq_u8(in_range_u8(v1, 0xA6, 0x10), odd_bit);
            let even_bad = vorrq_u8(
                vorrq_u8(vceqq_u8(v2, b(0xBC)), vceqq_u8(v2, b(0xBE))),
                vorrq_u8(
                    vandq_u8(
                        vceqq_u8(v1, b(0xA8)),
                        vorrq_u8(vceqq_u8(v2, b(0xB3)), vceqq_u8(v2, b(0xB6))),
                    ),
                    vorrq_u8(
                        vandq_u8(vceqq_u8(v1, b(0xB4)), vceqq_u8(v2, b(0xBB))),
                        vandq_u8(vceqq_u8(v1, b(0xAE)), vceqq_u8(v2, b(0x94))),
                    ),
                ),
            );
            let hi_a4_bad = vorrq_u8(
                vorrq_u8(vceqq_u8(v2, b(0xA9)), vceqq_u8(v2, b(0xB1))),
                vorrq_u8(vceqq_u8(v2, b(0xB4)), vceqq_u8(v2, b(0xBC))),
            );
            let even_ok = vorrq_u8(vbicq_u8(even_ind, even_bad), vbicq_u8(vceqq_u8(v1, b(0xA4)), hi_a4_bad));

            let odd_ind = vandq_u8(odd_bit, in_range_u8(v1, 0xA5, 0x10));
            let mid_ok = vbicq_u8(
                in_range_u8(v2, 0x81, 5),
                vandq_u8(vceqq_u8(v1, b(0xB3)), vceqq_u8(v2, b(0x82))),
            );
            let ge_a0 = vbicq_u8(
                vcgeq_u8(v2, b(0xA0)),
                vandq_u8(vceqq_u8(v1, b(0xA7)), vceqq_u8(v2, b(0xBE))),
            );
            let odd_ok = vandq_u8(odd_ind, vorrq_u8(mid_ok, vorrq_u8(in_range_u8(v2, 0x8E, 2), ge_a0)));
            let hi_a5_ex = vbicq_u8(
                vceqq_u8(v1, b(0xA5)),
                vorrq_u8(vceqq_u8(v2, b(0x8D)), in_range_u8(v2, 0x91, 14)),
            );
            let ta_af_ex = vbicq_u8(vceqq_u8(v1, b(0xAF)), in_range_u8(v2, 0x8A, 3));

            let v1_tl = vandq_u8(v1, b(0xFD));
            let tl_even_bad = if COMPAT {
                vorrq_u8(in_range_u8(v2, 0xB8, 2), vceqq_u8(v2, b(0xB3)))
            } else {
                in_range_u8(v2, 0xB8, 2)
            };
            let tl_even = vbicq_u8(vceqq_u8(v1_tl, b(0xB8)), tl_even_bad);
            let tl_odd_bad = if COMPAT {
                vorrq_u8(
                    in_range_u8(v2, 0x88, 3),
                    vandq_u8(vceqq_u8(v1, b(0xBB)), in_range_u8(v2, 0x9C, 1)),
                )
            } else {
                in_range_u8(v2, 0x88, 3)
            };
            let tl_odd = vbicq_u8(vceqq_u8(v1_tl, b(0xB9)), tl_odd_bad);

            c3 = vandq_u8(
                e0_lead,
                vorrq_u8(
                    vorrq_u8(even_ok, vorrq_u8(odd_ok, vorrq_u8(hi_a5_ex, ta_af_ex))),
                    vorrq_u8(tl_even, tl_odd),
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

        // Hangul Jamo `E1 84..87` + Georgian `82..83` + Ethiopic `88..8D` + Khmer `9E..9F` + Myanmar `80..81`.
        let e1_lead = vceqq_u8(v0, b(0xE1));
        if (movemask_16(e1_lead) & long) != 0 {
            let jamo = in_range_u8(v1, 0x84, 3);
            let my_80_bad = vorrq_u8(
                vorrq_u8(vceqq_u8(v2, b(0xA6)), vceqq_u8(v2, b(0xAE))),
                vorrq_u8(vceqq_u8(v2, b(0xB7)), in_range_u8(v2, 0xB9, 1)),
            );
            let my = vorrq_u8(vbicq_u8(vceqq_u8(v1, b(0x80)), my_80_bad), vceqq_u8(v1, b(0x81)));
            let ka_83 = if COMPAT {
                vbicq_u8(vceqq_u8(v1, b(0x83)), vceqq_u8(v2, b(0xBC)))
            } else {
                vceqq_u8(v1, b(0x83))
            };
            let ka = vorrq_u8(vbicq_u8(vceqq_u8(v1, b(0x82)), vceqq_u8(v2, b(0x8D))), ka_83);
            let am = vorrq_u8(
                in_range_u8(v1, 0x88, 4),
                vandq_u8(vceqq_u8(v1, b(0x8D)), out_range_u8(v2, 0x9D, 2)),
            );
            let km = vorrq_u8(
                vceqq_u8(v1, b(0x9E)),
                vbicq_u8(
                    vceqq_u8(v1, b(0x9F)),
                    vorrq_u8(vceqq_u8(v2, b(0x92)), vceqq_u8(v2, b(0x9D))),
                ),
            );
            c3 = vorrq_u8(
                c3,
                vandq_u8(e1_lead, vorrq_u8(jamo, vorrq_u8(vorrq_u8(my, ka), vorrq_u8(am, km)))),
            );
        }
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
        let e0_v = vceqq_u8(h.v0, b(0xE0));
        let e1_v = vceqq_u8(h.v0, b(0xE1));
        if is_zero(vorrq_u8(e0_v, e1_v)) {
            return hit;
        }
        let e0_hit = hit & movemask_16(e0_v);
        let e1_hit = hit & movemask_16(e1_v);
        if (e0_hit | e1_hit) == 0 {
            return hit;
        }
        let p = ptr.add(base);
        let pm3 = vld(p.sub(3));
        let pm2 = vld(p.sub(2));
        let pm1 = vld(p.sub(1));
        let prev_ascii_v = vcgeq_s8(vreinterpretq_s8_u8(pm1), vdupq_n_s8(0));

        let prev_adj = (hit << 2) | (hit << 3) | (hit << 4) | (prev_raw >> 14) | (prev_raw >> 13) | (prev_raw >> 12);
        let next_adj = (hit >> 3) | (next_raw << 13);
        let mut rem_all = hit;

        if e0_hit != 0 {
            let start_ok = e0_hit & !prev_adj;
            let iso = start_ok & !next_adj;
            let prev_e0_v = vceqq_u8(pm3, b(0xE0));
            let mut iso_ok_v = b(0);

            if !is_zero(vandq_u8(e0_v, vcltq_u8(h.v1, b(0xB6)))) {
                let odd_bit = vtstq_u8(h.v1, b(1));
                let same_even_eq = vandq_u8(prev_e0_v, vceqq_u8(pm2, h.v1));

                // 1. All 9 Indic viramas `E0 {A5,A7,A9,AB,AD,AF,B1,B3,B5} 8D`.
                let is_ind_v = vandq_u8(
                    vandq_u8(odd_bit, in_range_u8(h.v1, 0xA5, 0x10)),
                    vceqq_u8(h.v2, b(0x8D)),
                );
                let same_even_v = vandq_u8(prev_e0_v, vceqq_u8(pm2, vsubq_u8(h.v1, b(1))));
                let bad_d = vorrq_u8(
                    vandq_u8(
                        vceqq_u8(pm2, b(0xA4)),
                        vorrq_u8(
                            vceqq_u8(pm1, b(0xA9)),
                            vorrq_u8(vceqq_u8(pm1, b(0xB1)), vceqq_u8(pm1, b(0xB4))),
                        ),
                    ),
                    vandq_u8(vceqq_u8(pm2, b(0xAE)), vceqq_u8(pm1, b(0x94))),
                );
                let ok_1 = vandq_u8(is_ind_v, vorrq_u8(prev_ascii_v, vbicq_u8(same_even_v, bad_d)));

                // 2. 4 Indic `ā` vowel signs `E0 {A6,AC,AE,B4} BE`.
                let is_ind_aa = vandq_u8(
                    vceqq_u8(h.v2, b(0xBE)),
                    vorrq_u8(
                        vorrq_u8(vceqq_u8(h.v1, b(0xA6)), vceqq_u8(h.v1, b(0xAC))),
                        vorrq_u8(vceqq_u8(h.v1, b(0xAE)), vceqq_u8(h.v1, b(0xB4))),
                    ),
                );
                let bad_ta = vandq_u8(
                    vceqq_u8(pm2, b(0xAE)),
                    vorrq_u8(vceqq_u8(pm1, b(0x92)), vceqq_u8(pm1, b(0x94))),
                );
                let ok_2 = vandq_u8(is_ind_aa, vorrq_u8(prev_ascii_v, vbicq_u8(same_even_eq, bad_ta)));

                // 3. All 7 Indic nuktas (`E0 {A4..B2} BC`) + Malayalam `E0 B4 {BB,BC}`.
                let even_ind = vbicq_u8(in_range_u8(h.v1, 0xA4, 0x10), odd_bit);
                let is_ind_nk = vorrq_u8(
                    vandq_u8(even_ind, vceqq_u8(h.v2, b(0xBC))),
                    vandq_u8(vceqq_u8(h.v1, b(0xB4)), vceqq_u8(h.v2, b(0xBB))),
                );
                let bad_hi = vandq_u8(
                    vceqq_u8(pm2, b(0xA4)),
                    vorrq_u8(
                        in_range_u8(pm1, 0xA8, 1),
                        vorrq_u8(in_range_u8(pm1, 0xB0, 1), in_range_u8(pm1, 0xB3, 1)),
                    ),
                );
                let ok_3 = vandq_u8(is_ind_nk, vorrq_u8(prev_ascii_v, vbicq_u8(same_even_eq, bad_hi)));

                iso_ok_v = vorrq_u8(vorrq_u8(ok_1, ok_2), ok_3);
            }

            let has_tl_si = !is_zero(vandq_u8(e0_v, vcgeq_u8(h.v1, b(0xB7))));
            let mut tl_lo_v = b(0);
            let mut tl_hi_v = b(0);
            let mut prev_tl_v = b(0);
            if has_tl_si {
                // 4. Sinhala `E0 B7 {8A,8F,9F}` after inert `E0 B6 xx` or ASCII.
                let is_si = vandq_u8(
                    vceqq_u8(h.v1, b(0xB7)),
                    vorrq_u8(
                        vceqq_u8(h.v2, b(0x8A)),
                        vorrq_u8(vceqq_u8(h.v2, b(0x8F)), vceqq_u8(h.v2, b(0x9F))),
                    ),
                );
                let ok_4 = vandq_u8(
                    is_si,
                    vorrq_u8(prev_ascii_v, vandq_u8(prev_e0_v, vceqq_u8(pm2, b(0xB6)))),
                );

                // 5. Thai (`E0 B8/B9`) & Lao (`E0 BA/BB`): isolated + ordered 2-mark clusters.
                let v1_m = vandq_u8(h.v1, b(0xFD));
                tl_lo_v = vandq_u8(vceqq_u8(v1_m, b(0xB8)), in_range_u8(h.v2, 0xB8, 2));
                tl_hi_v = vandq_u8(vceqq_u8(v1_m, b(0xB9)), in_range_u8(h.v2, 0x88, 3));
                prev_tl_v = vorrq_u8(
                    prev_ascii_v,
                    vandq_u8(prev_e0_v, vceqq_u8(vandq_u8(pm2, b(0xFE)), vandq_u8(h.v1, b(0xFE)))),
                );
                let ok_5_iso = vandq_u8(vorrq_u8(tl_lo_v, tl_hi_v), prev_tl_v);

                iso_ok_v = vorrq_u8(iso_ok_v, vorrq_u8(ok_4, ok_5_iso));
            }

            let mut rem_e0 = e0_hit & !(iso & movemask_16(iso_ok_v));

            if has_tl_si {
                let pair_cand = rem_e0 & start_ok & (rem_e0 >> 3) & !(hit >> 6) & 0x03FFu16;
                if pair_cand != 0 {
                    let is_lao_v = vtstq_u8(h.v1, b(2));
                    let same_tl = vceqq_u8(is_lao_v, vextq_u8::<3>(is_lao_v, b(0)));
                    let pair_v = vandq_u8(
                        vandq_u8(vandq_u8(tl_lo_v, prev_tl_v), vextq_u8::<3>(tl_hi_v, b(0))),
                        same_tl,
                    );
                    let pair = pair_cand & movemask_16(pair_v);
                    rem_e0 &= !(pair | (pair << 3));
                }
            }

            rem_all = (rem_all & !e0_hit) | rem_e0;
        }

        if e1_hit != 0 {
            let start_ok = e1_hit & !prev_adj;
            let iso = start_ok & !next_adj;
            let prev_e1_v = vceqq_u8(pm3, b(0xE1));

            // 6. Khmer COENG `E1 9F 92`.
            let is_km = vandq_u8(vceqq_u8(h.v1, b(0x9F)), vceqq_u8(h.v2, b(0x92)));
            let ok_km = vandq_u8(
                is_km,
                vorrq_u8(
                    prev_ascii_v,
                    vandq_u8(prev_e1_v, vceqq_u8(vandq_u8(pm2, b(0xFE)), b(0x9E))),
                ),
            );

            // 7. Myanmar `E1 80 {B7,B9,BA}`: isolated + ordered 2-mark clusters.
            let m80 = vceqq_u8(h.v1, b(0x80));
            let my_lo_v = vandq_u8(m80, vceqq_u8(h.v2, b(0xB7)));
            let my_hi_v = vandq_u8(m80, in_range_u8(h.v2, 0xB9, 1));
            let my_any_v = vorrq_u8(my_lo_v, my_hi_v);
            let p80_ok = vbicq_u8(vceqq_u8(pm2, b(0x80)), vceqq_u8(pm1, b(0xA6)));
            let prev_my_v = vorrq_u8(
                prev_ascii_v,
                vandq_u8(prev_e1_v, vorrq_u8(p80_ok, vceqq_u8(pm2, b(0x81)))),
            );
            let my_ok_v = vandq_u8(my_any_v, prev_my_v);

            let mut rem_e1 = e1_hit & !(iso & movemask_16(vorrq_u8(ok_km, my_ok_v)));

            let pair_cand = rem_e1 & start_ok & (rem_e1 >> 3) & !(hit >> 6) & 0x03FFu16;
            if pair_cand != 0 {
                let pair_v = vandq_u8(my_ok_v, vextq_u8::<3>(my_hi_v, b(0)));
                let pair = pair_cand & movemask_16(pair_v);
                rem_e1 &= !(pair | (pair << 3));
            }

            rem_all = (rem_all & !e1_hit) | rem_e1;
        }

        rem_all
    }
}

#[inline(always)]
fn filter_safe_nfd_marks_neon(ptr: *const u8, base: usize, h: &Stage2Hit16, prev_raw: u16, next_raw: u16) -> u16 {
    let hit = h.raw;
    unsafe {
        let mut pure_v = vceqq_u8(h.v0, b(0xCC));
        let mut tl_lo_v = b(0);
        let mut tl_hi_v = b(0);
        let mut my_any_v = b(0);
        let mut my_hi_v = b(0);
        let has_long = (hit & h.long) != 0;

        if has_long {
            let e3_v = vandq_u8(
                vandq_u8(vceqq_u8(h.v0, b(0xE3)), vceqq_u8(h.v1, b(0x82))),
                in_range_u8(h.v2, 0x99, 1),
            );
            let e0_v = vceqq_u8(h.v0, b(0xE0));
            let odd_bit = vtstq_u8(h.v1, b(1));
            let ind_v = vandq_u8(
                vandq_u8(odd_bit, in_range_u8(h.v1, 0xA5, 0x10)),
                vceqq_u8(h.v2, b(0x8D)),
            );
            let ind_nk = vandq_u8(
                vbicq_u8(in_range_u8(h.v1, 0xA4, 0x10), odd_bit),
                vceqq_u8(h.v2, b(0xBC)),
            );
            let ind_ex = vorrq_u8(
                vandq_u8(vceqq_u8(h.v1, b(0xB4)), vceqq_u8(h.v2, b(0xBB))),
                vandq_u8(vceqq_u8(h.v1, b(0xB7)), vceqq_u8(h.v2, b(0x8A))),
            );
            let v1_m = vandq_u8(h.v1, b(0xFD));
            tl_lo_v = vandq_u8(e0_v, vandq_u8(vceqq_u8(v1_m, b(0xB8)), in_range_u8(h.v2, 0xB8, 2)));
            tl_hi_v = vandq_u8(e0_v, vandq_u8(vceqq_u8(v1_m, b(0xB9)), in_range_u8(h.v2, 0x88, 3)));
            let ind = vandq_u8(e0_v, vorrq_u8(ind_v, vorrq_u8(ind_nk, ind_ex)));

            let e1_v = vceqq_u8(h.v0, b(0xE1));
            let km_v = vandq_u8(e1_v, vandq_u8(vceqq_u8(h.v1, b(0x9F)), vceqq_u8(h.v2, b(0x92))));
            let m80 = vandq_u8(e1_v, vceqq_u8(h.v1, b(0x80)));
            let my_lo_v = vandq_u8(m80, vceqq_u8(h.v2, b(0xB7)));
            my_hi_v = vandq_u8(m80, in_range_u8(h.v2, 0xB9, 1));
            my_any_v = vorrq_u8(my_lo_v, my_hi_v);

            let long_marks = vorrq_u8(
                vorrq_u8(e3_v, ind),
                vorrq_u8(vorrq_u8(tl_lo_v, tl_hi_v), vorrq_u8(km_v, my_any_v)),
            );
            pure_v = vorrq_u8(pure_v, long_marks);
        }

        let pure_mark = hit & movemask_16(pure_v);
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

        if has_long {
            let pair_cand = start_ok & (hit >> 3) & !(hit >> 6) & 0x03FFu16;
            if pair_cand != 0 {
                let is_lao_v = vtstq_u8(h.v1, b(2));
                let tl_pair_v = vandq_u8(
                    vandq_u8(tl_lo_v, vextq_u8::<3>(tl_hi_v, b(0))),
                    vceqq_u8(is_lao_v, vextq_u8::<3>(is_lao_v, b(0))),
                );
                let my_pair_v = vandq_u8(my_any_v, vextq_u8::<3>(my_hi_v, b(0)));
                let pair = pair_cand & movemask_16(vorrq_u8(tl_pair_v, my_pair_v));
                safe |= pair | (pair << 3);
            }
        }

        hit & !safe
    }
}

#[inline(never)]
pub(super) fn stage2_eval_16<const NFD: bool, const COMPAT: bool>(
    v0: uint8x16_t,
    p: *const u8,
    hot_mask: u16,
) -> Stage2Hit16 {
    if NFD {
        stage2_nfd_16::<COMPAT>(v0, p, hot_mask)
    } else {
        stage2_nfc_16::<COMPAT>(v0, p, hot_mask)
    }
}

#[inline(never)]
pub(super) fn stage2_filter_16<const NFD: bool>(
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
        let mut ascii_countdown = 8u32;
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
            ascii_countdown -= 1;
            if ascii_countdown == 0 {
                ascii_countdown = 8;
                if is_ascii(vorrq_u8(a0, a1)) {
                    break;
                }
            }
        }
    }
}

#[inline(never)]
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
            } else if lead == 0xE3 || (!COMPAT && lead == 0xEF) {
                let p0 = ptr.add(*b_pos);
                let is_ja = !is_zero(vandq_u8(
                    vceqq_u8(vld(p0), b(0xE3)),
                    in_range_u8(vld(p0.add(1)), 0x81, 2),
                ));
                if !is_ja {
                    scan_sticky_pair(ptr, b_pos, limit, prev_raw, |p, v0| {
                        let v1 = vld(p.add(1));
                        let v2 = vld(p.add(2));
                        let e3_80 = vandq_u8(
                            vandq_u8(vceqq_u8(v0, b(0xE3)), vceqq_u8(v1, b(0x80))),
                            if COMPAT {
                                in_range_u8(v2, 0x81, 0x28)
                            } else {
                                in_range_u8(v2, 0x80, 0x29)
                            },
                        );
                        let mut ok = vorrq_u8(in_range_u8(v0, 0xE4, 5), e3_80);
                        if !COMPAT {
                            ok = vorrq_u8(ok, vandq_u8(vceqq_u8(v0, b(0xEF)), vcgeq_u8(v1, b(0xB9))));
                        }
                        vbicq_u8(vcgeq_u8(v0, c0), ok)
                    });
                } else {
                    // Sticky 32 B/iter Japanese Already-NFD/NFKD loop: single packed `movemask_16x4_w`
                    // (1 V→GPR transfer per 32 B) for `(bad0, bad1, mark0, mark1)`, local `pos`/`prev`.
                    let w = load_bit_weights();
                    let eval_ja = |p: *const u8, v0: uint8x16_t| -> (uint8x16_t, uint8x16_t) {
                        let v1 = vld(p.add(1));
                        let v2 = vld(p.add(2));
                        let e3_lead = vceqq_u8(v0, b(0xE3));
                        let mark = vandq_u8(e3_lead, vandq_u8(vceqq_u8(v1, b(0x82)), in_range_u8(v2, 0x99, 1)));
                        let mut ok = vorrq_u8(
                            in_range_u8(v0, 0xE4, 5),
                            vorrq_u8(calm_e3_nfd::<COMPAT>(e3_lead, v1, v2), mark),
                        );
                        if !COMPAT {
                            ok = vorrq_u8(ok, vandq_u8(vceqq_u8(v0, b(0xEF)), vcgeq_u8(v1, b(0xB9))));
                        }
                        (vbicq_u8(vcgeq_u8(v0, c0), ok), mark)
                    };
                    let mut pos = *b_pos;
                    let mut prev = *prev_raw;
                    let mut ascii_countdown = 8u32;
                    while pos + 16 <= limit {
                        let p0 = ptr.add(pos);
                        let p1 = ptr.add(pos + 16);
                        let a0 = vld(p0);
                        let a1 = vld(p1);
                        let (bad0_v, mk0_v) = eval_ja(p0, a0);
                        let (bad1_v, mk1_v) = eval_ja(p1, a1);
                        let packed = movemask_16x4_w(bad0_v, bad1_v, mk0_v, mk1_v, w);
                        let bad32 = packed as u32;
                        let mk32 = (packed >> 32) as u32;
                        let entry_clash = if pos != 0 { (mk32 as u16) & (prev >> 13) } else { 0 };
                        if (bad32 | (entry_clash as u32)) != 0 {
                            if (bad32 as u16) == 0 && entry_clash == 0 && ((mk32 as u16) >> 13) == 0 {
                                prev = 0;
                                pos += 16;
                            }
                            break;
                        }
                        prev = 0;
                        pos += if (mk32 >> 29) == 0 { 32 } else { 16 };
                        ascii_countdown -= 1;
                        if ascii_countdown == 0 {
                            ascii_countdown = 8;
                            if is_ascii(vorrq_u8(a0, a1)) {
                                break;
                            }
                        }
                    }
                    *b_pos = pos;
                    *prev_raw = prev;
                }
            } else if lead == 0xCC || lead == 0xC3 || lead == 0xD0 || lead == 0xD1 {
                // Sticky 32 B/iter Latin (`CC` + calm `C3`) / Cyrillic (`D0`/`D1` + `CC`) Already-NFD/NFKD
                // loop (zero `v2` load, single packed `movemask_16x4_w`, single hot-path branch).
                let w = load_bit_weights();
                let eval_lat_ru = |p: *const u8, v0: uint8x16_t| -> (uint8x16_t, uint8x16_t) {
                    let is_cc = vceqq_u8(v0, b(0xCC));
                    let v1 = vld(p.add(1));
                    let ok_c3 = vandq_u8(vceqq_u8(v0, b(0xC3)), vceqq_u8(v1, b(0x9F)));
                    let ok_d0 = vandq_u8(
                        vceqq_u8(v0, b(0xD0)),
                        vbicq_u8(vcgeq_u8(v1, b(0x90)), vceqq_u8(vandq_u8(v1, b(0xDF)), b(0x99))),
                    );
                    let ok_d1 = vandq_u8(vceqq_u8(v0, b(0xD1)), vcltq_u8(v1, b(0x90)));
                    let ok_c2 = if COMPAT {
                        vandq_u8(
                            vceqq_u8(v0, b(0xC2)),
                            vorrq_u8(
                                vcltq_u8(v1, b(0xA0)),
                                vorrq_u8(vceqq_u8(v1, b(0xAB)), vceqq_u8(v1, b(0xBB))),
                            ),
                        )
                    } else {
                        vceqq_u8(v0, b(0xC2))
                    };
                    let ok = vorrq_u8(vorrq_u8(is_cc, ok_c3), vorrq_u8(vorrq_u8(ok_d0, ok_d1), ok_c2));
                    (vbicq_u8(vcgeq_u8(v0, c0), ok), is_cc)
                };
                let mut pos = *b_pos;
                let mut prev = *prev_raw;
                let mut prev_cc = if pos != 0 {
                    (prev >> 14) | (prev >> 13) | (prev >> 12)
                } else {
                    0u16
                };
                let mut need_retract = false;
                let mut ascii_countdown = 1u32;
                while pos + 16 <= limit {
                    let p0 = ptr.add(pos);
                    let p1 = ptr.add(pos + 16);
                    let a0 = vld(p0);
                    let a1 = vld(p1);
                    let (bad0_v, cc0_v) = eval_lat_ru(p0, a0);
                    let (bad1_v, cc1_v) = eval_lat_ru(p1, a1);
                    let packed = movemask_16x4_w(bad0_v, bad1_v, cc0_v, cc1_v, w);
                    let bad32 = packed as u32;
                    let cc32 = (packed >> 32) as u32;
                    // Single 32-bit shift catches adjacent `CC` in `p0`, across `p0|p1`, and in `p1`!
                    let clash = (cc32 & (cc32 << 2)) | (cc32 & (prev_cc as u32));
                    if (bad32 | clash) != 0 {
                        let bad0 = bad32 as u16;
                        let mk0 = cc32 as u16;
                        if bad0 == 0 && (mk0 & (mk0 << 2)) == 0 && (mk0 & prev_cc) == 0 && (mk0 >> 14) == 0 {
                            prev = 0;
                            pos += 16;
                            need_retract = false;
                        }
                        break;
                    }
                    prev = 0;
                    prev_cc = (cc32 >> 30) as u16;
                    need_retract = prev_cc != 0;
                    pos += 32;
                    if cc32 == 0 {
                        ascii_countdown -= 1;
                        if ascii_countdown == 0 {
                            ascii_countdown = 8;
                            if is_ascii(vorrq_u8(a0, a1)) {
                                break;
                            }
                        }
                    }
                }
                if need_retract {
                    pos -= 16;
                }
                *b_pos = pos;
                *prev_raw = prev;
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
            // Arabic (`D8/D9` only): ~2.2x tighter than the combined 5-script filter.
            0xD8 | 0xD9 => scan_sticky_pair(ptr, b_pos, limit, prev_raw, |p, v0| {
                let v1 = vld(p.add(1));
                let d8_ok = vandq_u8(vceqq_u8(v0, b(0xD8)), out_range_u8(v1, 0x90, 10));
                let d9_v1 = if COMPAT {
                    vorrq_u8(vcltq_u8(v1, b(0x8B)), in_range_u8(v1, 0xA0, 15))
                } else {
                    vorrq_u8(out_range_u8(v1, 0x8B, 37), in_range_u8(v1, 0xA0, 15))
                };
                let d9_ok = vandq_u8(vceqq_u8(v0, b(0xD9)), d9_v1);
                vbicq_u8(vcgeq_u8(v0, c0), vorrq_u8(d8_ok, d9_ok))
            }),
            // Persian / Urdu (`D8/D9/DA/DB`).
            0xDB => scan_sticky_pair(ptr, b_pos, limit, prev_raw, |p, v0| {
                let v1 = vld(p.add(1));
                let d8_ok = vandq_u8(vceqq_u8(v0, b(0xD8)), out_range_u8(v1, 0x90, 10));
                let d9_v1 = if COMPAT {
                    vorrq_u8(vcltq_u8(v1, b(0x8B)), in_range_u8(v1, 0xA0, 15))
                } else {
                    vorrq_u8(out_range_u8(v1, 0x8B, 37), in_range_u8(v1, 0xA0, 15))
                };
                let d9_ok = vandq_u8(vceqq_u8(v0, b(0xD9)), d9_v1);
                let db_ok = vandq_u8(vceqq_u8(v0, b(0xDB)), out_range_u8(v1, 0x96, 0x17));
                let ok = vorrq_u8(vorrq_u8(d8_ok, d9_ok), vorrq_u8(vceqq_u8(v0, b(0xDA)), db_ok));
                vbicq_u8(vcgeq_u8(v0, c0), ok)
            }),
            // Greek (`CE/CF` only): ~3.6x tighter than the combined 5-script filter.
            0xCE | 0xCF => scan_sticky_pair(ptr, b_pos, limit, prev_raw, |p, v0| {
                let v1 = vld(p.add(1));
                let ok = if COMPAT {
                    let ce_ok = vandq_u8(vceqq_u8(v0, b(0xCE)), vcgeq_u8(v1, b(0x88)));
                    let cf_ok = vandq_u8(vceqq_u8(v0, b(0xCF)), vcltq_u8(v1, b(0x90)));
                    vorrq_u8(ce_ok, cf_ok)
                } else {
                    let is_ce_cf = vceqq_u8(vandq_u8(v0, b(0xFE)), b(0xCE));
                    let bad_ce87 = vandq_u8(vceqq_u8(v0, b(0xCE)), vceqq_u8(v1, b(0x87)));
                    vbicq_u8(is_ce_cf, bad_ce87)
                };
                vbicq_u8(vcgeq_u8(v0, c0), ok)
            }),
            // Hebrew (`D7` only): ~5x tighter than the combined 5-script filter.
            0xD7 => scan_sticky_pair(ptr, b_pos, limit, prev_raw, |p, v0| {
                let v1 = vld(p.add(1));
                let d7_ok = vandq_u8(vceqq_u8(v0, b(0xD7)), vcgeq_u8(v1, b(0x8A)));
                vbicq_u8(vcgeq_u8(v0, c0), d7_ok)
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

/// Dedicated 64 B/iter Stage-1 `vqtbl4q_u8` loop kept out-of-line from Stage-2 so LLVM holds the
/// 4-register `HOT_LUT` permanently in `v16..v19` with zero stack reloads per iteration.
#[inline(never)]
fn scan_stage1_64<const NFD: bool, const COMPAT: bool>(ptr: *const u8, b_pos: &mut usize, limit: usize) {
    let hot_tbl = load_hot_tbl::<NFD, COMPAT>();
    let c0 = b(0xC0);
    let mut pos = *b_pos;
    let mut ascii_countdown = 8u32;
    unsafe {
        while pos + 48 <= limit {
            let p = ptr.add(pos);
            let a0 = vld(p);
            let a1 = vld(p.add(16));
            let a2 = vld(p.add(32));
            let a3 = vld(p.add(48));
            let ha0 = hot_lead_vec(a0, c0, hot_tbl);
            let ha1 = hot_lead_vec(a1, c0, hot_tbl);
            let ha2 = hot_lead_vec(a2, c0, hot_tbl);
            let ha3 = hot_lead_vec(a3, c0, hot_tbl);
            if !is_zero(vorrq_u8(vorrq_u8(ha0, ha1), vorrq_u8(ha2, ha3))) {
                if is_zero(vorrq_u8(ha0, ha1)) {
                    pos += 32;
                }
                break;
            }
            pos += 64;
            ascii_countdown -= 1;
            if ascii_countdown == 0 {
                ascii_countdown = 8;
                if is_ascii(vorrq_u8(vorrq_u8(a0, a1), vorrq_u8(a2, a3))) {
                    break;
                }
            }
        }
    }
    *b_pos = pos;
}

#[inline(always)]
pub(super) fn find_next_hit<const NFD: bool, const COMPAT: bool>(bytes: &[u8], base: &mut usize, limit: usize) -> u16 {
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
                    scan_stage1_64::<NFD, COMPAT>(ptr, &mut b_pos, limit);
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
                let first_lead = if let Some(tz) = first_hit_16(h0) {
                    *ptr.add(b_pos + tz)
                } else {
                    *ptr.add(b_pos + 16 + first_hit_16(h1).unwrap_or(0))
                };
                if scan_sticky_32::<NFD, COMPAT>(ptr, &mut b_pos, limit, &mut prev_raw, first_lead) {
                    continue;
                }
                let m0 = movemask_16(h0);
                let m1 = movemask_16(h1);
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
