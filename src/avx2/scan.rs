//! AVX2 32-byte Stage-2 calm filters, safe-mark refiners, sticky script loops, and main scanner.

use core::arch::x86_64::*;

use super::*;
use crate::tables::*;

#[derive(Copy, Clone)]
pub(super) struct Stage2Hit32 {
    pub(super) raw: u32,
    long: u32,
    v0: __m256i,
    v1: __m256i,
    v2: __m256i,
}

impl Stage2Hit32 {
    #[inline(always)]
    pub(super) fn empty(v0: __m256i) -> Self {
        Self {
            raw: 0,
            long: 0,
            v0,
            v1: v0,
            v2: v0,
        }
    }
}

/// Shared Emoji (`F0 9F`, `EF B8`) & English (`E2 80`) calm-lane mask for both NFC/NFKC and NFD/NFKD.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn calm_emoji_e2_ef_f0<const COMPAT: bool>(v0: __m256i, v1: __m256i, v2: __m256i) -> __m256i {
    let f0_ok = if COMPAT {
        let f0_9f = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xF0)), _mm256_cmpeq_epi8(v1, b(0x9F)));
        let bad = _mm256_or_si256(in_range_u8(v2, 0x84, 5), _mm256_cmpeq_epi8(v2, b(0xAF)));
        _mm256_andnot_si256(bad, f0_9f)
    } else {
        _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xF0)), _mm256_cmpeq_epi8(v1, b(0x9F)))
    };
    let ef_ok = if COMPAT {
        let lt_a4 = _mm256_andnot_si256(ge_u8(v1, b(0xA4)), b(0xFF));
        let vs = _mm256_and_si256(
            _mm256_cmpeq_epi8(v1, b(0xB8)),
            _mm256_andnot_si256(ge_u8(v2, b(0x90)), b(0xFF)),
        );
        _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), _mm256_or_si256(lt_a4, vs))
    } else {
        let ge_b9 = ge_u8(v1, b(0xB9));
        let vs = _mm256_and_si256(
            _mm256_cmpeq_epi8(v1, b(0xB8)),
            _mm256_andnot_si256(ge_u8(v2, b(0xA0)), b(0xFF)),
        );
        _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), _mm256_or_si256(ge_b9, vs))
    };
    let e2_80 = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xE2)), _mm256_cmpeq_epi8(v1, b(0x80)));
    let e2_ok = if COMPAT {
        let ok = _mm256_or_si256(
            in_range_u8(v2, 0x8B, 5),
            _mm256_or_si256(in_range_u8(v2, 0x92, 4), in_range_u8(v2, 0x98, 11)),
        );
        _mm256_and_si256(e2_80, ok)
    } else {
        _mm256_and_si256(e2_80, out_range_u8(v2, 0x80, 1))
    };
    _mm256_or_si256(f0_ok, _mm256_or_si256(ef_ok, e2_ok))
}

/// Shared 2-byte NFC/NFKC calm-lane mask: Arabic (`D8`/`D9`), Persian/Urdu (`DB`),
/// Greek (`CE`, plus `CF` for NFKC), and Hebrew (`D7`).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn calm_2b_nfc<const COMPAT: bool>(v0: __m256i, v1: __m256i) -> __m256i {
    let d8_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xD8)), out_range_u8(v1, 0x90, 10));
    let d9_calm = if COMPAT {
        _mm256_or_si256(
            _mm256_andnot_si256(ge_u8(v1, b(0x8B)), b(0xFF)),
            in_range_u8(v1, 0xA0, 15),
        )
    } else {
        _mm256_or_si256(out_range_u8(v1, 0x8B, 37), in_range_u8(v1, 0xA0, 15))
    };
    let d9_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xD9)), d9_calm);
    let db_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xDB)), out_range_u8(v1, 0x96, 0x17));
    let d7_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xD7)), ge_u8(v1, b(0x8A)));
    let ce_ok = if COMPAT {
        _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xCE)), ge_u8(v1, b(0x88)))
    } else {
        _mm256_andnot_si256(_mm256_cmpeq_epi8(v1, b(0x87)), _mm256_cmpeq_epi8(v0, b(0xCE)))
    };
    let mut out = _mm256_or_si256(
        _mm256_or_si256(d8_ok, d9_ok),
        _mm256_or_si256(db_ok, _mm256_or_si256(d7_ok, ce_ok)),
    );
    if COMPAT {
        let cf_ok = _mm256_and_si256(
            _mm256_cmpeq_epi8(v0, b(0xCF)),
            _mm256_andnot_si256(ge_u8(v1, b(0x90)), b(0xFF)),
        );
        out = _mm256_or_si256(out, cf_ok);
    }
    out
}

/// Shared `E0` Indic (all 9 scripts + Sinhala) & Thai/Lao NFC/NFKC calm-lane mask.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn calm_e0_nfc<const COMPAT: bool>(e0_lead: __m256i, v1: __m256i, v2: __m256i) -> __m256i {
    let odd_bit = _mm256_cmpeq_epi8(_mm256_and_si256(v1, b(1)), b(1));
    // All 10 Indic/Sinhala even pages `E0 {A4,A6,A8,AA,AC,AE,B0,B2,B4,B6}`.
    let even_ind = _mm256_andnot_si256(odd_bit, in_range_u8(v1, 0xA4, 0x12));
    let even_bad = _mm256_or_si256(
        _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0xBC)), _mm256_cmpeq_epi8(v2, b(0xBE))),
        _mm256_or_si256(
            _mm256_and_si256(
                _mm256_cmpeq_epi8(v1, b(0xA8)),
                _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0xB3)), _mm256_cmpeq_epi8(v2, b(0xB6))),
            ),
            _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xB4)), _mm256_cmpeq_epi8(v2, b(0xBB))),
        ),
    );
    let even_ok = _mm256_andnot_si256(even_bad, even_ind);

    // All 9 Indic odd pages `E0 {A5,A7,A9,AB,AD,AF,B1,B3,B5}`.
    let odd_ind = _mm256_and_si256(odd_bit, in_range_u8(v1, 0xA5, 0x10));
    let lt_8d = _mm256_andnot_si256(
        _mm256_or_si256(
            ge_u8(v2, b(0x8D)),
            _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xB3)), _mm256_cmpeq_epi8(v2, b(0x82))),
        ),
        b(0xFF),
    );
    let ge_a0 = _mm256_andnot_si256(
        _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xA7)), _mm256_cmpeq_epi8(v2, b(0xBE))),
        ge_u8(v2, b(0xA0)),
    );
    let odd_ok = _mm256_and_si256(
        odd_ind,
        _mm256_or_si256(lt_8d, _mm256_or_si256(in_range_u8(v2, 0x8E, 2), ge_a0)),
    );

    // Sinhala `E0 B7` (only `8A, 8F, 9F` are hot).
    let si_bad = _mm256_or_si256(
        _mm256_cmpeq_epi8(v2, b(0x8A)),
        _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0x8F)), _mm256_cmpeq_epi8(v2, b(0x9F))),
    );
    let si_ok = _mm256_andnot_si256(si_bad, _mm256_cmpeq_epi8(v1, b(0xB7)));

    // Thai (`B8/B9`) & Lao (`BA/BB`).
    let v1_tl = _mm256_and_si256(v1, b(0xFD));
    let tl_even_bad = if COMPAT {
        _mm256_or_si256(in_range_u8(v2, 0xB8, 2), _mm256_cmpeq_epi8(v2, b(0xB3)))
    } else {
        in_range_u8(v2, 0xB8, 2)
    };
    let tl_even = _mm256_andnot_si256(tl_even_bad, _mm256_cmpeq_epi8(v1_tl, b(0xB8)));
    let tl_odd_bad = if COMPAT {
        _mm256_or_si256(
            in_range_u8(v2, 0x88, 3),
            _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xBB)), in_range_u8(v2, 0x9C, 1)),
        )
    } else {
        in_range_u8(v2, 0x88, 3)
    };
    let tl_odd = _mm256_andnot_si256(tl_odd_bad, _mm256_cmpeq_epi8(v1_tl, b(0xB9)));

    _mm256_and_si256(
        e0_lead,
        _mm256_or_si256(
            _mm256_or_si256(even_ok, odd_ok),
            _mm256_or_si256(si_ok, _mm256_or_si256(tl_even, tl_odd)),
        ),
    )
}

/// Shared `E1` NFC/NFKC calm-lane mask: Myanmar (`80..81`), Georgian (`82..83`),
/// Ethiopic/Amharic (`88..8D`), Khmer (`9E..9F`), and Vietnamese (`B8..BB`).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn calm_e1_nfc<const COMPAT: bool>(e1_lead: __m256i, v1: __m256i, v2: __m256i) -> __m256i {
    // 100% calm pages in NFC & NFKC: `81` (Myanmar), `88..8C` (Ethiopic), `9E` (Khmer), `B8..BB` (Vietnamese; NFKC != BA {9A,9B}).
    let my_80_bad = _mm256_or_si256(
        _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0xAE)), _mm256_cmpeq_epi8(v2, b(0xB7))),
        in_range_u8(v2, 0xB9, 1),
    );
    let my = _mm256_or_si256(
        _mm256_andnot_si256(my_80_bad, _mm256_cmpeq_epi8(v1, b(0x80))),
        _mm256_cmpeq_epi8(v1, b(0x81)),
    );
    let ka_83 = if COMPAT {
        _mm256_andnot_si256(_mm256_cmpeq_epi8(v2, b(0xBC)), _mm256_cmpeq_epi8(v1, b(0x83)))
    } else {
        _mm256_cmpeq_epi8(v1, b(0x83))
    };
    let ka = _mm256_or_si256(
        _mm256_andnot_si256(_mm256_cmpeq_epi8(v2, b(0x8D)), _mm256_cmpeq_epi8(v1, b(0x82))),
        ka_83,
    );
    let am = _mm256_or_si256(
        in_range_u8(v1, 0x88, 4),
        _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x8D)), out_range_u8(v2, 0x9D, 2)),
    );
    let km = _mm256_or_si256(
        _mm256_cmpeq_epi8(v1, b(0x9E)),
        _mm256_andnot_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0x92)), _mm256_cmpeq_epi8(v2, b(0x9D))),
            _mm256_cmpeq_epi8(v1, b(0x9F)),
        ),
    );
    let vi = if COMPAT {
        _mm256_andnot_si256(
            _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xBA)), in_range_u8(v2, 0x9A, 1)),
            in_range_u8(v1, 0xB8, 3),
        )
    } else {
        in_range_u8(v1, 0xB8, 3)
    };
    _mm256_and_si256(
        e1_lead,
        _mm256_or_si256(_mm256_or_si256(my, ka), _mm256_or_si256(am, _mm256_or_si256(km, vi))),
    )
}

/// Shared Japanese (`E3`) NFC/NFKC calm-lane mask (given `e3_lead = cmpeq(v0, 0xE3)`).
#[inline(always)]
#[target_feature(enable = "avx2")]
pub(super) fn calm_e3_nfc<const COMPAT: bool>(e3_lead: __m256i, v1: __m256i, v2: __m256i) -> __m256i {
    if COMPAT {
        let p80 = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x80)), in_range_u8(v2, 0x81, 0x28));
        let p81 = _mm256_cmpeq_epi8(v1, b(0x81));
        let p82 = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x82)), out_range_u8(v2, 0x99, 6));
        let p83 = _mm256_andnot_si256(_mm256_cmpeq_epi8(v2, b(0xBF)), _mm256_cmpeq_epi8(v1, b(0x83)));
        let p90 = ge_u8(v1, b(0x90));
        _mm256_and_si256(
            e3_lead,
            _mm256_or_si256(
                p80,
                _mm256_or_si256(p81, _mm256_or_si256(p82, _mm256_or_si256(p83, p90))),
            ),
        )
    } else {
        let bad80 = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x80)), in_range_u8(v2, 0xAA, 5));
        let bad82 = _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x82)), in_range_u8(v2, 0x99, 1));
        _mm256_andnot_si256(_mm256_or_si256(bad80, bad82), e3_lead)
    }
}

/// Shared Latin NFKC (`C4`/`C5`) calm-lane mask.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn calm_c4_c5_nfkc(v0: __m256i, v1: __m256i) -> __m256i {
    let c4_ok = _mm256_and_si256(
        _mm256_cmpeq_epi8(v0, b(0xC4)),
        _mm256_andnot_si256(ge_u8(v1, b(0xB2)), b(0xFF)),
    );
    let c5_bad = _mm256_or_si256(
        _mm256_cmpeq_epi8(v1, b(0x80)),
        _mm256_or_si256(_mm256_cmpeq_epi8(v1, b(0x89)), _mm256_cmpeq_epi8(v1, b(0xBF))),
    );
    let c5_ok = _mm256_andnot_si256(c5_bad, _mm256_cmpeq_epi8(v0, b(0xC5)));
    _mm256_or_si256(c4_ok, c5_ok)
}

/// Stage-2 AVX2 calm filter for NFC (`COMPAT == false`) and NFKC (`COMPAT == true`).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn stage2_nfc_32<const COMPAT: bool>(v0: __m256i, p: *const u8, hot_mask: u32) -> Stage2Hit32 {
    // SAFETY: caller guarantees `p + 34 <= bytes.as_ptr() + bytes.len()`.
    let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
    // For lead bytes `0xC0..=0xFF` selected by `hot_mask`, bit 5 distinguishes `>= 0xE0`.
    let long = (_mm256_movemask_epi8(_mm256_slli_epi16::<2>(v0)) as u32) & hot_mask;
    let mut calm_mask = 0u32;

    if (hot_mask & !long) != 0 {
        let mut c2 = calm_2b_nfc::<COMPAT>(v0, v1);
        if COMPAT {
            let c2_lead = _mm256_cmpeq_epi8(v0, b(0xC2));
            let c2_ok = _mm256_or_si256(
                _mm256_andnot_si256(ge_u8(v1, b(0xA0)), b(0xFF)),
                _mm256_or_si256(_mm256_cmpeq_epi8(v1, b(0xAB)), _mm256_cmpeq_epi8(v1, b(0xBB))),
            );
            c2 = _mm256_or_si256(
                c2,
                _mm256_or_si256(_mm256_and_si256(c2_lead, c2_ok), calm_c4_c5_nfkc(v0, v1)),
            );
        }
        calm_mask |= _mm256_movemask_epi8(c2) as u32;
        if long == 0 {
            return Stage2Hit32 {
                raw: hot_mask & !calm_mask,
                long: 0,
                v0,
                v1,
                v2: v0,
            };
        }
    }

    let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };

    // Fast Indic / Sinhala / Thai / Lao (`E0`) branch: if all 3/4-byte hot leads are `E0`, skip rest.
    let e0_lead = _mm256_cmpeq_epi8(v0, b(0xE0));
    let e0_mask = (_mm256_movemask_epi8(e0_lead) as u32) & long;
    let mut c3 = _mm256_setzero_si256();
    if e0_mask != 0 {
        c3 = calm_e0_nfc::<COMPAT>(e0_lead, v1, v2);
        if e0_mask == long {
            calm_mask |= _mm256_movemask_epi8(c3) as u32;
            return Stage2Hit32 {
                raw: hot_mask & !calm_mask,
                long,
                v0,
                v1,
                v2,
            };
        }
    }

    // Fast `E1` branch (Vietnamese, Georgian, Ethiopic, Myanmar, Khmer).
    let e1_lead = _mm256_cmpeq_epi8(v0, b(0xE1));
    let e1_mask = (_mm256_movemask_epi8(e1_lead) as u32) & long;
    if e1_mask != 0 {
        c3 = _mm256_or_si256(c3, calm_e1_nfc::<COMPAT>(e1_lead, v1, v2));
        if (e0_mask | e1_mask) == long {
            calm_mask |= _mm256_movemask_epi8(c3) as u32;
            return Stage2Hit32 {
                raw: hot_mask & !calm_mask,
                long,
                v0,
                v1,
                v2,
            };
        }
    }

    c3 = _mm256_or_si256(c3, _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEA)), ge_u8(v1, b(0xB0))));
    c3 = _mm256_or_si256(c3, calm_emoji_e2_ef_f0::<COMPAT>(v0, v1, v2));

    let e3_lead = _mm256_cmpeq_epi8(v0, b(0xE3));
    if (_mm256_movemask_epi8(e3_lead) as u32 & long) != 0 {
        c3 = _mm256_or_si256(c3, calm_e3_nfc::<COMPAT>(e3_lead, v1, v2));
    }

    calm_mask |= _mm256_movemask_epi8(c3) as u32;
    Stage2Hit32 {
        raw: hot_mask & !calm_mask,
        long,
        v0,
        v1,
        v2,
    }
}

/// Shared Japanese (`E3`) NFD/NFKD calm-lane mask (given `e3_lead = cmpeq(v0, 0xE3)`):
/// clears `E3 80 80/81..A9`, `E3 >= 90`, all unvoiced Hiragana & Katakana via 2× `vpshufb` on
/// `KANA_VOICED_64`, and the calm tails `E3 82 80..98 != 94` and `E3 83 A0..BD != {B4, B7..BA}`.
#[inline(always)]
#[target_feature(enable = "avx2")]
pub(super) fn calm_e3_nfd<const COMPAT: bool>(e3_lead: __m256i, v1: __m256i, v2: __m256i) -> __m256i {
    let p80 = _mm256_and_si256(
        _mm256_cmpeq_epi8(v1, b(0x80)),
        if COMPAT {
            in_range_u8(v2, 0x81, 0x28)
        } else {
            in_range_u8(v2, 0x80, 0x29)
        },
    );
    let p90 = ge_u8(v1, b(0x90));
    let is_81 = _mm256_cmpeq_epi8(v1, b(0x81));
    let is_82 = _mm256_cmpeq_epi8(v1, b(0x82));
    let is_83 = _mm256_cmpeq_epi8(v1, b(0x83));
    let ge_a0 = ge_u8(v2, b(0xA0));
    let is_kana_64 = _mm256_or_si256(
        is_81,
        _mm256_or_si256(_mm256_and_si256(is_82, ge_a0), _mm256_andnot_si256(ge_a0, is_83)),
    );
    let flip = _mm256_slli_epi16(_mm256_and_si256(v1, b(2)), 4);
    let h = _mm256_and_si256(_mm256_xor_si256(v2, flip), b(0x3F));
    let bval = _mm256_shuffle_epi8(
        hot_table_8b(KANA_VOICED_64),
        _mm256_and_si256(_mm256_srli_epi16(h, 3), b(7)),
    );
    let bmsk = _mm256_shuffle_epi8(bit_lut(), _mm256_and_si256(h, b(7)));
    let unvoiced = _mm256_cmpeq_epi8(_mm256_and_si256(bval, bmsk), _mm256_setzero_si256());
    let kana_64_ok = _mm256_and_si256(is_kana_64, unvoiced);
    let p82_tail = _mm256_and_si256(
        is_82,
        _mm256_andnot_si256(_mm256_cmpeq_epi8(v2, b(0x94)), in_range_u8(v2, 0x80, 0x18)),
    );
    let p83_bad = _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0xB4)), in_range_u8(v2, 0xB7, 3));
    let p83_tail = _mm256_and_si256(is_83, _mm256_andnot_si256(p83_bad, in_range_u8(v2, 0xA0, 0x1D)));
    _mm256_and_si256(
        e3_lead,
        _mm256_or_si256(
            _mm256_or_si256(p80, p90),
            _mm256_or_si256(kana_64_ok, _mm256_or_si256(p82_tail, p83_tail)),
        ),
    )
}

/// Stage-2 AVX2 calm filter for NFD (`COMPAT == false`) and NFKD (`COMPAT == true`).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn stage2_nfd_32<const COMPAT: bool>(v0: __m256i, p: *const u8, hot_mask: u32) -> Stage2Hit32 {
    // SAFETY: caller guarantees `p + 34 <= bytes.as_ptr() + bytes.len()`.
    let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
    // For lead bytes `0xC0..=0xFF` selected by `hot_mask`, bit 5 distinguishes `>= 0xE0`.
    let long = (_mm256_movemask_epi8(_mm256_slli_epi16::<2>(v0)) as u32) & hot_mask;
    let mut calm_mask = 0u32;

    if (hot_mask & !long) != 0 {
        let d0_ok = _mm256_and_si256(
            _mm256_cmpeq_epi8(v0, b(0xD0)),
            _mm256_andnot_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(v1, b(0xDF)), b(0x99)),
                ge_u8(v1, b(0x90)),
            ),
        );
        let d1_ok = _mm256_and_si256(
            _mm256_cmpeq_epi8(v0, b(0xD1)),
            _mm256_andnot_si256(ge_u8(v1, b(0x90)), b(0xFF)),
        );
        let d8_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xD8)), ge_u8(v1, b(0xA7)));
        let d9_ok = _mm256_and_si256(
            _mm256_cmpeq_epi8(v0, b(0xD9)),
            _mm256_andnot_si256(ge_u8(v1, b(0x8B)), b(0xFF)),
        );
        let d7_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xD7)), ge_u8(v1, b(0x8A)));
        let db_ok = _mm256_and_si256(
            _mm256_cmpeq_epi8(v0, b(0xDB)),
            _mm256_or_si256(in_range_u8(v1, 0x83, 0x0F), ge_u8(v1, b(0xAE))),
        );
        let ce_ok = _mm256_and_si256(
            _mm256_cmpeq_epi8(v0, b(0xCE)),
            _mm256_or_si256(in_range_u8(v1, 0x91, 0x18), ge_u8(v1, b(0xB1))),
        );
        let cf_ok = _mm256_and_si256(
            _mm256_cmpeq_epi8(v0, b(0xCF)),
            _mm256_andnot_si256(ge_u8(v1, b(0x8A)), b(0xFF)),
        );
        let mut c2 = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(d0_ok, d1_ok), _mm256_or_si256(d8_ok, d9_ok)),
            _mm256_or_si256(_mm256_or_si256(d7_ok, db_ok), _mm256_or_si256(ce_ok, cf_ok)),
        );
        if COMPAT {
            let c2_ok = _mm256_and_si256(
                _mm256_cmpeq_epi8(v0, b(0xC2)),
                _mm256_or_si256(
                    _mm256_andnot_si256(ge_u8(v1, b(0xA0)), b(0xFF)),
                    _mm256_or_si256(_mm256_cmpeq_epi8(v1, b(0xAB)), _mm256_cmpeq_epi8(v1, b(0xBB))),
                ),
            );
            c2 = _mm256_or_si256(c2, c2_ok);
        }
        calm_mask |= _mm256_movemask_epi8(c2) as u32;
        if long == 0 {
            return Stage2Hit32 {
                raw: hot_mask & !calm_mask,
                long: 0,
                v0,
                v1,
                v2: v0,
            };
        }
    }

    let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };

    // Fast Indic / Sinhala / Thai / Lao (`E0`) branch: if all 3/4-byte hot leads are `E0`, skip rest.
    let e0_lead = _mm256_cmpeq_epi8(v0, b(0xE0));
    let e0_mask = (_mm256_movemask_epi8(e0_lead) as u32) & long;
    let mut c3 = _mm256_setzero_si256();
    if e0_mask != 0 {
        let odd_bit = _mm256_cmpeq_epi8(_mm256_and_si256(v1, b(1)), b(1));
        let even_ind = _mm256_andnot_si256(odd_bit, in_range_u8(v1, 0xA6, 0x10));
        let even_bad = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0xBC)), _mm256_cmpeq_epi8(v2, b(0xBE))),
            _mm256_or_si256(
                _mm256_and_si256(
                    _mm256_cmpeq_epi8(v1, b(0xA8)),
                    _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0xB3)), _mm256_cmpeq_epi8(v2, b(0xB6))),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xB4)), _mm256_cmpeq_epi8(v2, b(0xBB))),
                    _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xAE)), _mm256_cmpeq_epi8(v2, b(0x94))),
                ),
            ),
        );
        let hi_a4_bad = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0xA9)), _mm256_cmpeq_epi8(v2, b(0xB1))),
            _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0xB4)), _mm256_cmpeq_epi8(v2, b(0xBC))),
        );
        let even_ok = _mm256_or_si256(
            _mm256_andnot_si256(even_bad, even_ind),
            _mm256_andnot_si256(hi_a4_bad, _mm256_cmpeq_epi8(v1, b(0xA4))),
        );

        let odd_ind = _mm256_and_si256(odd_bit, in_range_u8(v1, 0xA5, 0x10));
        let mid_ok = _mm256_andnot_si256(
            _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xB3)), _mm256_cmpeq_epi8(v2, b(0x82))),
            in_range_u8(v2, 0x81, 5),
        );
        let ge_a0 = _mm256_andnot_si256(
            _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xA7)), _mm256_cmpeq_epi8(v2, b(0xBE))),
            ge_u8(v2, b(0xA0)),
        );
        let odd_ok = _mm256_and_si256(
            odd_ind,
            _mm256_or_si256(mid_ok, _mm256_or_si256(in_range_u8(v2, 0x8E, 2), ge_a0)),
        );
        let hi_a5_ex = _mm256_andnot_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0x8D)), in_range_u8(v2, 0x91, 14)),
            _mm256_cmpeq_epi8(v1, b(0xA5)),
        );
        let ta_af_ex = _mm256_andnot_si256(in_range_u8(v2, 0x8A, 3), _mm256_cmpeq_epi8(v1, b(0xAF)));

        let v1_tl = _mm256_and_si256(v1, b(0xFD));
        let tl_even_bad = if COMPAT {
            _mm256_or_si256(in_range_u8(v2, 0xB8, 2), _mm256_cmpeq_epi8(v2, b(0xB3)))
        } else {
            in_range_u8(v2, 0xB8, 2)
        };
        let tl_even = _mm256_andnot_si256(tl_even_bad, _mm256_cmpeq_epi8(v1_tl, b(0xB8)));
        let tl_odd_bad = if COMPAT {
            _mm256_or_si256(
                in_range_u8(v2, 0x88, 3),
                _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0xBB)), in_range_u8(v2, 0x9C, 1)),
            )
        } else {
            in_range_u8(v2, 0x88, 3)
        };
        let tl_odd = _mm256_andnot_si256(tl_odd_bad, _mm256_cmpeq_epi8(v1_tl, b(0xB9)));

        c3 = _mm256_and_si256(
            e0_lead,
            _mm256_or_si256(
                _mm256_or_si256(even_ok, _mm256_or_si256(odd_ok, _mm256_or_si256(hi_a5_ex, ta_af_ex))),
                _mm256_or_si256(tl_even, tl_odd),
            ),
        );
        if e0_mask == long {
            calm_mask |= _mm256_movemask_epi8(c3) as u32;
            return Stage2Hit32 {
                raw: hot_mask & !calm_mask,
                long,
                v0,
                v1,
                v2,
            };
        }
    }

    // Hangul Jamo `E1 84..87` + Georgian `E1 82..83` + Ethiopic `E1 88..8D` + Khmer `E1 9E..9F` + Myanmar `E1 80..81`.
    let e1_lead = _mm256_cmpeq_epi8(v0, b(0xE1));
    if (_mm256_movemask_epi8(e1_lead) as u32 & long) != 0 {
        let jamo = in_range_u8(v1, 0x84, 3);
        let my_80_bad = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0xA6)), _mm256_cmpeq_epi8(v2, b(0xAE))),
            _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0xB7)), in_range_u8(v2, 0xB9, 1)),
        );
        let my = _mm256_or_si256(
            _mm256_andnot_si256(my_80_bad, _mm256_cmpeq_epi8(v1, b(0x80))),
            _mm256_cmpeq_epi8(v1, b(0x81)),
        );
        let ka_83 = if COMPAT {
            _mm256_andnot_si256(_mm256_cmpeq_epi8(v2, b(0xBC)), _mm256_cmpeq_epi8(v1, b(0x83)))
        } else {
            _mm256_cmpeq_epi8(v1, b(0x83))
        };
        let ka = _mm256_or_si256(
            _mm256_andnot_si256(_mm256_cmpeq_epi8(v2, b(0x8D)), _mm256_cmpeq_epi8(v1, b(0x82))),
            ka_83,
        );
        let am = _mm256_or_si256(
            in_range_u8(v1, 0x88, 4),
            _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x8D)), out_range_u8(v2, 0x9D, 2)),
        );
        let km = _mm256_or_si256(
            _mm256_cmpeq_epi8(v1, b(0x9E)),
            _mm256_andnot_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(v2, b(0x92)), _mm256_cmpeq_epi8(v2, b(0x9D))),
                _mm256_cmpeq_epi8(v1, b(0x9F)),
            ),
        );
        c3 = _mm256_or_si256(
            c3,
            _mm256_and_si256(
                e1_lead,
                _mm256_or_si256(jamo, _mm256_or_si256(_mm256_or_si256(my, ka), _mm256_or_si256(am, km))),
            ),
        );
    }
    let e3_lead = _mm256_cmpeq_epi8(v0, b(0xE3));
    let e3_ok = if (_mm256_movemask_epi8(e3_lead) as u32 & long) != 0 {
        calm_e3_nfd::<COMPAT>(e3_lead, v1, v2)
    } else {
        _mm256_setzero_si256()
    };
    c3 = _mm256_or_si256(c3, _mm256_or_si256(calm_emoji_e2_ef_f0::<COMPAT>(v0, v1, v2), e3_ok));

    calm_mask |= _mm256_movemask_epi8(c3) as u32;
    Stage2Hit32 {
        raw: hot_mask & !calm_mask,
        long,
        v0,
        v1,
        v2,
    }
}

/// 32-byte AVX2 port of `filter_safe_e0_hits` (all 9 Indic viramas, 4 Indic `ā` vowel signs,
/// 7 Indic nuktas + Malayalam `BB/BC`, Sinhala, Thai/Lao, Khmer COENG, Myanmar).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn filter_safe_e0_hits_avx2(ptr: *const u8, base: usize, h: &Stage2Hit32, prev_raw: u32, next_raw: u32) -> u32 {
    let hit = h.raw;
    if base < 3 {
        return hit;
    }
    let e0_hit = hit & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(h.v0, b(0xE0))) as u32);
    let e1_hit = hit & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(h.v0, b(0xE1))) as u32);
    if (e0_hit | e1_hit) == 0 {
        return hit;
    }

    // SAFETY: `base >= 3` and `base + 32 <= bytes.len()`.
    let (pm3, pm2, pm1) = unsafe {
        let p = ptr.add(base);
        (
            _mm256_loadu_si256(p.sub(3).cast()),
            _mm256_loadu_si256(p.sub(2).cast()),
            _mm256_loadu_si256(p.sub(1).cast()),
        )
    };

    let prev_adj = (hit << 2) | (hit << 3) | (hit << 4) | (prev_raw >> 30) | (prev_raw >> 29) | (prev_raw >> 28);
    let next_adj = (hit >> 3) | (next_raw << 29);
    let mut rem_all = hit;

    if e0_hit != 0 {
        let start_ok = e0_hit & !prev_adj;
        let iso = start_ok & !next_adj;
        let prev_ascii = start_ok & (!(_mm256_movemask_epi8(pm1) as u32));
        let prev_e0 = start_ok & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(pm3, b(0xE0))) as u32);
        let mut rem_e0 = e0_hit;

        let odd_bit = _mm256_cmpeq_epi8(_mm256_and_si256(h.v1, b(1)), b(1));

        // 1. All 9 Indic viramas `E0 {A5,A7,A9,AB,AD,AF,B1,B3,B5} 8D`.
        let ind_v = iso
            & (_mm256_movemask_epi8(_mm256_and_si256(
                _mm256_and_si256(odd_bit, in_range_u8(h.v1, 0xA5, 0x10)),
                _mm256_cmpeq_epi8(h.v2, b(0x8D)),
            )) as u32);
        if ind_v != 0 {
            let same_even =
                prev_e0 & ind_v & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(pm2, _mm256_sub_epi8(h.v1, b(1)))) as u32);
            let bad_d = same_even
                & (_mm256_movemask_epi8(_mm256_or_si256(
                    _mm256_and_si256(
                        _mm256_cmpeq_epi8(pm2, b(0xA4)),
                        _mm256_or_si256(
                            _mm256_cmpeq_epi8(pm1, b(0xA9)),
                            _mm256_or_si256(_mm256_cmpeq_epi8(pm1, b(0xB1)), _mm256_cmpeq_epi8(pm1, b(0xB4))),
                        ),
                    ),
                    _mm256_and_si256(_mm256_cmpeq_epi8(pm2, b(0xAE)), _mm256_cmpeq_epi8(pm1, b(0x94))),
                )) as u32);
            rem_e0 &= !(ind_v & (prev_ascii | (same_even & !bad_d)));
        }

        // 2. 4 Indic `ā` vowel signs `E0 {A6,AC,AE,B4} BE`.
        if rem_e0 != 0 {
            let ind_aa = iso
                & rem_e0
                & (_mm256_movemask_epi8(_mm256_and_si256(
                    _mm256_cmpeq_epi8(h.v2, b(0xBE)),
                    _mm256_or_si256(
                        _mm256_or_si256(_mm256_cmpeq_epi8(h.v1, b(0xA6)), _mm256_cmpeq_epi8(h.v1, b(0xAC))),
                        _mm256_or_si256(_mm256_cmpeq_epi8(h.v1, b(0xAE)), _mm256_cmpeq_epi8(h.v1, b(0xB4))),
                    ),
                )) as u32);
            if ind_aa != 0 {
                let same_even = prev_e0 & ind_aa & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(pm2, h.v1)) as u32);
                let bad_ta = same_even
                    & (_mm256_movemask_epi8(_mm256_and_si256(
                        _mm256_cmpeq_epi8(pm2, b(0xAE)),
                        _mm256_or_si256(_mm256_cmpeq_epi8(pm1, b(0x92)), _mm256_cmpeq_epi8(pm1, b(0x94))),
                    )) as u32);
                rem_e0 &= !(ind_aa & (prev_ascii | (same_even & !bad_ta)));
            }
        }

        // 3. All 7 Indic nuktas (`E0 {A4..B2} BC`) + Malayalam `E0 B4 {BB,BC}`.
        if rem_e0 != 0 {
            let even_ind = _mm256_andnot_si256(odd_bit, in_range_u8(h.v1, 0xA4, 0x10));
            let ind_nk = iso
                & rem_e0
                & (_mm256_movemask_epi8(_mm256_or_si256(
                    _mm256_and_si256(even_ind, _mm256_cmpeq_epi8(h.v2, b(0xBC))),
                    _mm256_and_si256(_mm256_cmpeq_epi8(h.v1, b(0xB4)), _mm256_cmpeq_epi8(h.v2, b(0xBB))),
                )) as u32);
            if ind_nk != 0 {
                let same_even = prev_e0 & ind_nk & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(pm2, h.v1)) as u32);
                let bad_hi = same_even
                    & (_mm256_movemask_epi8(_mm256_and_si256(
                        _mm256_cmpeq_epi8(pm2, b(0xA4)),
                        _mm256_or_si256(
                            in_range_u8(pm1, 0xA8, 1),
                            _mm256_or_si256(in_range_u8(pm1, 0xB0, 1), in_range_u8(pm1, 0xB3, 1)),
                        ),
                    )) as u32);
                rem_e0 &= !(ind_nk & (prev_ascii | (same_even & !bad_hi)));
            }
        }

        // 4. Sinhala `E0 B7 {8A,8F,9F}` after inert `E0 B6 xx` or ASCII.
        if rem_e0 != 0 {
            let si_m = iso
                & rem_e0
                & (_mm256_movemask_epi8(_mm256_and_si256(
                    _mm256_cmpeq_epi8(h.v1, b(0xB7)),
                    _mm256_or_si256(
                        _mm256_cmpeq_epi8(h.v2, b(0x8A)),
                        _mm256_or_si256(_mm256_cmpeq_epi8(h.v2, b(0x8F)), _mm256_cmpeq_epi8(h.v2, b(0x9F))),
                    ),
                )) as u32);
            if si_m != 0 {
                let prev_b6 = prev_e0 & si_m & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(pm2, b(0xB6))) as u32);
                rem_e0 &= !(si_m & (prev_ascii | prev_b6));
            }
        }

        // 5. Thai (`E0 B8/B9`) & Lao (`E0 BA/BB`): isolated + ordered 2-mark clusters.
        if rem_e0 != 0 {
            let v1_m = _mm256_and_si256(h.v1, b(0xFD));
            let tl_lo = rem_e0
                & (_mm256_movemask_epi8(_mm256_and_si256(
                    _mm256_cmpeq_epi8(v1_m, b(0xB8)),
                    in_range_u8(h.v2, 0xB8, 2),
                )) as u32);
            let tl_hi = rem_e0
                & (_mm256_movemask_epi8(_mm256_and_si256(
                    _mm256_cmpeq_epi8(v1_m, b(0xB9)),
                    in_range_u8(h.v2, 0x88, 3),
                )) as u32);
            if (tl_lo | tl_hi) != 0 {
                let prev_tl = prev_ascii
                    | (prev_e0
                        & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(
                            _mm256_and_si256(pm2, b(0xFE)),
                            _mm256_and_si256(h.v1, b(0xFE)),
                        )) as u32));
                let mut ok_tl = (tl_lo | tl_hi) & iso & prev_tl;
                let is_lao = (tl_lo | tl_hi)
                    & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(h.v1, b(2)), b(2))) as u32);
                let th_pair =
                    (tl_lo & !is_lao) & start_ok & prev_tl & ((tl_hi & !is_lao) >> 3) & !(hit >> 6) & 0x03FF_FFFFu32;
                let lo_pair =
                    (tl_lo & is_lao) & start_ok & prev_tl & ((tl_hi & is_lao) >> 3) & !(hit >> 6) & 0x03FF_FFFFu32;
                let pair = th_pair | lo_pair;
                ok_tl |= pair | (pair << 3);
                rem_e0 &= !ok_tl;
            }
        }

        rem_all = (rem_all & !e0_hit) | rem_e0;
    }

    if e1_hit != 0 {
        let start_ok = e1_hit & !prev_adj;
        let iso = start_ok & !next_adj;
        let prev_ascii = start_ok & (!(_mm256_movemask_epi8(pm1) as u32));
        let prev_e1 = start_ok & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(pm3, b(0xE1))) as u32);
        let mut rem_e1 = e1_hit;

        // 6. Khmer COENG `E1 9F 92`.
        let km = iso
            & (_mm256_movemask_epi8(_mm256_and_si256(
                _mm256_cmpeq_epi8(h.v1, b(0x9F)),
                _mm256_cmpeq_epi8(h.v2, b(0x92)),
            )) as u32);
        if km != 0 {
            let prev_km = prev_e1
                & km
                & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(pm2, b(0xFE)), b(0x9E))) as u32);
            rem_e1 &= !(km & (prev_ascii | prev_km));
        }

        // 7. Myanmar `E1 80 {B7,B9,BA}`: isolated + ordered 2-mark clusters.
        if rem_e1 != 0 {
            let m80 = _mm256_cmpeq_epi8(h.v1, b(0x80));
            let my_lo = rem_e1 & (_mm256_movemask_epi8(_mm256_and_si256(m80, _mm256_cmpeq_epi8(h.v2, b(0xB7)))) as u32);
            let my_hi = rem_e1 & (_mm256_movemask_epi8(_mm256_and_si256(m80, in_range_u8(h.v2, 0xB9, 1))) as u32);
            let my_any = my_lo | my_hi;
            if my_any != 0 {
                let p80 = prev_e1 & my_any & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(pm2, b(0x80))) as u32);
                let p81 = prev_e1 & my_any & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(pm2, b(0x81))) as u32);
                let bad_a6 = p80 & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(pm1, b(0xA6))) as u32);
                let prev_my = prev_ascii | (p80 & !bad_a6) | p81;
                let mut ok_my = my_any & iso & prev_my;
                let pair = my_any & start_ok & prev_my & (my_hi >> 3) & !(hit >> 6) & 0x03FF_FFFFu32;
                ok_my |= pair | (pair << 3);
                rem_e1 &= !ok_my;
            }
        }

        rem_all = (rem_all & !e1_hit) | rem_e1;
    }

    rem_all
}

/// Clears isolated pure `!has_decomp` NFD/NFKD marks (`CC 80..BF`, `E3 82 99..9A`, all 9 Indic
/// viramas, 7 Indic nuktas + Malayalam `BB/BC`, Sinhala `0DCA`, Thai/Lao + 2-mark clusters,
/// Khmer COENG, Myanmar + 2-mark clusters).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn filter_safe_nfd_marks_avx2(ptr: *const u8, base: usize, h: &Stage2Hit32, prev_raw: u32, next_raw: u32) -> u32 {
    let hit = h.raw;
    let cc_mark = hit & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(h.v0, b(0xCC))) as u32);
    let mut pure_mark = cc_mark;
    let mut tl_lo = 0u32;
    let mut tl_hi = 0u32;
    let mut my_any = 0u32;
    let mut my_hi = 0u32;

    if (hit & h.long) != 0 {
        let e3_m = hit
            & (_mm256_movemask_epi8(_mm256_and_si256(
                _mm256_and_si256(_mm256_cmpeq_epi8(h.v0, b(0xE3)), _mm256_cmpeq_epi8(h.v1, b(0x82))),
                in_range_u8(h.v2, 0x99, 1),
            )) as u32);
        pure_mark |= e3_m;

        let e0_hit = hit & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(h.v0, b(0xE0))) as u32);
        if e0_hit != 0 {
            let odd_bit = _mm256_cmpeq_epi8(_mm256_and_si256(h.v1, b(1)), b(1));
            let ind_v = _mm256_and_si256(
                _mm256_and_si256(odd_bit, in_range_u8(h.v1, 0xA5, 0x10)),
                _mm256_cmpeq_epi8(h.v2, b(0x8D)),
            );
            let ind_nk = _mm256_and_si256(
                _mm256_andnot_si256(odd_bit, in_range_u8(h.v1, 0xA4, 0x10)),
                _mm256_cmpeq_epi8(h.v2, b(0xBC)),
            );
            let ind_ex = _mm256_or_si256(
                _mm256_and_si256(_mm256_cmpeq_epi8(h.v1, b(0xB4)), _mm256_cmpeq_epi8(h.v2, b(0xBB))),
                _mm256_and_si256(_mm256_cmpeq_epi8(h.v1, b(0xB7)), _mm256_cmpeq_epi8(h.v2, b(0x8A))),
            );
            let v1_m = _mm256_and_si256(h.v1, b(0xFD));
            tl_lo = e0_hit
                & (_mm256_movemask_epi8(_mm256_and_si256(
                    _mm256_cmpeq_epi8(v1_m, b(0xB8)),
                    in_range_u8(h.v2, 0xB8, 2),
                )) as u32);
            tl_hi = e0_hit
                & (_mm256_movemask_epi8(_mm256_and_si256(
                    _mm256_cmpeq_epi8(v1_m, b(0xB9)),
                    in_range_u8(h.v2, 0x88, 3),
                )) as u32);
            let ind = _mm256_or_si256(ind_v, _mm256_or_si256(ind_nk, ind_ex));
            pure_mark |= (e0_hit & (_mm256_movemask_epi8(ind) as u32)) | tl_lo | tl_hi;
        }

        let e1_hit = hit & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(h.v0, b(0xE1))) as u32);
        if e1_hit != 0 {
            let km = e1_hit
                & (_mm256_movemask_epi8(_mm256_and_si256(
                    _mm256_cmpeq_epi8(h.v1, b(0x9F)),
                    _mm256_cmpeq_epi8(h.v2, b(0x92)),
                )) as u32);
            let m80 = _mm256_cmpeq_epi8(h.v1, b(0x80));
            let my_lo = e1_hit & (_mm256_movemask_epi8(_mm256_and_si256(m80, _mm256_cmpeq_epi8(h.v2, b(0xB7)))) as u32);
            my_hi = e1_hit & (_mm256_movemask_epi8(_mm256_and_si256(m80, in_range_u8(h.v2, 0xB9, 1))) as u32);
            my_any = my_lo | my_hi;
            pure_mark |= km | my_any;
        }
    }

    if pure_mark == 0 {
        return hit;
    }

    let mut prev_adj = (hit << 2) | (hit << 3) | (hit << 4) | (prev_raw >> 30) | (prev_raw >> 29) | (prev_raw >> 28);
    if base >= 1 {
        let pm1 = unsafe { _mm256_loadu_si256(ptr.add(base - 1).cast()) };
        let prev_ascii = pure_mark & (!(_mm256_movemask_epi8(pm1) as u32));
        prev_adj &= !prev_ascii;
    }
    let next_adj_3 = (hit >> 3) | (next_raw << 29);
    let next_adj_2 = (hit >> 2) | (next_raw << 30);
    let next_adj = (next_adj_3 & h.long) | (next_adj_2 & !h.long);
    let start_ok = pure_mark & !prev_adj;
    let mut safe = start_ok & !next_adj;

    if (tl_lo & tl_hi.wrapping_shr(3)) != 0 {
        let is_lao =
            (tl_lo | tl_hi) & (_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(h.v1, b(2)), b(2))) as u32);
        let th_pair = (tl_lo & !is_lao) & start_ok & ((tl_hi & !is_lao) >> 3) & !(hit >> 6) & 0x03FF_FFFFu32;
        let lo_pair = (tl_lo & is_lao) & start_ok & ((tl_hi & is_lao) >> 3) & !(hit >> 6) & 0x03FF_FFFFu32;
        let pair = th_pair | lo_pair;
        safe |= pair | (pair << 3);
    }
    if (my_any & my_hi.wrapping_shr(3)) != 0 {
        let pair = my_any & start_ok & (my_hi >> 3) & !(hit >> 6) & 0x03FF_FFFFu32;
        safe |= pair | (pair << 3);
    }

    hit & !safe
}

/// Sticky 64 B/iter loop evaluating both 32 B chunks in parallel (`ko` NFC & `ko` NFD).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn scan_sticky_pair_par(
    ptr: *const u8,
    b_pos: &mut usize,
    limit: usize,
    prev_raw: &mut u32,
    mut bad_chunk: impl FnMut(__m256i, __m256i) -> __m256i,
) {
    while *b_pos + 32 <= limit {
        let p0 = unsafe { ptr.add(*b_pos) };
        let p1 = unsafe { ptr.add(*b_pos + 32) };
        let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
        let a1 = unsafe { _mm256_loadu_si256(p0.add(1).cast()) };
        let c0v = unsafe { _mm256_loadu_si256(p1.cast()) };
        let c1v = unsafe { _mm256_loadu_si256(p1.add(1).cast()) };
        let bad0 = bad_chunk(a0, a1);
        let bad1 = bad_chunk(c0v, c1v);
        let both = _mm256_or_si256(bad0, bad1);
        if _mm256_testz_si256(both, both) == 0 {
            if _mm256_testz_si256(bad0, bad0) != 0 {
                *prev_raw = 0;
                *b_pos += 32;
            }
            break;
        }
        *prev_raw = 0;
        *b_pos += 64;
        if _mm256_movemask_epi8(_mm256_or_si256(a0, c0v)) == 0 {
            break;
        }
    }
}

/// Sticky 64 B/iter loop evaluating two 32 B chunks sequentially (`ar`, `e3`, `latin` NFKC).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn scan_sticky_pair_seq(
    ptr: *const u8,
    b_pos: &mut usize,
    limit: usize,
    prev_raw: &mut u32,
    mut bad_chunk: impl FnMut(*const u8, __m256i) -> __m256i,
) {
    while *b_pos + 32 <= limit {
        let p0 = unsafe { ptr.add(*b_pos) };
        let p1 = unsafe { ptr.add(*b_pos + 32) };
        let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
        let c0v = unsafe { _mm256_loadu_si256(p1.cast()) };
        let mut ok_pair = true;
        for (idx, p, v0) in [(0usize, p0, a0), (32usize, p1, c0v)] {
            let bad = bad_chunk(p, v0);
            if _mm256_testz_si256(bad, bad) == 0 {
                if idx == 32 {
                    *prev_raw = 0;
                    *b_pos += 32;
                }
                ok_pair = false;
                break;
            }
        }
        if !ok_pair {
            break;
        }
        *prev_raw = 0;
        *b_pos += 64;
        if _mm256_movemask_epi8(_mm256_or_si256(a0, c0v)) == 0 {
            break;
        }
    }
}

/// Sticky 64 B/iter single-script AVX2 loops for NFC/NFKC (`ko`, `ar`, `ja`/`zh`, `latin1` NFKC)
/// and NFD/NFKD (`ko` Hangul Jamo `E1 84..87`).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn scan_sticky_64<const NFD: bool, const COMPAT: bool>(
    ptr: *const u8,
    b_pos: &mut usize,
    limit: usize,
    prev_raw: &mut u32,
    lead: u8,
) -> bool {
    let start = *b_pos;
    let c0 = b(0xC0);
    if NFD {
        if lead == 0xE1 {
            scan_sticky_pair_par(ptr, b_pos, limit, prev_raw, |v0, v1| {
                let ok = _mm256_or_si256(
                    _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xE1)), in_range_u8(v1, 0x84, 3)),
                    in_range_u8(v0, 0xE4, 5),
                );
                _mm256_andnot_si256(ok, ge_u8(v0, c0))
            });
        } else if lead == 0xE3 || (!COMPAT && lead == 0xEF) {
            // Distinguish Chinese (`E3 80` / `EF >= B9` + `E4..E9`) from Japanese Kana (`E3 81..83`).
            let is_ja = {
                let p0 = unsafe { ptr.add(*b_pos) };
                let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
                let a1 = unsafe { _mm256_loadu_si256(p0.add(1).cast()) };
                let kana = _mm256_and_si256(_mm256_cmpeq_epi8(a0, b(0xE3)), in_range_u8(a1, 0x81, 2));
                _mm256_testz_si256(kana, kana) == 0
            };
            if !is_ja {
                scan_sticky_pair_seq(ptr, b_pos, limit, prev_raw, |p, v0| {
                    let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
                    let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };
                    let e3_80 = _mm256_and_si256(
                        _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xE3)), _mm256_cmpeq_epi8(v1, b(0x80))),
                        if COMPAT {
                            in_range_u8(v2, 0x81, 0x28)
                        } else {
                            in_range_u8(v2, 0x80, 0x29)
                        },
                    );
                    let mut ok = _mm256_or_si256(in_range_u8(v0, 0xE4, 5), e3_80);
                    if !COMPAT {
                        ok = _mm256_or_si256(ok, _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), ge_u8(v1, b(0xB9))));
                    }
                    _mm256_andnot_si256(ok, ge_u8(v0, c0))
                });
            } else {
                // Sticky 64 B/iter Japanese Already-NFD/NFKD loop (`E3 80..83` + `E4..E9` + `EF >= B9` + `E3 82 99/9A`).
                let check_ja = |p: *const u8, v0: __m256i| -> Option<u32> {
                    let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
                    let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };
                    let e3_lead = _mm256_cmpeq_epi8(v0, b(0xE3));
                    let mark = _mm256_and_si256(
                        e3_lead,
                        _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x82)), in_range_u8(v2, 0x99, 1)),
                    );
                    let mut ok = _mm256_or_si256(
                        in_range_u8(v0, 0xE4, 5),
                        _mm256_or_si256(calm_e3_nfd::<COMPAT>(e3_lead, v1, v2), mark),
                    );
                    if !COMPAT {
                        ok = _mm256_or_si256(ok, _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), ge_u8(v1, b(0xB9))));
                    }
                    let bad = _mm256_andnot_si256(ok, ge_u8(v0, c0));
                    if _mm256_testz_si256(bad, bad) == 0 {
                        return None;
                    }
                    Some(_mm256_movemask_epi8(mark) as u32)
                };
                while *b_pos + 32 <= limit {
                    let p0 = unsafe { ptr.add(*b_pos) };
                    let p1 = unsafe { ptr.add(*b_pos + 32) };
                    let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
                    let c0v = unsafe { _mm256_loadu_si256(p1.cast()) };
                    let Some(mk0) = check_ja(p0, a0) else {
                        break;
                    };
                    if *b_pos != 0 && (mk0 & (*prev_raw >> 29)) != 0 {
                        break;
                    }
                    let Some(mk1) = check_ja(p1, c0v) else {
                        if (mk0 >> 29) == 0 {
                            *prev_raw = 0;
                            *b_pos += 32;
                        }
                        break;
                    };
                    *prev_raw = 0;
                    *b_pos += if (mk1 >> 29) == 0 { 64 } else { 32 };
                    if _mm256_movemask_epi8(_mm256_or_si256(a0, c0v)) == 0 {
                        break;
                    }
                }
            }
        } else if lead == 0xCC || lead == 0xC3 || lead == 0xD0 || lead == 0xD1 {
            // Sticky 64 B/iter Latin (`CC` + calm `C3`) / Cyrillic (`D0`/`D1` + `CC`) NFD/NFKD loop
            // (zero `v2` load!).
            let check_lat_ru = |p: *const u8, v0: __m256i| -> Option<u32> {
                let is_cc = _mm256_cmpeq_epi8(v0, b(0xCC));
                let cc_mask = _mm256_movemask_epi8(is_cc) as u32;
                if (cc_mask & (cc_mask << 2)) != 0 {
                    return None;
                }
                let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
                let ok_c3 = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xC3)), _mm256_cmpeq_epi8(v1, b(0x9F)));
                let ok_d0 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(v0, b(0xD0)),
                    _mm256_andnot_si256(
                        _mm256_cmpeq_epi8(_mm256_and_si256(v1, b(0xDF)), b(0x99)),
                        ge_u8(v1, b(0x90)),
                    ),
                );
                let ok_d1 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(v0, b(0xD1)),
                    _mm256_andnot_si256(ge_u8(v1, b(0x90)), b(0xFF)),
                );
                let ok_c2 = if COMPAT {
                    _mm256_and_si256(
                        _mm256_cmpeq_epi8(v0, b(0xC2)),
                        _mm256_or_si256(
                            _mm256_andnot_si256(ge_u8(v1, b(0xA0)), b(0xFF)),
                            _mm256_or_si256(_mm256_cmpeq_epi8(v1, b(0xAB)), _mm256_cmpeq_epi8(v1, b(0xBB))),
                        ),
                    )
                } else {
                    _mm256_cmpeq_epi8(v0, b(0xC2))
                };
                let ok = _mm256_or_si256(
                    _mm256_or_si256(is_cc, ok_c3),
                    _mm256_or_si256(_mm256_or_si256(ok_d0, ok_d1), ok_c2),
                );
                let bad = _mm256_andnot_si256(ok, ge_u8(v0, c0));
                if _mm256_testz_si256(bad, bad) == 0 {
                    return None;
                }
                Some(cc_mask)
            };
            let mut prev_cc = 0u32;
            while *b_pos + 32 <= limit {
                let p0 = unsafe { ptr.add(*b_pos) };
                let p1 = unsafe { ptr.add(*b_pos + 32) };
                let a0 = unsafe { _mm256_loadu_si256(p0.cast()) };
                let c0v = unsafe { _mm256_loadu_si256(p1.cast()) };
                let Some(mk0) = check_lat_ru(p0, a0) else {
                    if prev_cc != 0 {
                        *b_pos -= 32;
                    }
                    prev_cc = 0;
                    break;
                };
                let entry_clash = if prev_cc != 0 {
                    (prev_cc & mk0) != 0
                } else {
                    *b_pos != 0 && (mk0 & ((*prev_raw >> 30) | (*prev_raw >> 29) | (*prev_raw >> 28))) != 0
                };
                if entry_clash {
                    if prev_cc != 0 {
                        *b_pos -= 32;
                    }
                    prev_cc = 0;
                    break;
                }
                let Some(mk1) = check_lat_ru(p1, c0v) else {
                    if (mk0 >> 30) == 0 {
                        *prev_raw = 0;
                        *b_pos += 32;
                    }
                    prev_cc = 0;
                    break;
                };
                if ((mk0 >> 30) & mk1) != 0 {
                    prev_cc = 0;
                    break;
                }
                *prev_raw = 0;
                prev_cc = mk1 >> 30;
                *b_pos += 64;
                if _mm256_movemask_epi8(_mm256_or_si256(a0, c0v)) == 0 {
                    break;
                }
            }
            if prev_cc != 0 {
                *b_pos -= 32;
            }
        }
        return *b_pos > start;
    }
    match lead {
        // Korean Hangul + Hanja (`E4..=ED` excluding `EA < B0`, zero `v2` load!).
        0xEA => scan_sticky_pair_par(ptr, b_pos, limit, prev_raw, |v0, v1| {
            _mm256_or_si256(
                _mm256_andnot_si256(in_range_u8(v0, 0xE4, 9), ge_u8(v0, c0)),
                _mm256_andnot_si256(ge_u8(v1, b(0xB0)), _mm256_cmpeq_epi8(v0, b(0xEA))),
            )
        }),
        // Arabic / Persian / Hebrew / Greek (`D8/D9/DA/DB/D7/CE/CF`, zero `v2` load!).
        0xD8 | 0xD9 | 0xDB | 0xD7 | 0xCE => scan_sticky_pair_seq(ptr, b_pos, limit, prev_raw, |p, v0| {
            let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
            let ok = _mm256_or_si256(
                calm_2b_nfc::<COMPAT>(v0, v1),
                if COMPAT {
                    _mm256_cmpeq_epi8(v0, b(0xDA))
                } else {
                    _mm256_or_si256(_mm256_cmpeq_epi8(v0, b(0xDA)), _mm256_cmpeq_epi8(v0, b(0xCF)))
                },
            );
            _mm256_andnot_si256(ok, ge_u8(v0, c0))
        }),
        // Japanese / Chinese (`E3` + `E4..=E9` + `EF >= B9` for NFC).
        0xE3 => scan_sticky_pair_seq(ptr, b_pos, limit, prev_raw, |p, v0| {
            let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
            let v2 = unsafe { _mm256_loadu_si256(p.add(2).cast()) };
            let ok = if COMPAT {
                _mm256_or_si256(
                    in_range_u8(v0, 0xE4, 5),
                    calm_e3_nfc::<true>(_mm256_cmpeq_epi8(v0, b(0xE3)), v1, v2),
                )
            } else {
                let e3_bad = _mm256_and_si256(
                    _mm256_cmpeq_epi8(v0, b(0xE3)),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x80)), in_range_u8(v2, 0xAA, 5)),
                        _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x82)), in_range_u8(v2, 0x99, 1)),
                    ),
                );
                let ef_ok = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b(0xEF)), ge_u8(v1, b(0xB9)));
                _mm256_andnot_si256(e3_bad, _mm256_or_si256(in_range_u8(v0, 0xE3, 6), ef_ok))
            };
            _mm256_andnot_si256(ok, ge_u8(v0, c0))
        }),
        // Latin NFKC (`C3` + `C4 < B2` + `C5 != {80, 89, BF}`, zero `v2` load!).
        0xC4 | 0xC5 if COMPAT => scan_sticky_pair_seq(ptr, b_pos, limit, prev_raw, |p, v0| {
            let v1 = unsafe { _mm256_loadu_si256(p.add(1).cast()) };
            let ok = _mm256_or_si256(_mm256_cmpeq_epi8(v0, b(0xC3)), calm_c4_c5_nfkc(v0, v1));
            _mm256_andnot_si256(ok, ge_u8(v0, c0))
        }),
        _ => {}
    }
    *b_pos > start
}

#[inline(always)]
#[target_feature(enable = "avx2")]
pub(super) fn stage2_eval_32<const NFD: bool, const COMPAT: bool>(
    v0: __m256i,
    p: *const u8,
    hot_mask: u32,
) -> Stage2Hit32 {
    if NFD {
        stage2_nfd_32::<COMPAT>(v0, p, hot_mask)
    } else {
        stage2_nfc_32::<COMPAT>(v0, p, hot_mask)
    }
}

#[inline(always)]
#[target_feature(enable = "avx2")]
pub(super) fn stage2_filter_32<const NFD: bool>(
    ptr: *const u8,
    base: usize,
    h: &Stage2Hit32,
    prev_raw: u32,
    next_raw: u32,
) -> u32 {
    if NFD {
        filter_safe_nfd_marks_avx2(ptr, base, h, prev_raw, next_raw)
    } else {
        filter_safe_e0_hits_avx2(ptr, base, h, prev_raw, next_raw)
    }
}

#[inline(always)]
#[target_feature(enable = "avx2")]
pub(super) fn find_next_hit<const NFD: bool, const COMPAT: bool>(bytes: &[u8], base: &mut usize, limit: usize) -> u32 {
    let hot_bits = hot_bits_for::<NFD, COMPAT>();
    let hot_8b = hot_table_8b(hot_bits);
    let blut = bit_lut();
    let c0 = b(0xC0);
    let ptr = bytes.as_ptr();
    let mut b_pos = *base;
    let mut prev_raw = !0u32;

    while b_pos <= limit {
        if b_pos + 32 <= limit {
            // 1. Sticky 64 B/iter pure ASCII loop.
            let mut v0 = unsafe { _mm256_loadu_si256(ptr.add(b_pos).cast()) };
            let mut v1 = unsafe { _mm256_loadu_si256(ptr.add(b_pos + 32).cast()) };
            if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) == 0 {
                prev_raw = 0;
                b_pos += 64;
                while b_pos + 32 <= limit {
                    v0 = unsafe { _mm256_loadu_si256(ptr.add(b_pos).cast()) };
                    v1 = unsafe { _mm256_loadu_si256(ptr.add(b_pos + 32).cast()) };
                    if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) != 0 {
                        break;
                    }
                    b_pos += 64;
                }
                if b_pos + 32 > limit {
                    continue;
                }
            }

            // 2. Sticky 64 B/iter Stage-1 calm-lead bitmap.
            let h0 = hot_lead_vec(v0, c0, hot_8b, blut);
            let h1 = hot_lead_vec(v1, c0, hot_8b, blut);
            let h01 = _mm256_or_si256(h0, h1);
            if _mm256_testz_si256(h01, h01) != 0 {
                prev_raw = 0;
                b_pos += 64;
                while b_pos + 32 <= limit {
                    let a = unsafe { _mm256_loadu_si256(ptr.add(b_pos).cast()) };
                    let c = unsafe { _mm256_loadu_si256(ptr.add(b_pos + 32).cast()) };
                    let ha = hot_lead_vec(a, c0, hot_8b, blut);
                    let hc = hot_lead_vec(c, c0, hot_8b, blut);
                    let hac = _mm256_or_si256(ha, hc);
                    if _mm256_testz_si256(hac, hac) == 0 {
                        if _mm256_testz_si256(ha, ha) != 0 {
                            b_pos += 32;
                        }
                        break;
                    }
                    b_pos += 64;
                    if _mm256_movemask_epi8(_mm256_or_si256(a, c)) == 0 {
                        break;
                    }
                }
                continue;
            }

            // 3. Sticky 64 B/iter single-script Stage-2 loop.
            let m0 = nonzero_mask(h0);
            let m1 = nonzero_mask(h1);
            let first_lead = if m0 != 0 {
                unsafe { *ptr.add(b_pos + m0.trailing_zeros() as usize) }
            } else {
                unsafe { *ptr.add(b_pos + 32 + m1.trailing_zeros() as usize) }
            };
            if scan_sticky_64::<NFD, COMPAT>(ptr, &mut b_pos, limit, &mut prev_raw, first_lead) {
                continue;
            }

            // 4. General Stage 2 on `(v0, v1)`.
            let s0 = if m0 != 0 {
                stage2_eval_32::<NFD, COMPAT>(v0, unsafe { ptr.add(b_pos) }, m0)
            } else {
                Stage2Hit32::empty(v0)
            };
            let s1 = if m1 != 0 {
                stage2_eval_32::<NFD, COMPAT>(v1, unsafe { ptr.add(b_pos + 32) }, m1)
            } else {
                Stage2Hit32::empty(v1)
            };
            if s0.raw != 0 {
                let f0 = stage2_filter_32::<NFD>(ptr, b_pos, &s0, prev_raw, s1.raw);
                if f0 != 0 {
                    *base = b_pos;
                    return f0;
                }
            }
            if s1.raw != 0 {
                let f1 = stage2_filter_32::<NFD>(ptr, b_pos + 32, &s1, s0.raw, !0u32);
                if f1 != 0 {
                    if (f1 & 0x1FFF_FFFFu32) == 0 && b_pos + 64 <= limit {
                        prev_raw = s0.raw;
                        b_pos += 32;
                    } else {
                        *base = b_pos + 32;
                        return f1;
                    }
                } else {
                    prev_raw = s1.raw;
                    b_pos += 64;
                }
            } else {
                prev_raw = 0;
                b_pos += 64;
            }
            continue;
        }

        let p = unsafe { ptr.add(b_pos) };
        let v0 = unsafe { _mm256_loadu_si256(p.cast()) };
        let m = nonzero_mask(hot_lead_vec(v0, c0, hot_8b, blut));
        let hit = if m != 0 {
            let s = stage2_eval_32::<NFD, COMPAT>(v0, p, m);
            if s.raw != 0 {
                let f = stage2_filter_32::<NFD>(ptr, b_pos, &s, prev_raw, !0u32);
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
        b_pos += 32;
    }

    *base = b_pos;
    0
}
