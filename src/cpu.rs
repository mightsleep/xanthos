//! Runtime x86_64 CPU feature detection (`AVX2`, `AVX-512` + `BITALG`, `AVX-512 VBMI2`, `GFNI`/`BMI2`).

#[allow(dead_code)]
pub(crate) const PORTABLE: u8 = 1;
pub(crate) const AVX2: u8 = 2;
pub(crate) const AVX512: u8 = 3;
pub(crate) const AVX512_VBMI2: u8 = 4;

#[inline(always)]
pub(crate) fn level() -> u8 {
    #[cfg(miri)]
    {
        #[cfg(target_feature = "avx2")]
        {
            AVX2
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            PORTABLE
        }
    }
    #[cfg(all(
        not(miri),
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
        target_feature = "avx512bitalg",
        target_feature = "avx512vbmi2",
        target_feature = "popcnt"
    ))]
    {
        AVX512_VBMI2
    }
    #[cfg(all(
        not(miri),
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
        target_feature = "avx512bitalg",
        not(all(target_feature = "avx512vbmi2", target_feature = "popcnt"))
    ))]
    {
        AVX512
    }
    #[cfg(all(
        not(miri),
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
            target_feature = "avx512bitalg"
        ))
    ))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        static LEVEL: AtomicU8 = AtomicU8::new(0);
        let cached = LEVEL.load(Ordering::Relaxed);
        if cached != 0 {
            return cached;
        }
        let detected = detect();
        LEVEL.store(detected, Ordering::Relaxed);
        detected
    }
}

#[cfg(all(
    not(miri),
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
        target_feature = "avx512bitalg"
    ))
))]
#[cold]
#[inline(never)]
fn detect() -> u8 {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    // `__cpuid`/`__cpuid_count` became safe in Rust 1.94; keep `unsafe` for MSRV 1.89.
    #[allow(unused_unsafe)]
    let max_leaf = unsafe { __cpuid(0) }.eax;
    if max_leaf < 7 {
        return PORTABLE;
    }
    #[allow(unused_unsafe)]
    let leaf1 = unsafe { __cpuid(1) };
    // OSXSAVE (ECX:27) and AVX (ECX:28) must both be set before calling XGETBV.
    if (leaf1.ecx & ((1 << 27) | (1 << 28))) != ((1 << 27) | (1 << 28)) {
        return PORTABLE;
    }
    // SAFETY: OSXSAVE is set, so `xgetbv(0)` is guaranteed valid.
    let xcr0_lo: u32;
    unsafe {
        core::arch::asm!(
            "xgetbv",
            in("ecx") 0u32,
            out("eax") xcr0_lo,
            out("edx") _,
            options(nomem, nostack, preserves_flags),
        );
    }
    // XCR0 bits 1..=2 (XMM + YMM state enabled by OS).
    if (xcr0_lo & 0x6) != 0x6 {
        return PORTABLE;
    }
    #[allow(unused_unsafe)]
    let leaf7 = unsafe { __cpuid_count(7, 0) };
    if (leaf7.ebx & (1 << 5)) == 0 {
        return PORTABLE;
    }
    // AVX-512F (EBX:16), AVX-512BW (EBX:30), AVX-512VL (EBX:31), AVX-512VBMI (ECX:1),
    // AVX-512BITALG (ECX:12), AVX-512VBMI2 (ECX:6), POPCNT (leaf 1 ECX:23),
    // and OS XCR0 bits 5..=7 (opmask, ZMM_Hi256, Hi16_ZMM -> 0xE6 total).
    let need_ebx = (1u32 << 16) | (1u32 << 30) | (1u32 << 31);
    let need_ecx = (1u32 << 1) | (1u32 << 12);
    let has_avx512 =
        (xcr0_lo & 0xE6) == 0xE6 && (leaf7.ebx & need_ebx) == need_ebx && (leaf7.ecx & need_ecx) == need_ecx;
    if has_avx512 {
        if (leaf7.ecx & (1 << 6)) != 0 && (leaf1.ecx & (1 << 23)) != 0 {
            AVX512_VBMI2
        } else {
            AVX512
        }
    } else {
        AVX2
    }
}

/// GFNI, BMI2 and POPCNT, needed on top of `AVX512_VBMI2` by the fixed-stride Hangul NFD kernel.
/// Every VBMI2 CPU shipped so far has them, but CPUID (and VMs) do not promise it.
#[inline(always)]
pub(crate) fn has_gfni_bmi2() -> bool {
    #[cfg(miri)]
    {
        false
    }
    #[cfg(all(
        not(miri),
        target_feature = "gfni",
        target_feature = "bmi2",
        target_feature = "popcnt"
    ))]
    {
        true
    }
    #[cfg(all(
        not(miri),
        not(all(target_feature = "gfni", target_feature = "bmi2", target_feature = "popcnt"))
    ))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        static HAS: AtomicU8 = AtomicU8::new(0);
        let cached = HAS.load(Ordering::Relaxed);
        if cached != 0 {
            return cached == 2;
        }
        let ok = detect_gfni_bmi2();
        HAS.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
        ok
    }
}

#[cfg(all(
    not(miri),
    not(all(target_feature = "gfni", target_feature = "bmi2", target_feature = "popcnt"))
))]
#[cold]
#[inline(never)]
fn detect_gfni_bmi2() -> bool {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    // `__cpuid`/`__cpuid_count` became safe in Rust 1.94; keep `unsafe` for MSRV 1.89.
    #[allow(unused_unsafe)]
    let max_leaf = unsafe { __cpuid(0) }.eax;
    if max_leaf < 7 {
        return false;
    }
    // POPCNT (leaf 1 ECX:23), BMI2 (leaf 7 EBX:8), GFNI (leaf 7 ECX:8).
    #[allow(unused_unsafe)]
    let (leaf1, leaf7) = unsafe { (__cpuid(1), __cpuid_count(7, 0)) };
    (leaf1.ecx & (1 << 23)) != 0 && (leaf7.ebx & (1 << 8)) != 0 && (leaf7.ecx & (1 << 8)) != 0
}
