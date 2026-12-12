//! The processor features this build is compiled for (`.cargo/config.toml`:
//! `target-cpu=x86-64-v2`), checked first thing in `main`, so that a
//! processor without them gets a message instead of an illegal-instruction
//! crash somewhere later.
//!
//! The check reads CPUID itself: `is_x86_feature_detected!` answers `true`
//! at compile time for the features the build targets, so it can't tell.
//! The failure path writes fixed strings through the standard library
//! (built for baseline SSE2), so it runs on any x86-64 processor.
//!
//! The title needs more than larp does: its code runs AVX, AVX2, FMA, F16C,
//! BMI1/2, LZCNT and MOVBE instructions throughout (a static scan of its
//! executable; its AES, PCLMULQDQ and ADX code sits behind a CPUID check of
//! its own), and AVX needs the OS to save the YMM registers. Before the
//! title is run, [`title_check`] names what the processor lacks of that. It
//! warns rather than exits: a title patched to run without them (#2329) runs
//! on such processors.

use std::io::Write;

/// The bits of CPUID leaf 1's `ecx` x86-64-v2 needs, with their names.
const NEEDED: [(u32, &str); 6] = [
    (0, "SSE3"),
    (9, "SSSE3"),
    (13, "CMPXCHG16B"),
    (19, "SSE4.1"),
    (20, "SSE4.2"),
    (23, "POPCNT"),
];
/// And of leaf 0x8000_0001's `ecx`: LAHF and SAHF in 64-bit mode.
const NEEDED_X1: [(u32, &str); 1] = [(0, "LAHF/SAHF")];

/// Whether leaf 1's `ecx` lacks the feature at `bit`.
fn lacks(ecx: u32, bit: u32) -> bool {
    ecx & (1 << bit) == 0
}

/// What x86-64-v2 needs that the processor lacks, from CPUID leaf 1 `ecx`
/// and leaf 0x8000_0001 `ecx` (0 where that leaf is past the processor's
/// last).
fn v2_lacks(leaf_1: u32, leaf_x1: u32) -> impl Iterator<Item = &'static str> {
    let in_leaf = |word: u32, bits: &'static [(u32, &'static str)]| {
        bits.iter().filter(move |&&(bit, _)| lacks(word, bit)).map(|&(_, name)| name)
    };
    in_leaf(leaf_1, &NEEDED).chain(in_leaf(leaf_x1, &NEEDED_X1))
}

/// Whether this build is compiled for x86-64-v2. `.cargo/config.toml` sets
/// that for `x86_64-pc-windows-msvc` alone; another build (a baseline
/// `windows-gnu` one, or one with its own `RUSTFLAGS`) runs on any x86-64
/// processor, and [`check`] lets it.
const BUILT_FOR_V2: bool = cfg!(all(target_feature = "sse4.2", target_feature = "popcnt"));

/// In a build compiled for x86-64-v2 ([`BUILT_FOR_V2`]), ends the process
/// with a message when the processor lacks one of [`NEEDED`] or
/// [`NEEDED_X1`].
#[inline(never)]
pub fn check() {
    if !BUILT_FOR_V2 {
        return;
    }
    use std::arch::x86_64::{__cpuid, __get_cpuid_max};
    let leaf_1 = __cpuid(1).ecx;
    let leaf_x1 = if __get_cpuid_max(0x8000_0000).0 >= 0x8000_0001 { __cpuid(0x8000_0001).ecx } else { 0 };
    if v2_lacks(leaf_1, leaf_x1).next().is_none() {
        return;
    }
    let mut err = std::io::stderr().lock();
    let _ = err.write_all(b"larp: this processor lacks");
    for name in v2_lacks(leaf_1, leaf_x1) {
        let _ = err.write_all(b" ");
        let _ = err.write_all(name.as_bytes());
    }
    let _ = err.write_all(
        b", which this build needs (x86-64-v2: SSE4.2, POPCNT and LAHF/SAHF; \
          Intel Nehalem, AMD Bulldozer and later)\n",
    );
    let _ = err.flush();
    std::process::exit(1);
}

/// What the title runs, by where CPUID reports it: leaf 1 `ecx`, leaf 7
/// `ebx`, leaf 0x8000_0001 `ecx`.
const TITLE_LEAF_1: [(u32, &str); 6] =
    [(12, "FMA"), (22, "MOVBE"), (23, "POPCNT"), (27, "OSXSAVE"), (28, "AVX"), (29, "F16C")];
const TITLE_LEAF_7: [(u32, &str); 3] = [(3, "BMI1"), (5, "AVX2"), (8, "BMI2")];
const TITLE_LEAF_X1: [(u32, &str); 1] = [(5, "LZCNT")];

/// XCR0's SSE and AVX state bits: the OS saves the XMM and YMM registers.
const YMM_STATE: u64 = 0b110;

/// What the title needs that the processor lacks, from CPUID leaf 1 `ecx`,
/// leaf 7 `ebx` and leaf 0x8000_0001 `ecx` (0 where the leaf is past the
/// processor's last) and XCR0 (`None` without OSXSAVE).
fn title_lacks(leaf_1: u32, leaf_7: u32, leaf_x1: u32, xcr0: Option<u64>) -> Vec<&'static str> {
    let mut missing: Vec<&str> = Vec::new();
    for (word, bits) in [(leaf_1, &TITLE_LEAF_1[..]), (leaf_7, &TITLE_LEAF_7[..]), (leaf_x1, &TITLE_LEAF_X1[..])] {
        missing.extend(bits.iter().filter(|&&(bit, _)| lacks(word, bit)).map(|&(_, name)| name));
    }
    // AVX is usable only with the OS saving the YMM registers.
    if !lacks(leaf_1, 28) && xcr0.is_none_or(|x| x & YMM_STATE != YMM_STATE) {
        missing.push("OS support for AVX (YMM state)");
    }
    missing
}

/// XCR0, the register state the OS saves.
///
/// # Safety
/// The processor has OSXSAVE (CPUID leaf 1 `ecx` bit 27).
#[target_feature(enable = "xsave")]
unsafe fn xcr0() -> u64 {
    // SAFETY: XGETBV with OSXSAVE set, by the contract.
    unsafe { std::arch::x86_64::_xgetbv(0) }
}

/// Before the title runs: a warning, in the log and on stderr, naming what
/// the title needs that the processor lacks. Nothing when it has it all.
pub fn title_check() {
    use std::arch::x86_64::{__cpuid, __cpuid_count, __get_cpuid_max};
    let leaf_1 = __cpuid(1).ecx;
    let leaf_7 = if __get_cpuid_max(0).0 >= 7 { __cpuid_count(7, 0).ebx } else { 0 };
    let leaf_x1 = if __get_cpuid_max(0x8000_0000).0 >= 0x8000_0001 { __cpuid(0x8000_0001).ecx } else { 0 };
    // SAFETY: only with OSXSAVE.
    let xcr0 = (!lacks(leaf_1, 27)).then(|| unsafe { xcr0() });
    let missing = title_lacks(leaf_1, leaf_7, leaf_x1, xcr0);
    if missing.is_empty() {
        return;
    }
    let message = format!(
        concat!(
            "this processor lacks {}, which the title runs (Intel Haswell, AMD Excavator or Zen and later have them all): ",
            "unless the title is patched to run without them, expect it to stop with an illegal instruction (0xC000001D)"
        ),
        missing.join(", ")
    );
    eprintln!("larp: {message}");
    tracing::warn!("{message}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_bits_are_where_cpuid_reports_them() {
        let mask = |bits: &[(u32, &str)]| bits.iter().fold(0u32, |m, &(bit, _)| m | 1 << bit);
        // FMA 12, MOVBE 22, POPCNT 23, OSXSAVE 27, AVX 28, F16C 29.
        assert_eq!(mask(&TITLE_LEAF_1), 0x38C0_1000);
        // BMI1 3, AVX2 5, BMI2 8; LZCNT 5.
        assert_eq!(mask(&TITLE_LEAF_7), 0x0000_0128);
        assert_eq!(mask(&TITLE_LEAF_X1), 0x0000_0020);
    }

    #[test]
    fn haswell_has_what_the_title_runs() {
        // Core i7-4770: leaf 1 `ecx`, leaf 7 `ebx`, leaf 0x8000_0001 `ecx`.
        assert!(title_lacks(0x7FFA_FBFF, 0x0000_27AB, 0x0000_0021, Some(0x7)).is_empty());
    }

    #[test]
    fn sandy_bridge_lacks_avx2_and_the_rest() {
        // Core i7-2600K: AVX and POPCNT, none of the Haswell additions.
        assert_eq!(
            title_lacks(0x1FBA_E3FF, 0, 0x0000_0001, Some(0x7)),
            ["FMA", "MOVBE", "F16C", "BMI1", "AVX2", "BMI2", "LZCNT"]
        );
    }

    #[test]
    fn avx_without_the_os_saving_ymm_is_named() {
        // Haswell's bits, but the OS leaves YMM out of XCR0, or has no OSXSAVE.
        assert_eq!(title_lacks(0x7FFA_FBFF, 0x0000_27AB, 0x21, Some(0x3)), ["OS support for AVX (YMM state)"]);
        assert_eq!(
            title_lacks(0x7FFA_FBFF & !(1 << 27), 0x0000_27AB, 0x21, None),
            ["OSXSAVE", "OS support for AVX (YMM state)"]
        );
    }

    #[test]
    fn needed_bits_are_cpuid_leaf_1_ecx() {
        // SSE3 0, SSSE3 9, CMPXCHG16B 13, SSE4.1 19, SSE4.2 20, POPCNT 23.
        let mask = NEEDED.iter().fold(0u32, |m, &(bit, _)| m | 1 << bit);
        assert_eq!(mask, 0x0098_2201);
        // LAHF/SAHF 0 of leaf 0x8000_0001.
        assert_eq!(NEEDED_X1.iter().fold(0u32, |m, &(bit, _)| m | 1 << bit), 0x0000_0001);
    }

    #[test]
    fn a_v2_processor_lacks_nothing() {
        // Nehalem (Core i7-920): leaf 1 `ecx`, leaf 0x8000_0001 `ecx`.
        assert_eq!(v2_lacks(0x0098_E3BD, 0x0000_0001).count(), 0);
    }

    #[test]
    fn a_core_2_lacks_sse4_and_popcnt() {
        // Merom's leaf 1 `ecx` (Core 2 Duo E6600): SSE3, SSSE3, CMPXCHG16B.
        let merom = 0x0000_E3BD;
        assert_eq!(v2_lacks(merom, 0x0000_0001).collect::<Vec<_>>(), ["SSE4.1", "SSE4.2", "POPCNT"]);
    }

    #[test]
    fn a_processor_without_lahf_sahf_fails_alone() {
        // Nehalem's leaf 1, but leaf 0x8000_0001 without LAHF/SAHF (as the
        // first 64-bit Athlons and Pentium 4s, or no extended leaf at all).
        assert_eq!(v2_lacks(0x0098_E3BD, 0).collect::<Vec<_>>(), ["LAHF/SAHF"]);
        assert_eq!(v2_lacks(0x0098_E3BD, !1).collect::<Vec<_>>(), ["LAHF/SAHF"]);
    }

    #[test]
    fn this_processor_passes() {
        // The test binary itself is built for x86-64-v2 and is running.
        use std::arch::x86_64::__cpuid;
        assert_eq!(v2_lacks(__cpuid(1).ecx, __cpuid(0x8000_0001).ecx).count(), 0);
    }
}
