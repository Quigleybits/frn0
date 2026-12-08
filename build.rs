use std::env;
use std::path::PathBuf;

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_os != "linux" || target_arch != "x86_64" {
        eprintln!(
            "error: frn0 only supports x86_64 Linux (target_arch={target_arch:?}, target_os={target_os:?})"
        );
        std::process::exit(1);
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let link_ld = manifest_dir.join("link.ld");
    println!("cargo:rerun-if-changed={}", link_ld.display());
    println!("cargo:rerun-if-changed=build.rs");

    // Apply freestanding static PIE link args ONLY to the `frn0` binary target
    // so `cargo test --lib` links normally against the host test harness.
    // Keep flags portable across both GNU ld (bfd) and rust-lld (no LLD-only `--icf=all`).
    // Pass `-Wl,-z,nopack-relative-relocs` to override any user/toolchain
    // `pack-relative-relocs` setting so all PIE relocations stay in `.rela.dyn`
    // (RELA) rather than RELR.
    let link_args = [
        "-nostdlib",
        "-static-pie",
        "-Wl,--no-dynamic-linker",
        "-Wl,--gc-sections",
        "-Wl,-z,noexecstack",
        "-Wl,-z,nopack-relative-relocs",
        "-Wl,-z,nocombreloc",
        "-Wl,--hash-style=sysv",
        "-Wl,--build-id=none",
    ];
    for arg in link_args {
        println!("cargo:rustc-link-arg-bin=frn0={arg}");
    }
    println!("cargo:rustc-link-arg-bin=frn0=-T{}", link_ld.display());
}
