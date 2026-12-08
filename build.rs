use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

fn expand_bpe(token: u8, pairs: &[[u8; 2]], out: &mut Vec<u8>) {
    if token < 128 {
        out.push(token);
    } else {
        let [a, b] = pairs[usize::from(token - 128)];
        expand_bpe(a, pairs, out);
        expand_bpe(b, pairs, out);
    }
}

fn generate_help_bpe(manifest_dir: &PathBuf) {
    let help_txt = manifest_dir.join("src").join("help.txt");
    println!("cargo:rerun-if-changed={}", help_txt.display());
    let raw = fs::read(&help_txt).expect("read src/help.txt");
    assert!(!raw.is_empty(), "src/help.txt must not be empty");
    assert!(raw.iter().all(|&b| b < 128), "src/help.txt must be pure ASCII (< 128)");

    let mut stream = raw.clone();
    let mut pairs: Vec<[u8; 2]> = Vec::new();
    while pairs.len() < 128 {
        let mut counts = [[0u16; 256]; 256];
        let mut best_count = 0u16;
        let mut best_pair = [0u8; 2];
        for w in stream.windows(2) {
            let a = w[0];
            let b = w[1];
            let c = counts[usize::from(a)][usize::from(b)].saturating_add(1);
            counts[usize::from(a)][usize::from(b)] = c;
            if (c, [a, b]) > (best_count, best_pair) {
                best_count = c;
                best_pair = [a, b];
            }
        }
        if best_count < 3 {
            break;
        }
        let tok = 128u8 + pairs.len() as u8;
        pairs.push(best_pair);
        let mut next = Vec::with_capacity(stream.len());
        let mut i = 0usize;
        while i < stream.len() {
            if i + 1 < stream.len() && stream[i] == best_pair[0] && stream[i + 1] == best_pair[1] {
                next.push(tok);
                i += 2;
            } else {
                next.push(stream[i]);
                i += 1;
            }
        }
        stream = next;
    }

    // Build-time lossless round-trip verification.
    let mut decoded = Vec::with_capacity(raw.len());
    for &t in &stream {
        expand_bpe(t, &pairs, &mut decoded);
    }
    assert_eq!(decoded, raw, "BPE round-trip decode mismatch for src/help.txt");

    let help_lines = 1 + raw.iter().filter(|&&b| b == b'\n').count();
    let mut code = String::new();
    let _ = writeln!(code, "const HELP_LEN: usize = {};", raw.len());
    let _ = writeln!(code, "const HELP_LINES: usize = {};", help_lines);
    let _ = writeln!(code, "const HELP_PAIRS: &[[u8; 2]] = &[");
    for &[a, b] in &pairs {
        let _ = writeln!(code, "    [{a}, {b}],");
    }
    let _ = writeln!(code, "];");
    let _ = writeln!(code, "const HELP_STREAM: &[u8] = &[");
    for chunk in stream.chunks(16) {
        code.push_str("    ");
        for &b in chunk {
            let _ = write!(code, "{b}, ");
        }
        code.push('\n');
    }
    let _ = writeln!(code, "];");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    fs::write(out_dir.join("help_bpe.rs"), code).expect("write help_bpe.rs");
}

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
    generate_help_bpe(&manifest_dir);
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
