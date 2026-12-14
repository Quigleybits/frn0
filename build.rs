use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

// In FsError discriminant order. NUL separates records and is never merged.
const FS_ERRORS: &[u8] = b"\
openat2 unsupported\0refused: landlock required\0refused: invalid path\0\
refused: symlink blocked (openat2)\0refused: mount mismatch\0refused: parent moved\0\
refused: non-regular file\0refused: not a directory\0not found\0permission denied\0\
file changed on disk!\0save unverified (kept dirty; check .frn0-s.*)\0\
hard-linked file (refused)\0refused: xattr/ACL failed\0refused: no O_TMPFILE/EXCHANGE\0\
already exists\0i/o error\0worker failed\0rename unverified (reloaded)\0\
create unverified (reloaded)\0no home folder for Trash\0Trash is inside this folder\0\
Trash folder not private/owned\0cannot Trash across file systems\0\
delete unverified (check Trash)\0desktop entries are not launched externally\0\
the path has an unsafe character\0symlink points outside folder\0fatal signal mask failure\0";

// The first four records correspond to the two save warning bits.
const STATUSES: &[(&str, &[u8])] = &[
    ("SAVED", b"saved"),
    ("KEPT", b"saved (old temp kept)"),
    ("SYNC", b"saved (dir fsync err)"),
    ("BOTH", b"saved (temp kept + dir fsync err)"),
    ("FULL", b"editor buffer full (1 MiB)"),
    ("NOT_COPIED", b"not copied: "),
    ("DIR_SYNC", b" (dir sync warning)"),
    ("OPEN_PATH", b"cannot open path: "),
    ("DIR", b"cannot edit directory"),
    ("NOFILE", b"no file open"),
    ("ALREADY", b"already saved"),
    ("RELOAD", b"reloaded"),
    ("CREATE", b"created"),
    ("RENAME", b"renamed"),
    ("TRASH", b" moved to the Trash"),
    ("CLOSE", b")"),
    ("PATH_LONG", b"path too large"),
    ("BUSY", b"clipboard busy"),
    ("PATH_COPIED", b" path copied"),
    ("TOO_LARGE", b"too large"),
    ("COPIED", b"copied"),
    ("MPV", b": launch requested (mpv)"),
    ("OMACUT", b": launch requested (Omacut)"),
    ("XDG", b": launch requested"),
    ("BLOCKED", b"not opened: "),
    ("COLON", b": "),
    ("OVERSIZE", b"refused: exceeds 1 MiB limit"),
    ("CHANGED", b"file changed while loading"),
    ("BINARY", b"refused: binary or non-UTF-8 file"),
    ("MIXED", b"refused: mixed CRLF/LF (read-only)"),
    ("EXCEEDS", b"refused: file exceeds editor limit"),
];

fn expand_bpe(token: u8, pairs: &[[u8; 2]], out: &mut Vec<u8>) {
    if token < 128 {
        out.push(token);
    } else {
        let [a, b] = pairs[usize::from(token - 128)];
        expand_bpe(a, pairs, out);
        expand_bpe(b, pairs, out);
    }
}

fn generate_bpe(manifest_dir: &PathBuf) {
    let help_txt = manifest_dir.join("src").join("help.txt");
    println!("cargo:rerun-if-changed={}", help_txt.display());
    let raw = fs::read(&help_txt).expect("read src/help.txt");
    assert!(!raw.is_empty() && !raw.contains(&0));
    let mut corpus = [raw.as_slice(), &[0], FS_ERRORS].concat();
    for (_, s) in STATUSES {
        assert!(!s.is_empty() && s.len() <= 64 && s.iter().all(|b| (32..127).contains(b)));
        corpus.extend_from_slice(s);
        corpus.push(0);
    }
    assert!(corpus.is_ascii(), "BPE input must be ASCII");

    let mut stream = corpus.clone();
    let mut pairs: Vec<[u8; 2]> = Vec::new();
    while pairs.len() < 128 {
        let mut counts = [[0u16; 256]; 256];
        let mut best_count = 0u16;
        let mut best_pair = [0u8; 2];
        for w in stream.windows(2).filter(|w| !w.contains(&0)) {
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

    // Every reference points backwards. Bound nesting before recursive expansion.
    let mut depth = [0u8; 256];
    for (i, &[a, b]) in pairs.iter().enumerate() {
        assert!(usize::from(a.max(b)) < 128 + i);
        depth[128 + i] = 1 + depth[usize::from(a)].max(depth[usize::from(b)]);
        assert!(depth[128 + i] <= 16);
    }
    let mut decoded = Vec::with_capacity(corpus.len());
    for &t in &stream {
        assert!(usize::from(t) < 128 + pairs.len());
        expand_bpe(t, &pairs, &mut decoded);
    }
    // NUL is a literal, so this checks each record and its exact boundary.
    assert_eq!(decoded, corpus, "BPE round-trip mismatch");
    let errors = FS_ERRORS.strip_suffix(&[0]).unwrap().split(|&b| b == 0);
    let max = errors.clone().map(<[u8]>::len).max().unwrap();
    assert!(max <= 64 && errors.clone().all(|s| !s.is_empty()));
    let error_count = errors.count();
    assert!(error_count + STATUSES.len() <= u8::MAX as usize);
    let n = stream.iter().position(|&t| t == 0).unwrap();
    let help_lines = 1 + raw.iter().filter(|&&b| b == b'\n').count();
    let mut code = String::new();
    let _ = writeln!(code, "const HELP_LEN: usize = {};", raw.len());
    let _ = writeln!(code, "const HELP_LINES: usize = {};", help_lines);
    let _ = writeln!(code, "const ERROR_MAX: usize = {max};");
    let _ = writeln!(code, "const ERROR_COUNT: usize = {error_count};");
    let _ = writeln!(code, "impl Status {{");
    for (i, (name, _)) in STATUSES.iter().enumerate() {
        let id = 1 + error_count + i;
        let _ = writeln!(code, "    const {name}: Self = Self({id});");
    }
    let _ = writeln!(code, "}}");
    let _ = writeln!(code, "const PAIRS: &[[u8; 2]] = &{pairs:?};");
    let _ = writeln!(code, "const HELP_STREAM: &[u8] = &{:?};", &stream[..n]);
    // Length-prefix the encoded records so lookup can skip whole messages.
    let mut messages = Vec::new();
    for record in stream[n + 1..stream.len() - 1].split(|&t| t == 0) {
        messages.push(u8::try_from(record.len()).unwrap());
        messages.extend_from_slice(record);
    }
    let _ = writeln!(code, "const STATUS_STREAM: &[u8] = &{messages:?};");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    fs::write(out_dir.join("help_bpe.rs"), code).expect("write help_bpe.rs");
}

// Only a known compiler driver with a final, explicit -fuse-ld=bfd can use the GNU ld option.
fn explicit_bfd(flags: &str, linker: Option<&str>) -> bool {
    let driver = |name: &str| matches!(name.rsplit('/').next(), Some("cc" | "gcc" | "clang"));
    let mut flags = flags.split('\x1f');
    let mut bfd = false;
    while let Some(flag) = flags.next() {
        let option = match flag {
            "-C" | "--codegen" => flags.next(),
            _ => flag
                .strip_prefix("-C")
                .or_else(|| flag.strip_prefix("--codegen=")),
        };
        let Some((key, value)) = option.and_then(|opt| opt.split_once('=')) else {
            continue;
        };
        let many = match key {
            "link-arg" | "link_arg" => false,
            "link-args" | "link_args" => true,
            "linker" if !driver(value) => return false,
            "linker-flavor" | "linker_flavor" if !matches!(value, "gcc" | "gnu-cc") => {
                return false;
            }
            "linker-features" | "linker_features" if value.contains("+lld") => return false,
            _ => continue,
        };
        for arg in value.split(|c: char| many && c.is_whitespace()) {
            if let Some(ld) = arg.strip_prefix("-fuse-ld=") {
                bfd = ld == "bfd";
            } else if arg.starts_with('@') || arg.starts_with("--ld-path=") {
                return false;
            }
        }
    }
    bfd && linker.is_none_or(driver)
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
    generate_bpe(&manifest_dir);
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
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=RUSTC_LINKER");
    let flags = env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    if explicit_bfd(&flags, env::var("RUSTC_LINKER").ok().as_deref()) {
        println!("cargo:rustc-link-arg-bin=frn0=-Wl,--spare-dynamic-tags=0");
    }
    println!("cargo:rustc-link-arg-bin=frn0=-T{}", link_ld.display());
}
