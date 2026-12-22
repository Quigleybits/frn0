# <img src="contrib/frn0.svg" alt="frn0 logo" width="40" height="40" align="absmiddle"> frn0

*`frn0` is the zero-dependency static sibling of [`frn`](https://github.com/Quigleybits/frn) (`frn` = **file right now**, and short for **fern**, nature's branching file tree) — a pure stable `no_std` Rust static PIE Linux terminal file manager and TUI file browser (`< 100 KB` both in the GitHub Release build and via `cargo install`).*

Classic 64 KB machines like the Commodore 64 fit complete, responsive software into 64 KB because zero bloat came along for the ride. `frn0` brings that discipline to modern Linux — a 98.3 KB GitHub Release binary (~1.5× a C64's RAM) — while keeping Rust memory safety (`#![deny(unsafe_code)]` outside its isolated syscall and SSE2 modules), RAII `OwnedFd` descriptors, `openat2` folder containment, and per-root Landlock write confinement.

## At a glance (measured on Linux `x86_64`)

- **Binary size (GitHub Release / `./build.sh`):** `< 100 KB` stripped (`98.3 KB` / `98,280 B` with `rust-lld`, `98,304 B` with GNU `ld.bfd`, measured on `rustc 1.100.1`)
- **Binary size (`cargo install frn0 --locked`):** `< 100 KB` stripped (`99,864 B` with `rust-lld`, `99,888 B` with GNU `ld.bfd`, measured on `rustc 1.100.1`; exact size depends on Rust version and linker)
- **Dependencies:** `0` crates, `0` `libc`, `0` `core::fmt`, `0` shared libraries (`DT_NEEDED = 0`, `PT_INTERP = 0`)
- **Startup:** `~0.3 ms` cold start
- **Hardening:** static PIE (`ET_DYN`, `DF_1_PIE`) with kernel ASLR, strict W^X segments, and non-executable `PT_GNU_STACK`
- **Toolchain:** pure stable Rust (`edition = "2024"`)

## `frn` vs `frn0`

Two co-installable siblings in one family: **[`frn`](https://github.com/Quigleybits/frn)** is the full daily workstation TUI, and **`frn0`** is its zero-dependency static PIE companion.

| | [`frn`](https://github.com/Quigleybits/frn) | `frn0` (this repo) |
|---|---|---|
| Binary size | `~990 KB` (`< 1 MB`, glibc dynamic) | `98.3 KB` (`< 100 KB`, GitHub Release / `./build.sh`) or `99.9 KB` (`< 100 KB`, `cargo install`, `rustc 1.100.1`), static PIE `no_std` |
| Dependencies | `2` crates (`libc`, `unicode-segmentation`) | `0` crates, `0` `libc`, `0` shared libraries |
| First frame (standalone) | `~1.4 ms` | `~0.3 ms` |
| Editor & preview | `16 MB` editor, undo/redo, find, wrap, syntax coloring, raster headers, `inotify` live reload | `64 KiB` live preview, `1 MiB` UTF-8 editor with exact `CRLF`/`LF` preservation & atomic saves |
| Git UI | Sandboxed git status, diff, log, hunk staging, commit, push | None (use [`frn`](https://github.com/Quigleybits/frn) for git workflows) |

**Which one should you use?** Both take their colors from your terminal's ANSI-16 palette (so they follow Omarchy theme changes live), share the same core keybindings, and install side by side.

| Use case | `frn` | `frn0` |
|---|---|---|
| Daily workstation and coding-agent repos | **Pick this.** `inotify` live reload with `F8` follow, project-wide text search, syntax coloring, and a sandboxed git UI | Browse, filter, preview, and quick edits only |
| SSH boxes, containers, rescue shells, minimal Linux | Pre-built binary needs `glibc 2.36+`; the git UI needs a non-root user and user namespaces | **Pick this.** One `< 100 KB` static file with no `libc`, no loader, and no shared libraries: copy it over and run it |
| Popups, scratchpads, `GIT_EDITOR` | Full editor: undo/redo, find, word wrap | **Pick this.** Starts in `~0.3 ms`; edits UTF-8 files up to `1 MiB`, without undo |
| Untrusted repos and folders | **Pick this for repos.** local git (`status`, `diff`, `log`, `stage`, `commit`) runs inside Linux namespaces and Landlock; opt-in allowlisted push network steps run outside | The same `openat2` folder containment and Landlock-confined writes, with no git and zero crates |
| Large files and folders | **Pick this.** `16 MB` files; folders up to `100,000` entries | `1 MiB` files, `64 KiB` previews, `16,384` tree entries |

Kernel notes: `frn0` needs Linux `5.19+` (Landlock ABI 2) to save, create, rename, or Trash, and saves need a filesystem with `O_TMPFILE` and `RENAME_EXCHANGE` (ext4, btrfs, xfs, tmpfs; not FAT or NFS). Without them it still browses and previews. `frn` git status, diff, and log need Linux `6.2+`; stage, commit, and push need Linux `7.1+`.

## Requirements & scope

- **Platform:** Linux `x86_64` only (macOS, Windows, and ARM64 are not supported).
- **Kernel:** Linux `5.13+` for `openat2`, `statx` mount-ID checks, and Landlock (Linux `5.19+` / Landlock ABI `>= 2` with `REFER` is required for file writes, creates, renames, and Trash moves; browsing and live preview run without Landlock ABI 2).
- **Scope:** Fast directory browsing, recursive files-only filtering, live preview, quick UTF-8 editing, rename/create/Trash, path copy, and external open. No git UI, no syntax highlighting, no undo/redo, and no config file.
- **Known limit:** An overlong (> 32-byte) SGR mouse report split across separate reads after an Escape timeout falls back to literal text input instead of being discarded.

## Install

### `mise` (Omarchy / Linux — 1 line, pre-built static binary)

```sh
mise use -g github:Quigleybits/frn0
```

Omarchy's bundled `mise` automatically checks the Linux `x86_64` static tarball against the GitHub Releases API's SHA-256 digest and installs `frn0` in seconds without Cargo, the Arch User Repository, or `sudo`.
Use the tarball below to check `SHA256SUMS` yourself or install `frn0.svg` and `frn0.desktop` alongside the binary.

### Pre-built static binary (GitHub Releases — < 100 KB)

Download the latest static `x86_64` tarball (shipping the `98,280 B` `rust-lld` executable; `./build.sh` with GNU `ld.bfd` measures `98,304 B` on `rustc 1.100.1`; see the release notes and `SHA256SUMS` for archive size and digest) and `SHA256SUMS` from [GitHub Releases](https://github.com/Quigleybits/frn0/releases):

```sh
ver=0.1.8 # replace with the latest release tag
base="https://github.com/Quigleybits/frn0/releases/download/v$ver"
tgz="frn0-v$ver-x86_64-linux-static.tar.gz"
curl -fsSLO "$base/$tgz"
curl -fsSLO "$base/SHA256SUMS"
grep -F "  $tgz" SHA256SUMS | sha256sum -c - &&
  tar -xzf "$tgz" &&
  install -Dm755 "${tgz%.tar.gz}/frn0" ~/.local/bin/frn0

# Optional: desktop app launcher entry and icon
install -Dm644 "${tgz%.tar.gz}/frn0.svg" ~/.local/share/icons/hicolor/scalable/apps/frn0.svg
install -Dm644 "${tgz%.tar.gz}/frn0.desktop" ~/.local/share/applications/frn0.desktop
```

If you previously installed `frn0` as a local Arch package (`pacman -Qm frn0`), remove it with `sudo pacman -R frn0` and install the pre-built GitHub Release binary above instead.

### Install from crates.io (`cargo install` — < 100 KB)

Requires `x86_64` Linux, stable Rust (`edition = "2024"`), and a C linker driver (`cc`/`gcc`) with `rust-lld` (default) or GNU `ld.bfd`:

```sh
cargo install frn0 --locked
```

This produces a stripped static PIE binary (`99,864 B` with default `rust-lld`; `99,888 B` with GNU `ld.bfd` via `RUSTFLAGS="-C linker=gcc -C link-arg=-fuse-ld=bfd" cargo install frn0 --locked`, measured on `rustc 1.100.1` on Linux `x86_64`). Exact `cargo install` size varies with Rust version and linker; plain `cargo install` does not apply `./build.sh`'s extra LLVM size flags or strip ELF section headers, so the binary is `~1.5 KB` larger than the `< 100 KB` GitHub Release / `./build.sh` binary while keeping the exact same static PIE, zero-`libc`, zero-`core::fmt`, `openat2`, and Landlock security properties.

### Build from source (`./build.sh` — < 100 KB)

Requires `x86_64` Linux, stable Rust (`edition = "2024"`), a C linker driver (`cc`/`gcc`), `binutils` (`nm`, `strip`, `readelf`), and either `rust-lld` (default) or GNU `ld.bfd`:

```sh
./build.sh
./dist/frn0
```

`build.sh` builds with `--locked`, verifies zero `core::fmt` symbols in the unstripped binary, strips section headers, and writes the `< 100 KB` static PIE binary to `dist/frn0` (`98,280 B` with `rust-lld`, `98,304 B` with GNU `ld.bfd`, measured on `rustc 1.100.1`). To build with GNU `ld.bfd`:

```sh
RUSTFLAGS="-C linker=gcc -C link-arg=-fuse-ld=bfd" ./build.sh
```

Run host unit tests with:

```sh
cargo test --lib --locked
```

## Quick start & CLI usage

```sh
frn0                            # browse the current directory
frn0 /path/to/dir               # browse a specific directory
frn0 src/main.rs                # open a file directly in the editor
frn0 newfile.txt                # edit a new file (created on first save)
frn0 src/main.rs:42             # open a file at line 42
frn0 src/main.rs:42:5           # open a file at line 42, column 5
frn0 +42 src/main.rs            # +LINE[:COL] before or after -- (frn0 -- +42:5 src/main.rs)
frn0 -- -- file                 # -- and doubled -- -- (sudoedit / less v / $EDITOR)
GIT_EDITOR=frn0 git commit      # works directly as EDITOR, SUDO_EDITOR, and GIT_EDITOR
frn0 --version                  # print version (-V)
frn0 --help                     # print usage (-h)
```

Opening a non-existent file in an existing folder starts an empty editor buffer and writes nothing until the first save (`Ctrl-S` or Save at quit), which stages an unnamed `O_TMPFILE` in the Landlock-confined worker and publishes it exclusively via `linkat` — quitting without saving leaves nothing on disk. The first save applies your umask, so a write-only umask such as `0477` creates a file that you cannot read back until you change its mode. `FILE:LINE[:COL]` falls back to the literal name: if neither `notes:40` nor `notes` exists, `frn0 notes:40` starts a new file named `notes:40` at line 1. `+LINE[:COL]` always sets a position, and it works before or after `--` (matching `less`'s `v` command), and an extra leading `--` after `--` is skipped when another argument follows (matching `sudoedit`); a lone `frn0 -- +42` or `frn0 -- --` is treated as a literal filename. CLI symlink targets (including symlinks pointing inside the same folder or through an intermediate symlink directory) are refused with `symlink blocked` before entering the terminal — open the real path instead.

Press `F1` (or `Alt-H`) in browse, preview, edit, or input-field modes for the in-app keybindings overlay (ignored during confirmation prompts), `Ctrl-L` to jump directly to a folder or file via the path bar, and `Ctrl-Q` to quit.

## Features

- **Bounded directory tree & SSE2 filter:** lazy-loaded arena tree (up to `16,384` entries, `1 MiB` name pool — stopping directory loading once the pool is full — depth `12`, skipping `.git`) with instant flat files-only recursive substring filtering as you type.
- **Bounded preview & UTF-8 editor:** reads at most `64 KiB` for live previews (detecting binary files safely and refusing symlinks/FIFOs/devices) and edits UTF-8 files up to `1 MiB`, preserving pure `LF` or `CRLF` line endings and final-newline state while refusing mixed `CRLF`/`LF` files cleanly, with offline Unicode 18.0.0 (`UAX #11`) display widths.
- **Safe file operations:** inline rename (`F2` / `Alt-R` / `Shift-Right`), nested file or folder creation (`Ctrl-N`, trailing `/` makes a folder), confirmed freedesktop Trash moves (`Delete`, never permanent unlink), live verified full-path copy (`Ctrl-C` via `wl-copy` sealed `memfd` or `75 KiB`-capped OSC 52), and external launch (`Alt-O`; in the tree, `Enter` tries the media opener for recognised extensions first, and sends other files detected as binary to `xdg-open`).
- **Terminal & mouse:** direct-syscall raw mode, DEC 2026 synchronized frames, `CSI ?7l` autowrap guard, SGR 1006 button-event mouse (click, wheel, drag divider, drag-select auto-copy), and clean terminal restore on exit, `SIGTERM`/`SIGINT`, `SIGHUP`/`SIGQUIT` (unless inherited as ignored), and fatal crash signals (`SIGSEGV`/`SIGBUS`/`SIGABRT`). Releasing a drag copies the selection at once and replaces the clipboard. A selection across rows also copies text clipped at the right edge.
- **Quit without a prompt:** when frn0 handles `SIGINT`, `SIGTERM`, or end of input, it exits with status `0` and discards unsaved edits without prompting. A blocking operation can delay this. A zero exit status from `$EDITOR` or `sudoedit` does not prove a save.

## Security model

- **Memory safety boundary:** `#![deny(unsafe_code)]` across the entire crate outside `src/sys.rs` (raw Linux syscalls, RAII `OwnedFd`, `MmapBytes`/`MmapVec`) and `src/core/simd.rs` (SSE2 helpers).
- **Folder containment:** pins the opened workspace root descriptor and resolves lookups beneath the pinned workspace root (tree walks, previews, opens, saves, creates, and renames) through `openat2` (`RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_XDEV`) plus `statx` mount-ID verification (external launches pin targets beneath the root with `RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS`; CLI arguments resolve through `openat2(RESOLVE_NO_SYMLINKS)` and refuse all symlink components before pinning, while the `Ctrl-L` path bar pins the target inode before opening files, resolving regular-file symlinks via their pinned canonical path). `Ctrl-L` navigation, including `Tab` completion, follows folder symlinks, so it can move the root to a folder outside the current one.
- **Landlock write confinement:** file saves, creates, renames, first-use Trash directory bootstrap, and Trash moves run inside short-lived forked children confined by Linux Landlock (`ABI >= 2` with `REFER`): saves, creates, and renames are scoped to the pinned root directory; first-use Trash directory bootstrap runs under a dedicated worker scoped to the deepest existing trusted ancestor directory, and Trash moves run under a worker scoped to the pinned root and verified `0700` Trash directory (never permanent unlink; the parent process may repair permissions on an existing `Trash` directory before launching the move worker).
- **Hardened atomic saves:** creates an unnamed `O_TMPFILE` in the target's parent directory, links it into a random private `0700` staging directory, and swaps via cross-directory `renameat2(RENAME_EXCHANGE)`, preserving ownership, permissions (stripping setuid/setgid), and non-capability xattrs/ACLs (including `user.*` xattrs and POSIX ACLs while dropping `security.capability`), and refusing hard-linked targets and external conflicts. If the parent folder moves during a save, frn0 reports `save unverified`, keeps the buffer dirty, and can leave a private `0700` `.frn0-s.*` staging folder. Check that folder before you delete it, because it can hold the old or new file contents.
- **Terminal & launcher defense:** sanitizes C0/C1 controls, ANSI escapes, bidi overrides, and invisible/tag characters before drawing; enforces bracketed-paste taint and SGR stream validation; external launches refuse `.desktop`, `.directory`, and `.kdelnk` names, strip `LD_*`, enforce absolute-only `PATH`, close descriptors `>= 3`, and re-verify symlink-free target identity right before `execveat`.
- **Launch limits:** the refusal is by name only. It matches the last extension of the selected entry, its resolved target, or the root, in any ASCII case and after trailing dots and spaces. frn0 checks names only when refusing launcher entries; it can read file contents for previews, and your external handler interprets the contents of files you open with it. Helpers inherit all other environment variables. A launch waits, with no time limit, until the helper program starts or fails, so a helper that stalls before it starts also stalls frn0.
- **Prompt input:** when a prompt opens with input pending, frn0 drops the rest of that burst until input pauses for 50 ms, so only a fresh key answers it. Text pasted without bracketed-paste markers, or with a start marker that the terminal splits with delays, can reach a prompt as typed keys.

## Keys

### Tree or editor

| Key | Action |
|---|---|
| `F1` / `Alt-H` | Toggle in-app help (browse, preview, edit, and input fields; ignored during confirmation prompts) |
| `Ctrl-L` | Edit path bar (supports `~`, `Tab` folder completion, jumping to files or folders) |
| `Ctrl-C` | Copy live verified full path (`wl-copy` or OSC 52) |
| `Alt-O` | Open selected file externally |
| `Ctrl-S` | Save open file (works from tree or editor) |
| `Ctrl-R` | Reload tree and clean file |
| `Ctrl-Left` / `Ctrl-Right` | Focus tree (repeat to select open file) / Focus editor |
| `Alt--` / `Alt-=` (`Ctrl-Shift-Left`/`Right`) | Resize tree pane |
| Mouse | Click, wheel scroll, drag divider, drag-select copy |
| `Ctrl-Q` | Quit (prompts `S` save, `D` discard, `Esc` cancel if dirty) |

### Tree

| Key | Action |
|---|---|
| `Up`/`Down`, `PgUp`/`PgDn`, `Home`/`End` | Move selection (`Up`/`Left` at top selects path bar) |
| `Right` / `Left` | Open folder or rename file / Close folder or jump to parent |
| `Enter` | Toggle folder, edit UTF-8 file, or open externally (recognised media extensions use the media opener first; other binaries go to `xdg-open`) |
| `F2` / `Alt-R` / `Shift-Right` | Rename selected file or folder |
| `Ctrl-N` | New file or folder (trailing `/` creates folder) |
| `Delete` | Move selected item to freedesktop Trash (`Enter` confirms, `Esc` cancels) |
| `Alt-Up` | Move tree root to parent directory |
| Letters / `Backspace` / `Esc` | Flat files-only recursive filter / edit / clear |

### Edit pane & input fields

| Key | Action |
|---|---|
| Arrows, `Home`/`End`, `PgUp`/`PgDn` | Move cursor in editor |
| `Tab` (path bar, `Ctrl-L`) | Complete/cycle folders (in the editor, `Tab` inserts a literal tab character) |
| `Right` at end (path bar / rename) | Accept ghost hint (path bar) or select all (path bar / rename) |
| `Ctrl-A` / `Ctrl-W` (`Alt-Backspace`) / `Ctrl-U` | Select all / delete word / clear line field |
| `Enter` / `Esc` | Confirm / cancel field or prompt |

## License & security reporting

Released under the [MIT License](LICENSE) (including attribution for the offline Unicode width table data in `src/core/width_table.rs`). Report bugs on [GitHub Issues](https://github.com/Quigleybits/frn0/issues) or submit security findings privately via [GitHub security advisories](https://github.com/Quigleybits/frn0/security/advisories/new).

Machine-readable tool summary for AI agents: [llms.txt](llms.txt).
