#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

FRN0_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$FRN0_DIR/target}"

DIST_DIR="${FRN0_DIST_DIR:-$FRN0_DIR/dist}"
mkdir -p "$DIST_DIR"

BASE_RUSTFLAGS="-C llvm-args=-enable-machine-outliner -C llvm-args=-inline-threshold=10 -C llvm-args=-min-jump-table-entries=16"
LINKER_FLAG=""
case "${FRN0_LINKER:-}" in
    ""|lld) ;;
    bfd) LINKER_FLAG="-C link-arg=-fuse-ld=bfd" ;;
    *)
        echo "ERROR: unsupported FRN0_LINKER='${FRN0_LINKER}' (expected 'lld' or 'bfd')" >&2
        exit 2
        ;;
esac

if [[ -n "${CARGO_ENCODED_RUSTFLAGS:-}" ]]; then
    _sep=$'\x1f'
    _base_enc="-C${_sep}llvm-args=-enable-machine-outliner${_sep}-C${_sep}llvm-args=-inline-threshold=10${_sep}-C${_sep}llvm-args=-min-jump-table-entries=16"
    if [[ -n "$LINKER_FLAG" ]]; then
        _base_enc="${_base_enc}${_sep}-C${_sep}link-arg=-fuse-ld=bfd"
    fi
    export CARGO_ENCODED_RUSTFLAGS="${_base_enc}${_sep}${CARGO_ENCODED_RUSTFLAGS}"
    unset RUSTFLAGS
elif [[ -n "${RUSTFLAGS:-}" ]]; then
    export RUSTFLAGS="$BASE_RUSTFLAGS ${LINKER_FLAG:+$LINKER_FLAG }$RUSTFLAGS"
else
    export RUSTFLAGS="$BASE_RUSTFLAGS${LINKER_FLAG:+ $LINKER_FLAG}"
fi

if [[ ! -f "$FRN0_DIR/Cargo.lock" ]]; then
    echo "ERROR: missing required lockfile $FRN0_DIR/Cargo.lock" >&2
    exit 1
fi

cargo build --manifest-path "$FRN0_DIR/Cargo.toml" --locked --release --config 'profile.release.strip=false' --target x86_64-unknown-linux-gnu

BIN_UNSTRIPPED="$CARGO_TARGET_DIR/x86_64-unknown-linux-gnu/release/frn0"
BIN_DST="$DIST_DIR/frn0"

# Gate: ensure populated symbol table and zero core::fmt symbols (consume full nm output; check exact grep exit code).
NM_OUT="$(nm -C "$BIN_UNSTRIPPED")"
if [[ -z "$NM_OUT" ]]; then
    echo "ERROR: empty symbol table in $BIN_UNSTRIPPED!" >&2
    exit 1
fi
set +e
FMT_MATCHES="$(printf '%s\n' "$NM_OUT" | grep -E '(^|[^[:alnum:]_])core::fmt')"
GREP_RC=$?
set -e
if [[ "$GREP_RC" -eq 0 ]]; then
    echo "ERROR: core::fmt symbols detected in $BIN_UNSTRIPPED!" >&2
    printf '%s\n' "$FMT_MATCHES" >&2
    exit 1
elif [[ "$GREP_RC" -ne 1 ]]; then
    echo "ERROR: grep failed with exit code $GREP_RC while checking core::fmt symbols!" >&2
    exit 1
fi

cp -f "$BIN_UNSTRIPPED" "$BIN_DST"
strip --strip-all --strip-section-headers -R .comment -R '.note*' -R .eh_frame -R .eh_frame_hdr "$BIN_DST"
chmod 755 "$BIN_DST"

SIZE="$(stat -c%s "$BIN_DST")"
MAX_BYTES=100000
if (( SIZE >= MAX_BYTES )); then
    echo "ERROR: $BIN_DST size $SIZE bytes is >= $MAX_BYTES bytes!" >&2
    exit 1
fi
echo "=== frn0 build complete ==="
echo "Binary : $BIN_DST"
echo "Size   : $SIZE bytes ($(( (SIZE + 1023) / 1024 )) KiB)"
echo "core::fmt symbols: 0"
file "$BIN_DST"
READELF_H="$(readelf -h "$BIN_DST")"
grep -E 'Type:|Entry point' <<< "$READELF_H"
readelf -l "$BIN_DST"
ldd "$BIN_DST" || true
