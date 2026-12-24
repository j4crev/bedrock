#!/bin/sh
# Builds hardened, self-contained C ABI libraries for the Blood port:
#   - build/libbedrock.a          (localized static archive exporting ONLY the 12 bedrock.h symbols)
#   - build/libbedrock.{so,dylib} (single self-contained shared library exporting ONLY the 12 symbols)
#
# Both artifacts embed `capi_shim.c` (trap firewall) and hide all internal `blood_bedrock_*`,
# `blood_*`, and test-only symbols so callers cannot bypass the trap firewall or suffer symbol clashes.

set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$SCRIPT_DIR"

OUT_DIR="${1:-build}"
mkdir -p "$OUT_DIR"

RAW_STATIC="${OUT_DIR}/libbedrock_blood.a"
REL_STATIC="${OUT_DIR}/libbedrock.a"

OS="$(uname -s)"
if [ "$OS" = "Darwin" ]; then
    SHARED_EXT="dylib"
else
    SHARED_EXT="so"
fi
REL_SHARED="${OUT_DIR}/libbedrock.${SHARED_EXT}"

echo "==> Building Blood staticlib (${RAW_STATIC})..."
blood build bedrock --emit staticlib -o "$RAW_STATIC"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/bedrock-blood-capi.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

echo "==> Packaging localized release static library (${REL_STATIC})..."
COMBINED_OBJ="${TMP_DIR}/libbedrock_combined.o"
if [ "$OS" = "Darwin" ]; then
    ld -r -all_load "$RAW_STATIC" -exported_symbols_list bedrock.exp -o "$COMBINED_OBJ"
else
    ld -r --whole-archive "$RAW_STATIC" --no-whole-archive -o "$COMBINED_OBJ"
    objcopy --keep-global-symbols=bedrock.syms "$COMBINED_OBJ"
fi
rm -f "$REL_STATIC"
ar rcs "$REL_STATIC" "$COMBINED_OBJ"

echo "==> Linking single self-contained shared library (${REL_SHARED})..."
if [ "$OS" = "Darwin" ]; then
    clang -shared -fPIC \
        -Wl,-force_load,"$RAW_STATIC" \
        -Wl,-exported_symbols_list,bedrock.exp \
        -Wl,-install_name,@rpath/libbedrock.dylib \
        -lpthread -ldl -lm \
        -o "$REL_SHARED"
else
    clang -shared -fPIC \
        -Wl,--whole-archive "$RAW_STATIC" -Wl,--no-whole-archive \
        -Wl,--version-script=bedrock.map \
        -Wl,-soname,libbedrock.so \
        -lpthread -ldl -lm \
        -o "$REL_SHARED"
fi

echo "==> Verifying exported symbol tables (must match exact 12 bedrock.h symbols)..."
EXPECTED_SORTED="${TMP_DIR}/expected.txt"
sort bedrock.syms > "$EXPECTED_SORTED"

verify_exported_syms() {
    lib_path="$1"
    is_shared="$2"
    actual_file="$3"
    if [ "$OS" = "Darwin" ]; then
        nm -g --defined-only "$lib_path" | awk 'NF == 3 && $2 ~ /^[A-Z]$/ { sub(/^_/, "", $3); print $3 }' | sort -u > "$actual_file"
    elif [ "$is_shared" = "1" ]; then
        nm -D --defined-only "$lib_path" | awk 'NF == 3 && $2 ~ /^[A-Z]$/ && $3 !~ /^BEDROCK_/ { sub(/@@.*$/, "", $3); print $3 }' | sort -u > "$actual_file"
    else
        nm -g --defined-only "$lib_path" | awk 'NF == 3 && $2 ~ /^[A-Z]$/ { print $3 }' | sort -u > "$actual_file"
    fi
    if ! diff -u "$EXPECTED_SORTED" "$actual_file"; then
        echo "error: ${lib_path} exported symbols do not match bedrock.syms!" >&2
        exit 1
    fi
}

verify_exported_syms "$REL_STATIC" 0 "${TMP_DIR}/actual_static.txt"
verify_exported_syms "$REL_SHARED" 1 "${TMP_DIR}/actual_shared.txt"

echo "ok: built and verified ${REL_STATIC} and ${REL_SHARED} (exactly 12 canonical bedrock_* symbols exported)"
