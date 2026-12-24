#!/bin/sh
# Bedrock installer for Linux and macOS (x86_64 and aarch64).
# Downloads the prebuilt GitHub Release archive containing:
#   - bin/bedrock
#   - lib/libbedrock.a and lib/libbedrock.{so,dylib}
#   - include/bedrock.h
#
# Environment overrides:
#   BEDROCK_VERSION  Release tag to install (e.g. "v0.1.0"; default: latest)
#   BEDROCK_PREFIX   Installation prefix (default: "$HOME/.local")
#   BEDROCK_REPO     GitHub repository (default: "j4crev/bedrock")

set -eu

REPO="${BEDROCK_REPO:-j4crev/bedrock}"
PREFIX="${BEDROCK_PREFIX:-$HOME/.local}"
VERSION="${BEDROCK_VERSION:-}"

say() {
    printf '%s\n' "$*"
}

err() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        err "required command '$1' not found on PATH"
    fi
}

detect_target() {
    os="$(uname -s)"
    arch="$(uname -m)"

    case "$os" in
        Linux)
            case "$arch" in
                x86_64|amd64)   printf 'x86_64-unknown-linux-gnu' ;;
                aarch64|arm64)  printf 'aarch64-unknown-linux-gnu' ;;
                *) err "unsupported Linux architecture: $arch (supported: x86_64, aarch64)" ;;
            esac
            ;;
        Darwin)
            case "$arch" in
                arm64|aarch64)  printf 'aarch64-apple-darwin' ;;
                x86_64)         printf 'x86_64-apple-darwin' ;;
                *) err "unsupported macOS architecture: $arch (supported: arm64, x86_64)" ;;
            esac
            ;;
        *)
            err "unsupported operating system: $os (supported: Linux, macOS)"
            ;;
    esac
}

resolve_latest_version() {
    api_url="https://api.github.com/repos/${REPO}/releases/latest"
    tag="$(curl -fsSL -H 'Accept: application/vnd.github+json' "$api_url" \
        | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
        | head -n 1)"
    if [ -z "$tag" ]; then
        err "failed to resolve latest release tag from ${api_url} (set BEDROCK_VERSION=v0.1.0 explicitly)"
    fi
    printf '%s' "$tag"
}

validate_repo() {
    case "$1" in
        ''|*[!A-Za-z0-9._/-]*|*..*|/*|*/|*//* )
            err "invalid BEDROCK_REPO value: '$1'"
            ;;
        */*) ;;
        *) err "invalid BEDROCK_REPO value (expected owner/repo): '$1'" ;;
    esac
}

validate_version() {
    case "$1" in
        ''|*[!A-Za-z0-9._+-]*|*..*|-*)
            err "invalid release version tag: '$1'"
            ;;
    esac
}

verify_checksum() {
    archive_path="$1"
    archive_name="$2"
    sums_path="$3"

    expected="$(awk -v f="$archive_name" '
        {
            name = $2
            sub(/^\*/, "", name)
            if (name == f) { print tolower($1); exit }
        }
    ' "$sums_path")"
    case "$expected" in
        [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]) ;;
        *) err "valid SHA-256 checksum for '${archive_name}' not found in SHA256SUMS.txt" ;;
    esac

    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "$archive_path" | awk '{ print tolower($1) }')"
    elif command -v shasum >/dev/null 2>&1; then
        actual="$(shasum -a 256 "$archive_path" | awk '{ print tolower($1) }')"
    elif command -v openssl >/dev/null 2>&1; then
        actual="$(openssl dgst -sha256 "$archive_path" | awk '{ print tolower($NF) }')"
    else
        err "cannot verify archive integrity: none of sha256sum, shasum, or openssl found on PATH"
    fi

    if [ "$actual" != "$expected" ]; then
        err "SHA-256 mismatch for ${archive_name} (expected ${expected}, got ${actual})"
    fi
}

main() {
    need_cmd curl
    need_cmd tar
    need_cmd uname

    validate_repo "$REPO"

    target="$(detect_target)"
    if [ -z "$VERSION" ]; then
        VERSION="$(resolve_latest_version)"
    fi
    case "$VERSION" in
        v*) ;;
        *) VERSION="v${VERSION}" ;;
    esac
    validate_version "$VERSION"

    archive_base="bedrock-${VERSION}-${target}"
    archive_name="${archive_base}.tar.gz"
    base_url="https://github.com/${REPO}/releases/download/${VERSION}"

    tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/bedrock-install.XXXXXX")"
    trap 'rm -rf "$tmp_dir"' EXIT INT TERM

    say "Downloading bedrock ${VERSION} for ${target}..."
    curl -fsSL "${base_url}/${archive_name}" -o "${tmp_dir}/${archive_name}"
    if ! curl -fsSL "${base_url}/SHA256SUMS.txt" -o "${tmp_dir}/SHA256SUMS.txt"; then
        err "failed to download ${base_url}/SHA256SUMS.txt; refusing to install unverified archive"
    fi
    verify_checksum "${tmp_dir}/${archive_name}" "${archive_name}" "${tmp_dir}/SHA256SUMS.txt"

    tar -xzf "${tmp_dir}/${archive_name}" -C "$tmp_dir"
    stage="${tmp_dir}/${archive_base}"

    mkdir -p "${PREFIX}/bin" "${PREFIX}/lib" "${PREFIX}/include"
    cp "${stage}/bin/bedrock" "${PREFIX}/bin/bedrock"
    chmod 755 "${PREFIX}/bin/bedrock"
    cp "${stage}/lib/libbedrock.a" "${PREFIX}/lib/libbedrock.a"
    if [ -f "${stage}/lib/libbedrock.so" ]; then
        cp "${stage}/lib/libbedrock.so" "${PREFIX}/lib/libbedrock.so"
    fi
    if [ -f "${stage}/lib/libbedrock.dylib" ]; then
        cp "${stage}/lib/libbedrock.dylib" "${PREFIX}/lib/libbedrock.dylib"
    fi
    cp "${stage}/include/bedrock.h" "${PREFIX}/include/bedrock.h"

    say ""
    say "Installed bedrock ${VERSION} into ${PREFIX}:"
    say "  CLI:     ${PREFIX}/bin/bedrock"
    say "  Library: ${PREFIX}/lib/libbedrock.a"
    say "  Header:  ${PREFIX}/include/bedrock.h"

    case ":${PATH}:" in
        *":${PREFIX}/bin:"*) ;;
        *)
            say ""
            say "Add ${PREFIX}/bin to your PATH:"
            say "  export PATH=\"${PREFIX}/bin:\$PATH\""
            ;;
    esac

    if ! command -v clang >/dev/null 2>&1; then
        say ""
        say "Note: 'clang' (LLVM 17+) was not found on PATH; install clang and run 'bedrock doctor'."
    else
        say ""
        say "Run 'bedrock doctor' to verify your native toolchain."
    fi
}

main "$@"
