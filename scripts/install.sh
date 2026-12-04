#!/bin/sh
# Minimal fail-closed installer for prebuilt Carnot GitHub Release binaries.
# Verifies SHA-256 checksums before extracting.
#
# Environment overrides:
#   CARNOT_VERSION      Tag to install (e.g. v0.1.4); defaults to latest GitHub Release
#   CARNOT_INSTALL_DIR  Destination directory (default: $HOME/.local/bin)
#   CARNOT_LIBC         Linux libc target: musl (default) or gnu
#   CARNOT_REPO         GitHub repo slug (default: mediavee/carnot)

set -eu

REPO="${CARNOT_REPO:-mediavee/carnot}"
INSTALL_DIR="${CARNOT_INSTALL_DIR:-${HOME}/.local/bin}"
LIBC="${CARNOT_LIBC:-musl}"

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "error: required command '$1' not found" >&2
        exit 1
    fi
}

need_cmd curl
need_cmd tar

OS="$(uname -s)"
ARCH="$(uname -m)"

case "${OS}" in
    Darwin)
        case "${ARCH}" in
            arm64|aarch64) TARGET="aarch64-apple-darwin" ;;
            x86_64)        TARGET="x86_64-apple-darwin" ;;
            *) echo "error: unsupported macOS architecture: ${ARCH}" >&2; exit 1 ;;
        esac
        ;;
    Linux)
        case "${ARCH}" in
            x86_64|amd64)  TARGET="x86_64-unknown-linux-${LIBC}" ;;
            arm64|aarch64) TARGET="aarch64-unknown-linux-${LIBC}" ;;
            *) echo "error: unsupported Linux architecture: ${ARCH}" >&2; exit 1 ;;
        esac
        ;;
    *)
        echo "error: unsupported OS: ${OS} (build from source with Cargo on Windows)" >&2
        exit 1
        ;;
esac

if [ -n "${CARNOT_VERSION:-}" ]; then
    TAG="${CARNOT_VERSION}"
else
    TAG="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
        | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
        | head -n 1)"
    if [ -z "${TAG}" ]; then
        echo "error: could not resolve latest release tag from ${REPO}" >&2
        exit 1
    fi
fi

VER="${TAG#v}"
ARCHIVE="carnot-${VER}-${TARGET}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

TMPDIR_WORK="$(mktemp -d)"
trap 'rm -rf "${TMPDIR_WORK}"' EXIT INT TERM

echo "Downloading ${ARCHIVE} (${TAG})..."
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMPDIR_WORK}/${ARCHIVE}"
curl -fsSL "${BASE_URL}/${ARCHIVE}.sha256" -o "${TMPDIR_WORK}/${ARCHIVE}.sha256"

echo "Verifying SHA-256 checksum..."
(
    cd "${TMPDIR_WORK}"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -c "${ARCHIVE}.sha256"
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 -c "${ARCHIVE}.sha256"
    else
        echo "error: neither sha256sum nor shasum found; refusing unverified install" >&2
        exit 1
    fi
)

mkdir -p "${INSTALL_DIR}"
tar -xzf "${TMPDIR_WORK}/${ARCHIVE}" -C "${TMPDIR_WORK}" carnot
install -m 0755 "${TMPDIR_WORK}/carnot" "${INSTALL_DIR}/carnot"

echo "Installed: ${INSTALL_DIR}/carnot"
"${INSTALL_DIR}/carnot" --version
case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *) echo "Add ${INSTALL_DIR} to PATH: export PATH=\"${INSTALL_DIR}:\$PATH\"" ;;
esac
