#!/usr/bin/env bash
set -euo pipefail

REPO="malvernbright/rusllama"
VERSION="${RUSLLAMA_VERSION:-latest}"
INSTALL_DIR="${RUSLLAMA_INSTALL_DIR:-${HOME}/.local/bin}"

if ! command -v curl >/dev/null 2>&1; then
  echo "error: curl is required" >&2
  exit 1
fi
if ! command -v tar >/dev/null 2>&1; then
  echo "error: tar is required" >&2
  exit 1
fi

os="$(uname -s)"
arch="$(uname -m)"
case "${os}/${arch}" in
  Linux/x86_64|Linux/amd64) asset="linux-x86_64" ;;
  Darwin/x86_64) asset="macos-x86_64" ;;
  Darwin/arm64|Darwin/aarch64) asset="macos-aarch64" ;;
  *)
    echo "error: unsupported platform: ${os} ${arch}" >&2
    echo "Supported platforms: Linux x86_64, macOS x86_64, macOS arm64." >&2
    exit 1
    ;;
esac

if [[ "${VERSION}" == "latest" ]]; then
  release_url="https://github.com/${REPO}/releases/latest/download"
else
  release_url="https://github.com/${REPO}/releases/download/${VERSION}"
fi
archive="rusllama-${asset}.tar.gz"
tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT

curl --fail --location --silent --show-error "${release_url}/${archive}" -o "${tmp}/${archive}"
curl --fail --location --silent --show-error "${release_url}/${archive}.sha256" -o "${tmp}/${archive}.sha256"
expected="$(awk '{print $1}' "${tmp}/${archive}.sha256")"
if command -v sha256sum >/dev/null 2>&1; then
  actual="$(sha256sum "${tmp}/${archive}" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
  actual="$(shasum -a 256 "${tmp}/${archive}" | awk '{print $1}')"
else
  echo "error: sha256sum or shasum is required to verify the release" >&2
  exit 1
fi
if [[ -z "${expected}" || "${actual}" != "${expected}" ]]; then
  echo "error: release checksum verification failed" >&2
  exit 1
fi

tar -xzf "${tmp}/${archive}" -C "${tmp}"
if [[ ! -x "${tmp}/rusllama" || ! -x "${tmp}/agent" ]]; then
  echo "error: release archive is missing expected binaries" >&2
  exit 1
fi
mkdir -p "${INSTALL_DIR}"
install -m 0755 "${tmp}/rusllama" "${INSTALL_DIR}/rusllama"
install -m 0755 "${tmp}/agent" "${INSTALL_DIR}/agent"

echo "Installed rusllama and agent to ${INSTALL_DIR}"
case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *) echo "Add this to your shell profile: export PATH=\"${INSTALL_DIR}:\$PATH\"" ;;
esac
echo "Run: rusllama serve"