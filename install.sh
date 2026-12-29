#!/usr/bin/env bash
# Installs rusllama and agent: a prebuilt release if there is one, otherwise from source.
set -euo pipefail

main() {
  local repo="malvernbright/rusllama"
  local version="${RUSLLAMA_VERSION:-latest}"
  local dir="${RUSLLAMA_INSTALL_DIR:-${HOME}/.local/bin}"
  local asset="" base status expected actual
  # Not local: the EXIT trap still needs it after main returns.
  tmp="$(mktemp -d)"
  trap 'rm -rf "${tmp}"' EXIT

  need curl
  need tar

  case "$(uname -s)/$(uname -m)" in
    Linux/x86_64 | Linux/amd64)
      # Release builds need AVX2.
      if grep -qw avx2 /proc/cpuinfo 2>/dev/null; then asset="linux-x86_64"; fi
      ;;
    Darwin/x86_64) asset="macos-x86_64" ;;
    Darwin/arm64) asset="macos-aarch64" ;;
  esac

  if [[ "${version}" == "latest" ]]; then
    base="https://github.com/${repo}/releases/latest/download"
  else
    base="https://github.com/${repo}/releases/download/${version}"
  fi

  status=404
  if [[ -n "${asset}" ]]; then
    local archive="rusllama-${asset}.tar.gz"
    status="$(curl --location --silent --show-error --output "${tmp}/${archive}" \
      --write-out '%{http_code}' "${base}/${archive}")" || die "download failed; check your connection"
  fi

  case "${status}" in
    200)
      curl --fail --location --silent --show-error "${base}/${archive}.sha256" -o "${tmp}/sum" ||
        die "the release has no checksum file"
      expected="$(awk '{print $1}' "${tmp}/sum")"
      if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "${tmp}/${archive}" | awk '{print $1}')"
      else
        need shasum
        actual="$(shasum -a 256 "${tmp}/${archive}" | awk '{print $1}')"
      fi
      [[ -n "${expected}" && "${actual}" == "${expected}" ]] || die "checksum verification failed"
      tar -xzf "${tmp}/${archive}" -C "${tmp}"
      ;;
    404)
      echo "No prebuilt release for this system, so building from source (this takes several minutes)."
      build_from_source "${repo}" "${version}"
      ;;
    *) die "download failed with HTTP ${status}" ;;
  esac

  [[ -x "${tmp}/rusllama" && -x "${tmp}/agent" ]] || die "expected binaries are missing"
  mkdir -p "${dir}"
  install -m 0755 "${tmp}/rusllama" "${dir}/rusllama"
  install -m 0755 "${tmp}/agent" "${dir}/agent"

  echo "Installed rusllama and agent to ${dir}"
  case ":${PATH}:" in
    *":${dir}:"*) ;;
    *) echo "Add this to your shell profile: export PATH=\"${dir}:\$PATH\"" ;;
  esac
  echo "Run: rusllama serve"
}

build_from_source() {
  local repo="$1" version="$2" tool missing=""
  for tool in cargo git cmake clang; do
    command -v "${tool}" >/dev/null 2>&1 || missing="${missing} ${tool}"
  done
  if [[ -n "${missing}" ]]; then
    echo "Missing build tools:${missing}" >&2
    echo "  Arch/CachyOS:  sudo pacman -S --needed rust git base-devel cmake clang openssl" >&2
    echo "  Ubuntu/Debian: sudo apt install git build-essential cmake clang pkg-config libssl-dev (Rust: https://rustup.rs)" >&2
    echo "  macOS:         xcode-select --install && brew install cmake rust" >&2
    exit 1
  fi
  local ref=()
  [[ "${version}" == "latest" ]] || ref=(--tag "${version}")
  cargo install --git "https://github.com/${repo}" ${ref[@]+"${ref[@]}"} --locked \
    --root "${tmp}/build" rusllama agent
  cp "${tmp}/build/bin/rusllama" "${tmp}/build/bin/agent" "${tmp}/"
}

need() { command -v "$1" >/dev/null 2>&1 || die "$1 is required"; }
die() {
  echo "error: $*" >&2
  exit 1
}

main "$@"
