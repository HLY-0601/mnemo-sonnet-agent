#!/bin/sh
# mcpscope installer.
#   curl -fsSL https://raw.githubusercontent.com/HLY-0601/mcpscope/main/install.sh | sh
# Env: VERSION=1.2.3 (default: latest), PREFIX=/usr/local (default: ~/.local)
set -eu

REPO="HLY-0601/mcpscope"
VERSION="${VERSION:-latest}"
PREFIX="${PREFIX:-$HOME/.local}"

say() { printf '  %s\n' "$*"; }
die() { printf '  error: %s\n' "$*" >&2; exit 1; }

os=$(uname -s | tr '[:upper:]' '[:lower:]')
case "$os" in
  darwin) os=darwin ;;
  linux)  os=linux ;;
  *) die "unsupported OS: $os (build from source: go install github.com/$REPO@latest)" ;;
esac

arch=$(uname -m)
case "$arch" in
  x86_64|amd64) arch=amd64 ;;
  arm64|aarch64) arch=arm64 ;;
  *) die "unsupported architecture: $arch" ;;
esac

if [ "$VERSION" = "latest" ]; then
  url="https://github.com/$REPO/releases/latest/download/mcpscope-$os-$arch.tar.gz"
else
  url="https://github.com/$REPO/releases/download/v$VERSION/mcpscope-$os-$arch.tar.gz"
fi

say "installing mcpscope ($os/$arch)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

if command -v curl >/dev/null 2>&1; then
  curl -fsSL "$url" -o "$tmp/mcpscope.tar.gz" || die "download failed: $url"
elif command -v wget >/dev/null 2>&1; then
  wget -q "$url" -O "$tmp/mcpscope.tar.gz" || die "download failed: $url"
else
  die "need curl or wget"
fi

tar xzf "$tmp/mcpscope.tar.gz" -C "$tmp" || die "bad archive"
mkdir -p "$PREFIX/bin"
install -m 0755 "$tmp/mcpscope" "$PREFIX/bin/mcpscope" 2>/dev/null \
  || { cp "$tmp/mcpscope" "$PREFIX/bin/mcpscope" && chmod 0755 "$PREFIX/bin/mcpscope"; }

say "installed to $PREFIX/bin/mcpscope"
case ":$PATH:" in
  *":$PREFIX/bin:"*) ;;
  *) say "add this to your shell profile: export PATH=\"$PREFIX/bin:\$PATH\"" ;;
esac

"$PREFIX/bin/mcpscope" version || true
say "next: mcpscope demo"
