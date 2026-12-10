#!/usr/bin/env bash

set -euo pipefail

REPO_URL="https://github.com/CrispStrobe/CrispASR"
SOURCE_DIR="${CRISPASR_SOURCE_DIR:-CrispASR}"
FINAL_BIN_DIR="bin"
FINAL_BIN_NAME="crispasr"
QUANTIZE_BIN_NAME="crispasr-quantize"
# CrispASR version the paper's results are produced with. Override with CRISPASR_REF=<tag|commit>.
CRISPASR_REF="${CRISPASR_REF:-v0.8.55}"
# Only what this repo uses: the CLI, the shared library the session runner loads, and the
# quantizer (added below). A full build at v0.8.55 fails to link an unrelated test on macOS.
BUILD_TARGET="${BUILD_TARGET:-crispasr-cli crispasr-lib}"

usage() {
	cat <<'EOF'
Usage: ./build_binary.sh [--help]

Builds CrispASR from source and installs bin/crispasr and bin/crispasr-quantize.
Set CRISPASR_SOURCE_DIR to use a different source checkout directory.
Set BUILD_JOBS to override the detected parallel build job count.
CRISPASR_REF pins the version (default v0.8.55, the version the paper uses).
BUILD_TARGET (space-separated) defaults to "crispasr-cli crispasr-lib": the CLI and the shared
library the session runner loads. crispasr-quantize is always added.
EOF
}

if [[ $# -gt 0 ]]; then
	if [[ "$#" -eq 1 && "$1" == "--help" ]]; then
		usage
		exit 0
	fi
	echo "Unknown option: $1" >&2
	usage
	exit 1
fi

if ! command -v git >/dev/null 2>&1; then
	echo "git is required to build CrispASR." >&2
	exit 1
fi

# CrispASR sets custom properties on INTERFACE library targets, which CMake < 3.19 rejects
# ("INTERFACE_LIBRARY targets may only have whitelisted properties"). If the system CMake is
# missing or too old, fetch an official Kitware build into .tools/ and use that instead.
MIN_CMAKE_VERSION="3.19"
LOCAL_CMAKE_VERSION="3.31.6"
LOCAL_CMAKE_ROOT=".tools/cmake-$LOCAL_CMAKE_VERSION"

cmake_is_recent() {
	local version
	version="$("$1" --version 2>/dev/null | head -n1 | awk '{print $3}')" || return 1
	[[ -n "$version" ]] || return 1
	[[ "$(printf '%s\n' "$MIN_CMAKE_VERSION" "$version" | sort -V | head -n1)" == "$MIN_CMAKE_VERSION" ]]
}

CMAKE="cmake"
if ! command -v cmake >/dev/null 2>&1 || ! cmake_is_recent cmake; then
	if [[ -x "$LOCAL_CMAKE_ROOT/bin/cmake" ]] && cmake_is_recent "$LOCAL_CMAKE_ROOT/bin/cmake"; then
		CMAKE="$LOCAL_CMAKE_ROOT/bin/cmake"
	elif [[ "$(uname -s)" == "Linux" ]]; then
		case "$(uname -m)" in
		x86_64 | amd64) cmake_arch="x86_64" ;;
		aarch64 | arm64) cmake_arch="aarch64" ;;
		*)
			echo "CMake >= $MIN_CMAKE_VERSION is required; no prebuilt CMake for $(uname -m)." >&2
			exit 1
			;;
		esac
		cmake_pkg="cmake-$LOCAL_CMAKE_VERSION-linux-$cmake_arch"
		cmake_url="https://github.com/Kitware/CMake/releases/download/v$LOCAL_CMAKE_VERSION/$cmake_pkg.tar.gz"
		echo "[cmake] System CMake missing or older than $MIN_CMAKE_VERSION; downloading $LOCAL_CMAKE_VERSION"
		mkdir -p "$LOCAL_CMAKE_ROOT"
		if command -v curl >/dev/null 2>&1; then
			curl -fsSL "$cmake_url" | tar -xz --strip-components=1 -C "$LOCAL_CMAKE_ROOT"
		elif command -v wget >/dev/null 2>&1; then
			wget -qO- "$cmake_url" | tar -xz --strip-components=1 -C "$LOCAL_CMAKE_ROOT"
		else
			echo "curl or wget is needed to download CMake $LOCAL_CMAKE_VERSION." >&2
			exit 1
		fi
		CMAKE="$LOCAL_CMAKE_ROOT/bin/cmake"
	else
		echo "CMake >= $MIN_CMAKE_VERSION is required to build CrispASR (e.g. brew install cmake)." >&2
		exit 1
	fi
fi
echo "[cmake] Using $("$CMAKE" --version | head -n1) ($CMAKE)"

if [[ -e "$SOURCE_DIR" ]]; then
	if [[ ! -e "$SOURCE_DIR/.git" ]]; then
		echo "Source directory exists but is not a Git checkout: $SOURCE_DIR" >&2
		exit 1
	fi
	echo "[submodules] Initializing CrispASR submodules"
	git -C "$SOURCE_DIR" submodule update --init --recursive
else
	echo "[clone] $REPO_URL -> $SOURCE_DIR"
	git clone --recursive "$REPO_URL" "$SOURCE_DIR"
fi

echo "[checkout] $CRISPASR_REF"
git -C "$SOURCE_DIR" fetch --tags --quiet origin
git -C "$SOURCE_DIR" checkout --quiet "$CRISPASR_REF"
git -C "$SOURCE_DIR" submodule update --init --recursive

if [[ -n "${BUILD_JOBS:-}" ]]; then
	jobs="$BUILD_JOBS"
elif command -v nproc >/dev/null 2>&1; then
	jobs="$(nproc)"
elif command -v sysctl >/dev/null 2>&1; then
	jobs="$(sysctl -n hw.ncpu)"
elif command -v getconf >/dev/null 2>&1; then
	jobs="$(getconf _NPROCESSORS_ONLN)"
else
	jobs=2
fi

# Linux: without OpenBLAS, CrispASR falls back to whatever cblas.h it finds (ATLAS, reference
# BLAS), and v0.8.55 then fails to link libcrispasr on an undefined C++ `cblas_sgemm(...)`.
# Stop before a long build, and drop a cache that was configured without OpenBLAS.
if [[ "$(uname -s)" == "Linux" ]]; then
	if ! ldconfig -p 2>/dev/null | grep -q 'libopenblas\.so'; then
		echo "OpenBLAS is required on Linux: apt-get install -y libopenblas-dev (then re-run)." >&2
		exit 1
	fi
	cache="$SOURCE_DIR/build/CMakeCache.txt"
	if [[ -f "$cache" ]] && grep -q '^CRISPASR_CORE_OPENBLAS:FILEPATH=.*NOTFOUND' "$cache"; then
		echo "[configure] Existing CMake cache was configured without OpenBLAS; removing it"
		rm -f "$cache"
	fi
fi

echo "[configure] $SOURCE_DIR/build"
# Tests are not needed for the targets built here, and CrispASR's tests/CMakeLists.txt fails to
# configure on CMake < 3.19 (custom property on an INTERFACE target).
"$CMAKE" -S "$SOURCE_DIR" -B "$SOURCE_DIR/build" -DCMAKE_BUILD_TYPE=Release -DCRISPASR_BUILD_TESTS=OFF
target_args=()
if [[ -n "${BUILD_TARGET:-}" ]]; then
	read -ra targets <<<"$BUILD_TARGET"
	target_args=(--target "${targets[@]}" "$QUANTIZE_BIN_NAME")
fi
echo "[build] CrispASR with $jobs jobs ${BUILD_TARGET:+(target: $BUILD_TARGET)}"
"$CMAKE" --build "$SOURCE_DIR/build" --parallel "$jobs" ${target_args[@]+"${target_args[@]}"}

source_bin="$SOURCE_DIR/build/bin/$FINAL_BIN_NAME"
if [[ ! -f "$source_bin" && -f "$source_bin.exe" ]]; then
	source_bin="$source_bin.exe"
fi
if [[ ! -f "$source_bin" ]]; then
	echo "Built executable not found: $source_bin" >&2
	exit 1
fi

dest_bin="$FINAL_BIN_DIR/$FINAL_BIN_NAME"
mkdir -p "$FINAL_BIN_DIR"
echo "[install] Copying $source_bin -> $dest_bin"
cp -f "$source_bin" "$dest_bin"
chmod +x "$dest_bin"

quantize_src="$SOURCE_DIR/build/bin/$QUANTIZE_BIN_NAME"
if [[ ! -f "$quantize_src" ]]; then
	echo "Built executable not found: $quantize_src" >&2
	exit 1
fi
cp -f "$quantize_src" "$FINAL_BIN_DIR/$QUANTIZE_BIN_NAME"
chmod +x "$FINAL_BIN_DIR/$QUANTIZE_BIN_NAME"

echo "[done] Binaries installed at: $dest_bin, $FINAL_BIN_DIR/$QUANTIZE_BIN_NAME"
for lib in "$SOURCE_DIR/build/src/libcrispasr.dylib" "$SOURCE_DIR/build/src/libcrispasr.so"; do
	if [[ -f "$lib" ]]; then
		echo "[hint] For --runner session: export CRISPASR_LIB_PATH=$lib"
		break
	fi
done
