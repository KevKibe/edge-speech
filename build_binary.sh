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

for command_name in git cmake; do
	if ! command -v "$command_name" >/dev/null 2>&1; then
		echo "$command_name is required to build CrispASR." >&2
		exit 1
	fi
done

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

echo "[configure] $SOURCE_DIR/build"
# Tests are not needed for the targets built here, and CrispASR's tests/CMakeLists.txt fails to
# configure on CMake < 3.19 (custom property on an INTERFACE target).
cmake -S "$SOURCE_DIR" -B "$SOURCE_DIR/build" -DCMAKE_BUILD_TYPE=Release -DCRISPASR_BUILD_TESTS=OFF
target_args=()
if [[ -n "${BUILD_TARGET:-}" ]]; then
	read -ra targets <<<"$BUILD_TARGET"
	target_args=(--target "${targets[@]}" "$QUANTIZE_BIN_NAME")
fi
echo "[build] CrispASR with $jobs jobs ${BUILD_TARGET:+(target: $BUILD_TARGET)}"
cmake --build "$SOURCE_DIR/build" --parallel "$jobs" ${target_args[@]+"${target_args[@]}"}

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
