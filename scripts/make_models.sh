#!/usr/bin/env bash
# Build the paper's GGUF models from the facebook omniASR checkpoints with CrispASR's
# converters and crispasr-quantize. Idempotent: existing outputs are kept.
#
#   scripts/make_models.sh                  # omniASR-CTC-7B and -LLM-7B, all levels
#   scripts/make_models.sh --size 300M      # the 300M models (quick end-to-end check)
#   scripts/make_models.sh --size 1B,3B     # several sizes
#   scripts/make_models.sh --size all       # every size: 300M, 1B, 3B, 7B (eight models)
#   scripts/make_models.sh ctc              # one kind: ctc, llm, or llm-zs (7B zero-shot; no sweep uses it)
#   scripts/make_models.sh --delete-source  # remove each downloaded checkpoint once converted
#
# Writes models/omniasr-{ctc,llm}-{size}-{level}.gguf and models/omniasr-llm-7b-zs-{level}.gguf
# (level: f32, f16, q8_0, q5_k, q4_k, q3_k, q2_k) and logs every file's size and bits per weight to
# models/models.tsv. llm-zs is built only when named and exists only at 7B. F32 keeps the released
# checkpoint's precision and is the accuracy baseline; the quantized levels are made from F16.
# Both are converted by scripts/convert_omniasr.py, which runs CrispASR's converter with the
# checkpoint memory-mapped and each tensor converted as it is written (a few GB of RAM).
#
# Needs: ./build_binary.sh (bin/crispasr-quantize), uv, and for the 7B models ~190 GB of disk
# for the two of them (the F32 file is as large as the checkpoint).
#
# imatrix: crispasr-quantize accepts --imatrix, but CrispASR v0.8.55's omniasr backend never
# installs the imatrix collector on its scheduler, so no importance matrix can be produced for
# these models; the Q4_K+imatrix variant is not built.

set -euo pipefail
cd "$(dirname "$0")/.."

SIZES="7B"
DELETE_SOURCE=0
KINDS=()
while [[ $# -gt 0 ]]; do
	case "$1" in
	--size) SIZES="$2"; shift 2 ;;
	--delete-source) DELETE_SOURCE=1; shift ;;
	ctc | llm | llm-zs) KINDS+=("$1"); shift ;;
	-h | --help) sed -n '2,21p' "$0"; exit 0 ;;
	*) echo "unknown argument: $1" >&2; exit 2 ;;
	esac
done
[[ ${#KINDS[@]} -eq 0 ]] && KINDS=(ctc llm)
[[ "$SIZES" == all ]] && SIZES="300M,1B,3B,7B"
IFS=, read -r -a SIZE_LIST <<<"$SIZES"
for size in "${SIZE_LIST[@]}"; do
	case "$size" in
	300M | 1B | 3B | 7B) ;;
	*) echo "unknown size: $size (300M, 1B, 3B, 7B or all)" >&2; exit 2 ;;
	esac
done

LEVELS=(q8_0 q5_k q4_k q3_k q2_k) # plus the f16 baseline
QUANTIZE="bin/crispasr-quantize"
MODELS_DIR="models"
LOG="$MODELS_DIR/models.tsv"
# The converters only torch.load(map_location="cpu"); the CPU torch wheel avoids pulling several GB
# of CUDA wheels (nvidia-*) into the uv cache. Packages missing from that index fall back to PyPI.
CONVERT_DEPS=(--index https://download.pytorch.org/whl/cpu
	--with torch --with sentencepiece --with gguf --with numpy --with safetensors --with huggingface_hub)

if [[ ! -x "$QUANTIZE" ]]; then
	echo "$QUANTIZE missing: run ./build_binary.sh" >&2
	exit 1
fi
mkdir -p "$MODELS_DIR/src"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

# F32 and F16 GGUFs from the downloaded checkpoint (downloaded only if one of them is missing).
make_baselines() {
	local kind="$1" repo="$2" src="$3" f32="$4" f16="$5"
	local converter="CrispASR/models/convert-omniasr-${kind%-zs}-to-gguf.py"
	if [[ -f "$f32" && -f "$f16" ]]; then
		log "exists: $f32, $f16"
		return
	fi
	log "download $repo -> $src"
	uv run hf download "$repo" --local-dir "$src"
	if [[ "$kind" == llm* && ! -e "$src/omniASR_tokenizer.model" && -e "$src/omniASR_tokenizer_v7.model" ]]; then
		# The LLM converter reads omniASR_tokenizer.model; the LLM repos ship omniASR_tokenizer_v7.model.
		log "link omniASR_tokenizer.model -> omniASR_tokenizer_v7.model"
		ln -s omniASR_tokenizer_v7.model "$src/omniASR_tokenizer.model"
	fi
	if [[ -f "$f32" ]]; then
		log "exists: $f32"
	else
		log "convert $src -> $f32"
		uv run --no-project "${CONVERT_DEPS[@]}" python scripts/convert_omniasr.py --weights f32 "$converter" \
			--input "$src" --output "$f32.tmp"
		mv "$f32.tmp" "$f32"
	fi
	if [[ -f "$f16" ]]; then
		log "exists: $f16"
	else
		log "convert $src -> $f16"
		uv run --no-project "${CONVERT_DEPS[@]}" python scripts/convert_omniasr.py --weights f16 "$converter" \
			--input "$src" --output "$f16.tmp"
		mv "$f16.tmp" "$f16"
	fi
	if [[ "$DELETE_SOURCE" == 1 ]]; then
		log "delete $src"
		rm -rf "$src"
	fi
}

quantize() {
	local f16="$1" out="$2" level="$3"
	if [[ -f "$out" ]]; then
		log "exists: $out"
		return
	fi
	log "quantize $f16 -> $out ($level)"
	"$QUANTIZE" "$f16" "$out.tmp" "$level"
	mv "$out.tmp" "$out"
}

made=()
for size in "${SIZE_LIST[@]}"; do
	size_lower="$(echo "$size" | tr '[:upper:]' '[:lower:]')"
	for kind in "${KINDS[@]}"; do
		case "$kind" in
		ctc) repo="facebook/omniASR-CTC-$size"; name="omniasr-ctc-$size_lower" ;;
		llm) repo="facebook/omniASR-LLM-$size"; name="omniasr-llm-$size_lower" ;;
		llm-zs)
			if [[ "$size" != 7B ]]; then
				log "skip llm-zs at $size: the zero-shot model exists only at 7B"
				continue
			fi
			repo="facebook/omniASR-LLM-7B-ZS"; name="omniasr-llm-7b-zs" ;;
		esac
		f32="$MODELS_DIR/$name-f32.gguf"
		f16="$MODELS_DIR/$name-f16.gguf"
		make_baselines "$kind" "$repo" "$MODELS_DIR/src/$(basename "$repo")" "$f32" "$f16"
		made+=("$f32" "$f16")
		for level in "${LEVELS[@]}"; do
			out="$MODELS_DIR/$name-$level.gguf"
			quantize "$f16" "$out" "$level"
			made+=("$out")
		done
	done
done

# Size and bits per weight of every model file present, not only those made in this run.
uv run python -m edge_speech.gguf_info "$MODELS_DIR"/omniasr-*.gguf >"$LOG"
log "model sizes and bits per weight -> $LOG"
column -t -s $'\t' "$LOG" | cut -c1-160
