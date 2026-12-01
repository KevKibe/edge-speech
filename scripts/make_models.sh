#!/usr/bin/env bash
# Build the paper's GGUF models from the facebook omniASR checkpoints with CrispASR's
# converters and crispasr-quantize. Idempotent: existing outputs are kept.
#
#   scripts/make_models.sh                  # omniASR-CTC-7B and omniASR-LLM-7B, all levels
#   scripts/make_models.sh --size 300M      # the 300M models (quick end-to-end check)
#   scripts/make_models.sh ctc              # one model
#   scripts/make_models.sh --delete-source  # remove each downloaded checkpoint once converted
#
# Writes models/omniasr-{ctc,llm}-{size}-{f16,q8_0,q5_k,q4_k,q3_k,q2_k}.gguf and logs every
# file's size and bits per weight to models/models.tsv.
#
# Needs: ./build_binary.sh (bin/crispasr-quantize), uv, and for the 7B models about 30 GB of
# RAM (conversion loads the whole 26 GB / 31 GB checkpoint) and ~120 GB of disk.
#
# imatrix: crispasr-quantize accepts --imatrix, but CrispASR v0.8.55's omniasr backend never
# installs the imatrix collector on its scheduler, so no importance matrix can be produced for
# these models; the Q4_K+imatrix variant is not built.

set -euo pipefail
cd "$(dirname "$0")/.."

SIZE="7B"
DELETE_SOURCE=0
KINDS=()
while [[ $# -gt 0 ]]; do
	case "$1" in
	--size) SIZE="$2"; shift 2 ;;
	--delete-source) DELETE_SOURCE=1; shift ;;
	ctc | llm) KINDS+=("$1"); shift ;;
	-h | --help) sed -n '2,19p' "$0"; exit 0 ;;
	*) echo "unknown argument: $1" >&2; exit 2 ;;
	esac
done
[[ ${#KINDS[@]} -eq 0 ]] && KINDS=(ctc llm)

LEVELS=(q8_0 q5_k q4_k q3_k q2_k) # plus the f16 baseline
QUANTIZE="bin/crispasr-quantize"
MODELS_DIR="models"
LOG="$MODELS_DIR/models.tsv"
CONVERT_DEPS=(--with torch --with sentencepiece --with gguf --with numpy --with safetensors --with huggingface_hub)

if [[ ! -x "$QUANTIZE" ]]; then
	echo "$QUANTIZE missing: run ./build_binary.sh" >&2
	exit 1
fi
mkdir -p "$MODELS_DIR/src"
size_lower="$(echo "$SIZE" | tr '[:upper:]' '[:lower:]')"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

make_f16() {
	local kind="$1" repo="$2" src="$3" out="$4"
	if [[ -f "$out" ]]; then
		log "exists: $out"
		return
	fi
	log "download $repo -> $src"
	uv run hf download "$repo" --local-dir "$src"
	if [[ "$kind" == llm && ! -e "$src/omniASR_tokenizer.model" && -e "$src/omniASR_tokenizer_v7.model" ]]; then
		# The LLM converter reads omniASR_tokenizer.model; the LLM repos ship omniASR_tokenizer_v7.model.
		log "link omniASR_tokenizer.model -> omniASR_tokenizer_v7.model"
		ln -s omniASR_tokenizer_v7.model "$src/omniASR_tokenizer.model"
	fi
	log "convert $src -> $out"
	uv run --no-project "${CONVERT_DEPS[@]}" python "CrispASR/models/convert-omniasr-$kind-to-gguf.py" \
		--input "$src" --output "$out.tmp"
	mv "$out.tmp" "$out"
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
for kind in "${KINDS[@]}"; do
	case "$kind" in
	ctc) repo="facebook/omniASR-CTC-$SIZE" ;;
	llm) repo="facebook/omniASR-LLM-$SIZE" ;;
	esac
	name="omniasr-$kind-$size_lower"
	f16="$MODELS_DIR/$name-f16.gguf"
	make_f16 "$kind" "$repo" "$MODELS_DIR/src/$(basename "$repo")" "$f16"
	made+=("$f16")
	for level in "${LEVELS[@]}"; do
		out="$MODELS_DIR/$name-$level.gguf"
		quantize "$f16" "$out" "$level"
		made+=("$out")
	done
done

# Size and bits per weight of every model file present, not only those made in this run.
uv run python -m edge_speech.gguf_info "$MODELS_DIR"/omniasr-*.gguf >"$LOG"
log "model sizes and bits per weight -> $LOG"
column -t -s $'\t' "$LOG" | cut -c1-160
