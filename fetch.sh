#!/usr/bin/env bash
# Download the pinned checkpoint into MODEL_DIR and check every file against SHA256SUMS.
#   ./fetch.sh            download what is missing (resumes partial files), then check
#   ./fetch.sh check      only check
#   ./fetch.sh adapter    download and check the pi adapter instead (ADAPTER_REPO's vllm/ folder, ~50 MB)
#   RATE=8M ./fetch.sh    cap the download speed (curl --limit-rate), e.g. on Wi-Fi
# Public model: no Hugging Face token is needed or sent.
source "$(dirname "$0")/common.sh"
for tool in curl sha256sum; do command -v "$tool" >/dev/null || die "$tool is not installed"; done

# get REPO_PATH_URL DEST: one file, resumed if partly there.
get() {
  mkdir -p "$(dirname "$2")"
  # -q first: ignore ~/.curlrc, so only the options written here apply.
  curl -q -fL --proto '=https' --retry 5 --retry-delay 10 -C - ${RATE:+--limit-rate "$RATE"} -sS -o "$2" "$1" \
    || die "$2 did not download: run ./fetch.sh again to resume"
}

check() {
  say "checking $MODEL_DIR against SHA256SUMS (reads ~20 GB, about half a minute)"
  (cd "$MODEL_DIR" && sha256sum --quiet -c "$OLDPWD/SHA256SUMS") \
    || die "checksum mismatch: delete the file marked FAILED and run ./fetch.sh again"
  say "all $(( $(wc -l < SHA256SUMS) )) files match"
}

case ${1:-} in
  ''|check) ;;
  adapter)
    while read -r _ file; do
      say "adapter: $file"
      get "https://huggingface.co/$ADAPTER_REPO/resolve/$ADAPTER_REV/vllm/$file" "$ADAPTER_DIR/$file"
    done < ADAPTER_SHA256SUMS
    (cd "$ADAPTER_DIR" && sha256sum --quiet -c "$OLDPWD/ADAPTER_SHA256SUMS") \
      || die "adapter checksum mismatch: delete the file marked FAILED and run ./fetch.sh adapter again"
    say "the adapter in $ADAPTER_DIR matches ADAPTER_SHA256SUMS"
    exit 0 ;;
  *) die "usage: ./fetch.sh [check|adapter]" ;;
esac

if [[ ${1:-} != check ]]; then
  while read -r _ file; do
    say "$file"
    get "https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REV/$file" "$MODEL_DIR/$file"
  done < SHA256SUMS
fi
check
