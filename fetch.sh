#!/usr/bin/env bash
# Download the pinned checkpoint into MODEL_DIR and check every file against SHA256SUMS.
#   ./fetch.sh            download what is missing (resumes partial files), then check
#   ./fetch.sh check      only check
#   RATE=8M ./fetch.sh    cap the download speed (curl --limit-rate), e.g. on Wi-Fi
# Public model: no Hugging Face token is needed or sent.
source "$(dirname "$0")/common.sh"
for tool in curl sha256sum; do command -v "$tool" >/dev/null || die "$tool is not installed"; done

check() {
  say "checking $MODEL_DIR against SHA256SUMS (reads ~20 GB, about half a minute)"
  (cd "$MODEL_DIR" && sha256sum --quiet -c "$OLDPWD/SHA256SUMS") \
    || die "checksum mismatch: delete the file marked FAILED and run ./fetch.sh again"
  say "all $(( $(wc -l < SHA256SUMS) )) files match"
}

case ${1:-} in
  ''|check) ;;
  *) die "usage: ./fetch.sh [check]" ;;
esac

if [[ ${1:-} != check ]]; then
  mkdir -p "$MODEL_DIR"
  while read -r _ file; do
    url="https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REV/$file"
    mkdir -p "$MODEL_DIR/$(dirname "$file")"
    say "$file"
    # -q first: ignore ~/.curlrc, so only the options written here apply.
    curl -q -fL --proto '=https' --retry 5 --retry-delay 10 -C - ${RATE:+--limit-rate "$RATE"} -sS \
      -o "$MODEL_DIR/$file" "$url" || die "$file did not download: run ./fetch.sh again to resume"
  done < SHA256SUMS
fi
check
