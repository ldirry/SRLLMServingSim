#!/bin/bash
# Download the Qwen-Bailian production traces (Apache 2.0; the traces LMETRIC is
# evaluated on) at a pinned commit, without git-lfs, and verify their checksums.
#
#   bash scripts/fetch_qwen_traces.sh [dest]     (default: outputs/ext/qwen-bailian-traces)
#
# Then: python3 scripts/make_trace_workload.py --traces-dir <dest> ...
set -euo pipefail
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEST=${1:-$REPO_DIR/outputs/ext/qwen-bailian-traces}
COMMIT=5f7439c51ec248a0c585f7d90a41a6f57773b912
URL=https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/$COMMIT
mkdir -p "$DEST"
cd "$DEST"
while read -r sum file; do
  if [ -s "$file" ] && echo "$sum  $file" | sha256sum -c --status; then
    echo "ok       $file"
    continue
  fi
  echo "download $file"
  curl -fL --retry 3 -o "$file.part" "$URL/$file"
  mv "$file.part" "$file"
  echo "$sum  $file" | sha256sum -c --quiet
done <<'EOF'
3d74974cebb7bccb69b1ca6ea210a44d9a3033443c0271ed015327284dea1aff qwen_coder_blksz_16.jsonl
41ac36d9d1b54d084eeb6b05e9d142ba9d02f8bf79cfc9fff418d8ab7cdee906 qwen_thinking_blksz_16.jsonl
07cedc9ed8aff301994ac68ed4aede8123b7603673575eeba9dd677de663db17 qwen_traceA_blksz_16.jsonl
68e3f98e2d601d60d0abf4b89bc8a3654372abab7b1cde6373a13d0054379d59 qwen_traceB_blksz_16.jsonl
EOF
curl -fsSL -o LICENSE "https://raw.githubusercontent.com/alibaba-edu/qwen-bailian-usagetraces-anon/$COMMIT/LICENSE"
echo "traces in $DEST"
