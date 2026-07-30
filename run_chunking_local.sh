#!/usr/bin/env bash
# 로컬(맥/리눅스) 약관 청킹 원커맨드 실행
# 사용법: 이 폴더(판매중_최신상품 이 있는 곳)에서  bash run_chunking_local.sh
set -euo pipefail
cd "$(dirname "$0")"

WORKERS=$(python3 -c 'import os;print(os.cpu_count() or 4)')
echo "[1/2] 의존성 설치 (PyMuPDF)"
python3 -m pip install -q -r requirements_chunking.txt

echo "[2/2] 청킹 실행 · 병렬 ${WORKERS} 프로세스"
python3 chunk_policies_v5.py \
    --pdf-dir "판매중_최신상품" \
    --out "chunks.jsonl" \
    --workers "${WORKERS}"

echo "✅ 완료 → chunks.jsonl"
