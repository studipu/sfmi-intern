# -*- coding: utf-8 -*-
"""corpus를 서브에이전트용 청크(JSONL)로 분할."""
import csv, json, os, math

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(_ROOT, "data", "보험용어_corpus.csv")
OUTDIR = os.path.join(_ROOT, "chunks")
CHUNK = 160

os.makedirs(OUTDIR, exist_ok=True)
rows = list(csv.DictReader(open(CORPUS, encoding="utf-8-sig")))
n = math.ceil(len(rows) / CHUNK)
for i in range(n):
    seg = rows[i*CHUNK:(i+1)*CHUNK]
    with open(f"{OUTDIR}/chunk_{i:02d}.jsonl", "w", encoding="utf-8") as f:
        for r in seg:
            f.write(json.dumps({
                "id": r["id"], "term": r["term"],
                "definition": r["definition"]
            }, ensure_ascii=False) + "\n")
print(f"총 {len(rows)}행 -> {n}개 청크 (청크당 {CHUNK}행), {OUTDIR}/chunk_00~{n-1:02d}.jsonl")
