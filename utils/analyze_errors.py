# -*- coding: utf-8 -*-
"""
eval set에서 Recall@1 실패 케이스(정답 passage가 top-1이 아닌 쿼리)를 뽑아 리포트.

전체 corpus(2,544)를 인덱스로 두고 각 eval 쿼리를 검색해:
  - top-1이 정답이면 hit
  - 아니면 실패로 기록 (정답 순위/점수, 오답 top-1 용어/점수 포함)

usage:
  python utils/analyze_errors.py                         # bge-m3-insurance/final
  python utils/analyze_errors.py BAAI/bge-m3             # 베이스 모델
출력: data/recall1_errors.csv + 콘솔 요약(최악 케이스 상위)
"""
import csv
import os
import sys
import torch
from sentence_transformers import SentenceTransformer

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA = os.path.join(_ROOT, "data")
CORPUS = os.path.join(_DATA, "보험용어_corpus.csv")
EVAL = os.path.join(_DATA, "train_triplets_eval.csv")
OUT = os.path.join(_DATA, "recall1_errors.csv")


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_ROOT, "bge-m3-insurance", "final")
    print("모델:", model_path)
    model = SentenceTransformer(model_path)

    corpus = read(CORPUS)
    ids = [r["id"] for r in corpus]
    id2term = {r["id"]: r["term"] for r in corpus}
    id2pass = {r["id"]: r["passage"] for r in corpus}
    idx_of = {rid: i for i, rid in enumerate(ids)}
    ev = read(EVAL)

    P = model.encode([r["passage"] for r in corpus], batch_size=64,
                     convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=True)
    Q = model.encode([r["query"] for r in ev], batch_size=64,
                     convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=True)
    sims = Q @ P.T   # [num_q, num_passages]

    errors, hit1 = [], 0
    for i, r in enumerate(ev):
        g = idx_of[r["positive_id"]]
        top1 = int(torch.argmax(sims[i]))
        rank = int((sims[i] > sims[i, g]).sum().item()) + 1   # 정답의 순위(1이 최상)
        if ids[top1] == r["positive_id"]:
            hit1 += 1
        else:
            errors.append({
                "query": r["query"],
                "qtype": r.get("qtype", ""),
                "gold_term": id2term[r["positive_id"]],
                "gold_rank": rank,
                "gold_score": round(float(sims[i, g]), 4),
                "top1_term": id2term[ids[top1]],
                "top1_score": round(float(sims[i, top1]), 4),
                "top1_passage": id2pass[ids[top1]][:80],
            })

    errors.sort(key=lambda e: -e["gold_rank"])   # 정답을 가장 못 찾은 케이스부터
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(errors[0].keys()) if errors else
                           ["query", "qtype", "gold_term", "gold_rank", "gold_score",
                            "top1_term", "top1_score", "top1_passage"])
        w.writeheader(); w.writerows(errors)

    print(f"\nRecall@1 = {hit1/len(ev):.4f}  ({hit1}/{len(ev)})  | 실패 {len(errors)}건 → {OUT}")
    print("\n=== 최악 실패 상위 15건 (정답 순위 낮은 순) ===")
    for e in errors[:15]:
        print(f"[{e['qtype']:11s}] Q: {e['query'][:34]}")
        print(f"    정답 {e['gold_term']}(순위 {e['gold_rank']}, {e['gold_score']}) "
              f"vs 오답 {e['top1_term']}({e['top1_score']})")

    # qtype별 실패 분포
    from collections import Counter
    print("\nqtype별 실패:", dict(Counter(e["qtype"] for e in errors)))


if __name__ == "__main__":
    main()
