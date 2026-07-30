# -*- coding: utf-8 -*-
"""
train_pairs 계열 CSV + qrels_passage.txt(passage 간 관련도) →
보험용어_llm_queries.csv 와 동일한 스키마의 multi-positive 학습 데이터셋 생성.

multi_positive_ids 규칙은 기존 보험용어_llm_queries.csv 를 역산해 확정한 것으로,
그 파일 9,124행 전부와 일치한다:

    multi_positive_ids = sorted({자기 자신} ∪ {qrels_passage 등급 >= MIN_GRADE 인 문서})

즉 등급 2(개념 중복/사실상 동일)와 3(같은 group)만 positive 로 승격하고,
등급 1(부분 관련)은 제외한다. --min-grade 로 조정 가능.

사용:
    python utils/build_multipos_from_pairs.py \
        --pairs data/train_pairs_nokeyword.csv \
        --out   data/train_pairs_nokeyword_multipos.csv
"""
from __future__ import annotations
import argparse
import collections
import csv
import os

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# train_pairs 의 qtype → llm_queries 의 query_type 어휘로 매핑.
#   definition  : 용어 뜻을 직접 묻는 질의   → direct
#   situational : 실제 상황에서 던지는 질의  → user_intent
QTYPE_MAP = {"definition": "direct", "situational": "user_intent"}

# llm_queries 와 동일한 컬럼 순서
FIELDS = ["query", "positive_id", "term", "positive_text", "query_type",
          "multi_positive_ids", "category", "subgroup", "definition", "query_id"]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_qrels(path, min_grade):
    """qrels_passage.txt → {src_id: {관련 doc_id, ...}} (등급 >= min_grade 만)"""
    rel = collections.defaultdict(set)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 4:
                continue
            src, _, doc, grade = parts
            if int(grade) >= min_grade:
                rel[src].add(doc)
    return rel


def main():
    ap = argparse.ArgumentParser(description="passage 간 관련도 기반 multi-positive 데이터셋 생성")
    ap.add_argument("--pairs", default=os.path.join(_DATA, "train_pairs_nokeyword.csv"))
    ap.add_argument("--corpus", default=os.path.join(_DATA, "보험용어_corpus.csv"))
    ap.add_argument("--qrels", default=os.path.join(_DATA, "qrels_passage.txt"))
    ap.add_argument("--out", default=os.path.join(_DATA, "train_pairs_nokeyword_multipos.csv"))
    ap.add_argument("--min-grade", type=int, default=2,
                    help="이 등급 이상을 positive 로 승격 (기본 2 = 기존 llm_queries 와 동일)")
    cfg = ap.parse_args()

    corpus = {r["id"]: r for r in read_csv(cfg.corpus)}
    rel = read_qrels(cfg.qrels, cfg.min_grade)
    pairs = read_csv(cfg.pairs)

    # positive_id 별 일련번호 → query_id (Q_<positive_id>_<n>)
    seq = collections.Counter()
    out_rows, dropped = [], []
    for r in pairs:
        pid = r["positive_id"]
        doc = corpus.get(pid)
        if doc is None:            # corpus 에 없는 id 는 스키마를 채울 수 없으므로 제외
            dropped.append(pid)
            continue
        seq[pid] += 1
        # llm_queries 관례: 자기 자신을 맨 앞에, 나머지는 id 정렬
        multi = [pid] + sorted(rel.get(pid, set()) - {pid})
        out_rows.append({
            "query": r["query"],
            "positive_id": pid,
            "term": doc["term"],
            "positive_text": doc["passage"],
            "query_type": QTYPE_MAP.get(r.get("qtype", ""), r.get("qtype", "")),
            "multi_positive_ids": "|".join(multi),
            "category": doc["category"],
            "subgroup": doc["subgroup"],
            "definition": doc["definition"],
            "query_id": f"Q_{pid}_{seq[pid]}",
        })

    with open(cfg.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out_rows)

    # ── 리포트 ──
    sizes = collections.Counter(len(r["multi_positive_ids"].split("|")) for r in out_rows)
    multi_n = sum(v for k, v in sizes.items() if k > 1)
    print(f"입력 {len(pairs)}행 → 출력 {len(out_rows)}행"
          + (f" (corpus 미존재로 제외 {len(dropped)})" if dropped else ""))
    print(f"고유 positive_id {len({r['positive_id'] for r in out_rows})} "
          f"| query_type {dict(collections.Counter(r['query_type'] for r in out_rows))}")
    print(f"positive 2개 이상인 쿼리: {multi_n}/{len(out_rows)} "
          f"({multi_n / max(1, len(out_rows)):.1%}) | positive 수 평균 "
          f"{sum(k * v for k, v in sizes.items()) / max(1, len(out_rows)):.2f}, 최대 {max(sizes)}")
    print(f"→ {cfg.out}")


if __name__ == "__main__":
    main()
