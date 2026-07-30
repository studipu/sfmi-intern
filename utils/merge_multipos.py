# -*- coding: utf-8 -*-
"""
보험용어_llm_queries.csv + train_pairs_nokeyword_multipos.csv 병합.

두 파일은 스키마(컬럼 순서 포함)가 동일하고 (query, positive_id) 교집합이 0이라
단순 concat 으로 중복 학습 예시가 생기지 않는다. 유일한 충돌은 query_id 로,
양쪽 모두 Q_<positive_id>_<n> 규칙을 독립적으로 쓰기 때문에 4,863개가 겹친다.

해결: llm 쪽 id 는 그대로 두고, pairs 쪽만 Q_<positive_id>_p<n> 로 표기해
       유일성과 출처 추적을 동시에 확보한다(스키마는 그대로 유지).

사용:
    python utils/merge_multipos.py
"""
from __future__ import annotations
import argparse
import collections
import csv
import os
import re

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description="multi-positive 데이터셋 2종 병합")
    ap.add_argument("--llm", default=os.path.join(_DATA, "보험용어_llm_queries.csv"))
    ap.add_argument("--pairs", default=os.path.join(_DATA, "train_pairs_nokeyword_multipos.csv"))
    ap.add_argument("--out", default=os.path.join(_DATA, "보험용어_multipos_merged.csv"))
    cfg = ap.parse_args()

    llm, pairs = read_csv(cfg.llm), read_csv(cfg.pairs)
    fields = list(llm[0])
    if list(pairs[0]) != fields:
        raise SystemExit(f"컬럼 불일치:\n  llm   {fields}\n  pairs {list(pairs[0])}")

    # pairs 쪽 query_id 에 p 마커 삽입: Q_INS_0001_3 → Q_INS_0001_p3
    for r in pairs:
        r["query_id"] = re.sub(r"_(\d+)$", r"_p\1", r["query_id"])

    merged = llm + pairs

    # ── 무결성 검증 (실패 시 저장하지 않는다) ──
    ids = [r["query_id"] for r in merged]
    dup = [i for i, c in collections.Counter(ids).items() if c > 1]
    if dup:
        raise SystemExit(f"query_id 중복 {len(dup)}건: {dup[:5]}")

    qk = [(r["query"].strip(), r["positive_id"]) for r in merged]
    dupq = [k for k, c in collections.Counter(qk).items() if c > 1]
    if dupq:
        raise SystemExit(f"(query, positive_id) 중복 {len(dupq)}건: {dupq[:3]}")

    # 같은 positive_id 는 어느 쪽에서 왔든 multi_positive_ids 가 같아야 한다
    mp = collections.defaultdict(set)
    for r in merged:
        mp[r["positive_id"]].add(r["multi_positive_ids"])
    conflict = {p: v for p, v in mp.items() if len(v) > 1}
    if conflict:
        raise SystemExit(f"positive_id별 multi_positive_ids 불일치 {len(conflict)}건: {list(conflict)[:3]}")

    with open(cfg.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(merged)

    sizes = collections.Counter(len(r["multi_positive_ids"].split("|")) for r in merged)
    multi_n = sum(v for k, v in sizes.items() if k > 1)
    print(f"llm {len(llm)} + pairs {len(pairs)} = {len(merged)}행 (중복 0)")
    print(f"고유 positive_id {len(mp)} "
          f"| query_type {dict(collections.Counter(r['query_type'] for r in merged))}")
    print(f"positive 2개 이상인 쿼리: {multi_n}/{len(merged)} ({multi_n / len(merged):.1%}) "
          f"| positive 수 평균 {sum(k * v for k, v in sizes.items()) / len(merged):.2f}, 최대 {max(sizes)}")
    print(f"passage당 쿼리 수: 평균 {len(merged) / len(mp):.2f}, "
          f"최소 {min(collections.Counter(r['positive_id'] for r in merged).values())}")
    print(f"→ {cfg.out}")


if __name__ == "__main__":
    main()
