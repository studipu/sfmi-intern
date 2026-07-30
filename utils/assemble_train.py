# -*- coding: utf-8 -*-
"""
chunks/out_*.jsonl (합성 쿼리) + 보험용어_corpus.csv 를 조인하여
임베딩 파인튜닝용 학습 데이터를 생성한다.

산출물:
  train_pairs.csv        : 전체 (query, positive) 쌍 + 메타
  train_queries.csv      : 학습용 분할 (90%)
  eval_queries.csv       : 평가용 분할 (10%, qtype 층화)
"""
import csv, glob, json, os, random

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA = os.path.join(_ROOT, "data")
CORPUS = os.path.join(_DATA, "보험용어_corpus.csv")
OUTDIR = os.path.join(_ROOT, "chunks")
ALL = os.path.join(_DATA, "train_pairs.csv")
TRAIN = os.path.join(_DATA, "train_queries.csv")
EVAL = os.path.join(_DATA, "eval_queries.csv")
EVAL_RATIO = 0.10
SEED = 42

FIELDS = ["query", "positive", "positive_id", "category", "term", "term_key", "qtype"]


def main():
    corpus = {r["id"]: r for r in csv.DictReader(open(CORPUS, encoding="utf-8-sig"))}

    rows, missing, dup = [], 0, 0
    seen = set()
    files = sorted(glob.glob(f"{OUTDIR}/out_*.jsonl"))
    for fp in files:
        for line in open(fp, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = o.get("positive_id")
            q = (o.get("query") or "").strip()
            if pid not in corpus or not q:
                missing += 1
                continue
            key = (q, pid)
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            c = corpus[pid]
            rows.append({
                "query": q,
                "positive": c["passage"],
                "positive_id": pid,
                "category": c["category"],
                "term": c["term"],
                "term_key": c["term_key"],
                "qtype": o.get("qtype", ""),
            })

    # 저장: 전체
    with open(ALL, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader(); w.writerows(rows)

    # train/eval 분할: passage(positive_id) 단위 그룹핑.
    #   eval 용어가 반드시 train에도 존재하도록(=같은 passage를 '다른 쿼리'로 검색하는지 평가)
    #   각 용어의 쿼리 중 1개만 eval로 빼고 나머지는 train에 둔다.
    rnd = random.Random(SEED)
    groups = {}
    for r in rows:
        groups.setdefault(r["positive_id"], []).append(r)
    term_ids = list(groups.keys())
    rnd.shuffle(term_ids)
    n_eval = int(len(rows) * EVAL_RATIO)   # eval 쿼리 목표 수(용어당 1개)
    train, ev = [], []
    for i, tid in enumerate(term_ids):
        g = groups[tid][:]
        rnd.shuffle(g)
        if i < n_eval and len(g) >= 2:
            ev.append(g[0]); train.extend(g[1:])   # 1개만 eval, 나머지 train
        else:
            train.extend(g)
    rnd.shuffle(train); rnd.shuffle(ev)

    for path, data in [(TRAIN, train), (EVAL, ev)]:
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader(); w.writerows(data)

    covered = len(set(r["positive_id"] for r in rows))
    from collections import Counter
    print(f"청크 파일: {len(files)}개")
    print(f"학습쌍 총계: {len(rows)}  (누락/무효 {missing}, 중복 {dup})")
    print(f"커버된 passage: {covered}/{len(corpus)}")
    print(f"qtype 분포: {dict(Counter(r['qtype'] for r in rows))}")
    print(f"-> {ALL} / {TRAIN}({len(train)}) / {EVAL}({len(ev)})")


if __name__ == "__main__":
    main()
