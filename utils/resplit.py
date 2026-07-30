# -*- coding: utf-8 -*-
"""
기존 전체 파일(train_pairs.csv / train_triplets.csv)을 passage(positive_id) 단위로 재분할.

목적: eval 용어가 반드시 train에도 존재하도록 보장 → "같은 passage를 학습에 없던
      다른 쿼리로 검색하는지"를 평가(in-domain). 무작위 쿼리 분할과 달리 eval 전용
      (미학습) 용어가 생기지 않는다.

전체 생성·채굴은 건드리지 않고 분할만 다시 하므로, 이미 반영된 수정(예: 장해 정의)이
그대로 유지된다.
"""
import csv
import os
import random
from collections import defaultdict

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
EVAL_RATIO, SEED = 0.10, 42


def grouped_split(rows):
    rnd = random.Random(SEED)
    groups = defaultdict(list)
    for r in rows:
        groups[r["positive_id"]].append(r)
    term_ids = list(groups.keys())
    rnd.shuffle(term_ids)
    n_eval = int(len(rows) * EVAL_RATIO)      # eval 쿼리 목표 수(용어당 1개)
    train, ev = [], []
    for i, tid in enumerate(term_ids):
        g = groups[tid][:]
        rnd.shuffle(g)
        if i < n_eval and len(g) >= 2:
            ev.append(g[0]); train.extend(g[1:])   # 1개만 eval, 나머지 train
        else:
            train.extend(g)
    rnd.shuffle(train); rnd.shuffle(ev)
    return train, ev


def resplit(all_name, train_name, eval_name):
    all_csv = os.path.join(_DATA, all_name)
    rows = list(csv.DictReader(open(all_csv, encoding="utf-8-sig")))
    fields = list(rows[0].keys())
    train, ev = grouped_split(rows)
    for name, data in [(train_name, train), (eval_name, ev)]:
        with open(os.path.join(_DATA, name), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(data)
    tr_ids = {r["positive_id"] for r in train}
    ev_ids = {r["positive_id"] for r in ev}
    unseen = ev_ids - tr_ids
    print(f"[{all_name}] train {len(train)} / eval {len(ev)} "
          f"| eval 용어 {len(ev_ids)}개 중 미학습(train에 없음): {len(unseen)}")


if __name__ == "__main__":
    resplit("train_pairs.csv", "train_queries.csv", "eval_queries.csv")
    resplit("train_triplets.csv", "train_triplets_train.csv", "train_triplets_eval.csv")
