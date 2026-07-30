# -*- coding: utf-8 -*-
"""
진단 지표 — 검색 순위지표로는 안 보이는 '변별력'을 직접 측정.

1) 혼동쌍 판별 정확도: confusion.jsonl({query, correct_id, confusable_id})에서
   sim(q, correct) > sim(q, confusable) 비율. 보험 특유의 헷갈리는 쌍(지급사유↔면책,
   보험가입금액↔보험가액 등)을 실제로 구분하는지 검증.
2) Triplet accuracy: train_triplets 에서 sim(q, positive) > sim(q, negative) 비율.

--dry-run 은 어휘 자카드로 대체(모델 불필요).
"""
from __future__ import annotations
import argparse, csv, json, os, re, sys, unicodedata


def nfc(s): return unicodedata.normalize("NFC", s or "")


def ngrams(s, n=3):
    s = re.sub(r"\s+", "", nfc(s)).lower()
    return {s[i:i+n] for i in range(max(0, len(s) - n + 1))}


def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class Scorer:
    """모델 or dry-run 어휘 프록시로 cos/유사도 제공."""
    def __init__(self, model_path, dry_run, batch_size=64):
        self.dry = dry_run
        if not dry_run:
            from sentence_transformers import SentenceTransformer
            self.m = SentenceTransformer(model_path)
            self.batch_size = batch_size

    def sim_pairs(self, a_list, b_list):
        if self.dry:
            return [len(ngrams(a) & ngrams(b)) / (len(ngrams(a) | ngrams(b)) or 1)
                    for a, b in zip(a_list, b_list)]
        import numpy as np
        ea = self.m.encode(a_list, normalize_embeddings=True, batch_size=self.batch_size, convert_to_numpy=True)
        eb = self.m.encode(b_list, normalize_embeddings=True, batch_size=self.batch_size, convert_to_numpy=True)
        return list((ea * eb).sum(1))


def confusion_accuracy(scorer, corpus_map, path):
    """confusion.jsonl: {"query":..,"correct_id":..,"confusable_id":..} 또는 텍스트 직접."""
    if not path or not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    q, c, w = [], [], []
    for r in rows:
        q.append(r["query"])
        c.append(r.get("correct") or corpus_map.get(r.get("correct_id"), ""))
        w.append(r.get("confusable") or corpus_map.get(r.get("confusable_id"), ""))
    sc = scorer.sim_pairs(q, c)
    sw = scorer.sim_pairs(q, w)
    win = sum(1 for a, b in zip(sc, sw) if a > b)
    return {"n": len(rows), "correct>confusable": win, "accuracy": round(win / (len(rows) or 1), 4)}


def triplet_accuracy(scorer, triplets, limit=None):
    rows = triplets[:limit] if limit else triplets
    q = [r["query"] for r in rows]
    sp = scorer.sim_pairs(q, [r["positive"] for r in rows])
    sn = scorer.sim_pairs(q, [r["negative"] for r in rows])
    win = sum(1 for a, b in zip(sp, sn) if a > b)
    return {"n": len(rows), "pos>neg": win, "accuracy": round(win / (len(rows) or 1), 4)}


def main():
    ap = argparse.ArgumentParser(description="검색 진단 지표")
    ap.add_argument("--models", nargs="+", default=["BAAI/bge-m3"])
    ap.add_argument("--triplets", default="data/train_triplets.csv")
    ap.add_argument("--corpus", default="eval_graded/out/corpus.jsonl")
    ap.add_argument("--confusion-pairs")
    ap.add_argument("--out-dir", default="eval_graded/out")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    triplets = read_csv(a.triplets)
    if a.limit:
        triplets = triplets[:a.limit]
    corpus_map = {}
    if os.path.exists(a.corpus):
        corpus_map = {o["doc_id"]: o["text"] for o in
                      (json.loads(l) for l in open(a.corpus, encoding="utf-8") if l.strip())}

    out = {}
    for mp in a.models:
        tag = os.path.basename(mp.rstrip("/")) or mp
        sc = Scorer(mp, a.dry_run)
        out[tag] = {
            "triplet_accuracy": triplet_accuracy(sc, triplets, a.limit),
            "confusion_accuracy": confusion_accuracy(sc, corpus_map, a.confusion_pairs),
        }
        t = out[tag]
        print(f"[{tag}] triplet acc {t['triplet_accuracy']['accuracy']} "
              f"(pos>neg {t['triplet_accuracy']['pos>neg']}/{t['triplet_accuracy']['n']})"
              + (f" | confusion acc {t['confusion_accuracy']['accuracy']}" if t["confusion_accuracy"] else ""))

    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.out_dir, "diagnostics.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"→ {a.out_dir}/diagnostics.json")


if __name__ == "__main__":
    main()
