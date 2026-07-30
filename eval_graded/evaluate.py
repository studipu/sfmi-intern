# -*- coding: utf-8 -*-
"""
graded qrels 기반 임베딩 검색 평가 (pytrec_eval).

주력 지표: NDCG@5,10 (graded — 다중정답·등급을 반영).  ← 헤드라인은 이걸로.
보조: MAP, Recall@10,20,50, MRR(recip_rank), P@1,5.
엄격판: relevance_level=2 (등급>=2=정확한 용어만 정답)로 이진지표 재계산.
분해: 전체 + qtype별 + category별. 모델 여러 개(base vs 파인튜닝) 나란히 비교.

heavy 라이브러리 지연 임포트. --dry-run 은 어휘 프록시로 run 생성(모델 불필요).
"""
from __future__ import annotations
import argparse, json, os, sys, re, unicodedata
from collections import defaultdict

MEASURES = {"ndcg_cut.5,10", "map", "recall.10,20,50", "recip_rank", "P.1,5"}
BINARY_STRICT = {"map", "recall.10,20,50", "recip_rank", "P.1,5"}   # rel>=2 로 재계산할 이진지표


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def load_qrels(p):
    q = defaultdict(dict)
    for line in open(p, encoding="utf-8"):
        qid, _, did, g = line.split()
        q[qid][did] = int(g)
    return dict(q)


def nfc(s): return unicodedata.normalize("NFC", s or "")


def ngrams(s, n=3):
    s = re.sub(r"\s+", "", nfc(s)).lower()
    return {s[i:i+n] for i in range(max(0, len(s) - n + 1))}


# ── run 생성 (실모델 / dry-run) ────────────────────────────────────────────
def make_run(model_path, corpus, queries, topk, batch_size, dry_run):
    ids = [c["doc_id"] for c in corpus]
    texts = [c["text"] for c in corpus]
    if dry_run:
        cg = [ngrams(t) for t in texts]
        run = {}
        for q in queries:
            qg = ngrams(q["query"])
            sims = [len(qg & g) / (len(qg | g) or 1) for g in cg]
            order = sorted(range(len(ids)), key=lambda k: -sims[k])[:topk]
            run[q["query_id"]] = {ids[k]: float(sims[k]) for k in order}
        return run
    from sentence_transformers import SentenceTransformer
    import numpy as np
    m = SentenceTransformer(model_path)
    D = m.encode(texts, normalize_embeddings=True, batch_size=batch_size,
                 convert_to_numpy=True, show_progress_bar=True)
    Q = m.encode([q["query"] for q in queries], normalize_embeddings=True,
                 batch_size=batch_size, convert_to_numpy=True, show_progress_bar=True)
    run = {}
    for k, q in enumerate(queries):
        sims = D @ Q[k]
        top = np.argpartition(-sims, min(topk, len(ids) - 1))[:topk]
        top = top[np.argsort(-sims[top])]
        run[q["query_id"]] = {ids[j]: float(sims[j]) for j in top}
    return run


# ── pytrec_eval 집계 ───────────────────────────────────────────────────────
def evaluate_run(qrels, run):
    """전체 + rel>=2 엄격 이진지표를 병합한 per-query dict 반환."""
    import pytrec_eval
    ev = pytrec_eval.RelevanceEvaluator(qrels, MEASURES, relevance_level=1)
    res = ev.evaluate(run)                          # graded ndcg + rel>=1 이진
    ev2 = pytrec_eval.RelevanceEvaluator(qrels, BINARY_STRICT, relevance_level=2)
    res2 = ev2.evaluate(run)
    merged = {}
    for qid in res:
        d = dict(res[qid])
        for m, v in res2.get(qid, {}).items():
            d[m + "_rel2"] = v                       # 엄격판 접미사
        merged[qid] = d
    return merged


def agg(per_q, qids):
    keys = set()
    for qid in qids:
        keys |= set(per_q.get(qid, {}))
    return {k: round(sum(per_q.get(qid, {}).get(k, 0.0) for qid in qids) / (len(qids) or 1), 4)
            for k in sorted(keys)}


HEADLINE = ["ndcg_cut_5", "ndcg_cut_10", "map", "recall_10", "recip_rank", "P_1"]


def md_table(rows, cols, header):
    out = ["| " + header + " | " + " | ".join(cols) + " |",
           "|" + "---|" * (len(cols) + 1)]
    for name, d in rows:
        out.append("| " + name + " | " + " | ".join(f"{d.get(c, 0):.4f}" for c in cols) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="graded 평가·비교")
    ap.add_argument("--config")
    ap.add_argument("--out-dir", default="eval_graded/out")
    ap.add_argument("--models", nargs="+", default=["BAAI/bge-m3"])
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.config and os.path.exists(a.config):
        try:
            import yaml
            c = yaml.safe_load(open(a.config, encoding="utf-8")) or {}
            a.models = c.get("models", a.models); a.topk = c.get("topk", a.topk)
            a.out_dir = c.get("out_dir", a.out_dir)
        except ImportError:
            pass

    qrels = load_qrels(os.path.join(a.out_dir, "qrels.txt"))
    corpus = read_jsonl(os.path.join(a.out_dir, "corpus.jsonl"))
    queries = read_jsonl(os.path.join(a.out_dir, "query_meta.jsonl"))
    queries = [q for q in queries if q["query_id"] in qrels]
    print(f"쿼리 {len(queries)} | 코퍼스 {len(corpus)} | 모델 {a.models}")

    by_qtype = defaultdict(list); by_cat = defaultdict(list)
    for q in queries:
        by_qtype[q["qtype"]].append(q["query_id"])
        by_cat[q["category"]].append(q["query_id"])
    all_qids = [q["query_id"] for q in queries]

    try:
        import pytrec_eval  # noqa
        have_pte = True
    except ImportError:
        have_pte = False
        print("[warn] pytrec_eval 미설치 → run 파일만 생성, 지표 스킵", file=sys.stderr)

    overall, results = [], {}
    for mp in a.models:
        run = make_run(mp, corpus, queries, a.topk, a.batch_size, a.dry_run)
        tag = os.path.basename(mp.rstrip("/")) or mp
        with open(os.path.join(a.out_dir, f"run_{tag}.trec"), "w", encoding="utf-8") as f:
            for qid, docs in run.items():
                for rank, (d, s) in enumerate(sorted(docs.items(), key=lambda x: -x[1]), 1):
                    f.write(f"{qid} Q0 {d} {rank} {s:.6f} {tag}\n")
        if not have_pte:
            continue
        per_q = evaluate_run(qrels, run)
        results[tag] = per_q
        overall.append((tag, agg(per_q, all_qids)))

    if not have_pte:
        print("run 파일 생성 완료 (pytrec_eval 설치 후 지표 계산 가능)")
        return

    # 리포트(markdown + json)
    lines = ["# Graded 평가 리포트\n", "## 전체 (헤드라인: NDCG@10)\n",
             md_table(overall, HEADLINE, "model")]
    lines.append("\n> `*_rel2` = 등급>=2(정확한 용어만 정답)로 재계산한 엄격판.\n")

    for gname, groups in [("qtype", by_qtype), ("category", by_cat)]:
        lines.append(f"\n## {gname}별 NDCG@10\n")
        cols = sorted(groups)
        table = []
        for tag in results:
            d = {g: agg(results[tag], groups[g]).get("ndcg_cut_10", 0) for g in cols}
            table.append((tag, d))
        lines.append(md_table(table, cols, "model \\ " + gname))

    md = "\n".join(lines)
    open(os.path.join(a.out_dir, "eval_report.md"), "w", encoding="utf-8").write(md)
    json.dump({t: agg(results[t], all_qids) for t in results},
              open(os.path.join(a.out_dir, "eval_metrics.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("\n=== 전체 지표 ===")
    for tag, d in overall:
        print(f"[{tag}] NDCG@10 {d.get('ndcg_cut_10',0):.4f} | NDCG@5 {d.get('ndcg_cut_5',0):.4f} "
              f"| MAP {d.get('map',0):.4f} | Recall@10 {d.get('recall_10',0):.4f} "
              f"| MRR {d.get('recip_rank',0):.4f} | MAP_rel2 {d.get('map_rel2',0):.4f}")
    print(f"→ {a.out_dir}/eval_report.md, eval_metrics.json, run_*.trec")


if __name__ == "__main__":
    main()
