# -*- coding: utf-8 -*-
"""
다중 관련도(graded) qrels 생성기.

보험은 유사 용어가 많아 한 쿼리에 여러 문서가 정답인 게 정상이다. 따라서 단일정답
(Recall@1/MRR) 대신 등급(3/2/1/0) qrels + NDCG@K 로 평가한다. 이 스크립트는 후보 풀을
dense(bge-m3) ∪ BM25 로 좁힌 뒤 cross-encoder(bge-reranker-v2-m3)로 채점해 등급을 매긴다.

등급 기준(근거):
  3 = 정확히 그 정답 문서(positive_id)
  2 = 같은 용어(term)거나 CE 매우 높음 → 사실상 정답
  1 = 같은 카테고리·다른 용어 + CE 중간 → 부분 관련
  0 = 무관

heavy 라이브러리는 지연 임포트. --dry-run 은 모델 없이 어휘 프록시로 파이프라인 검증.
"""
from __future__ import annotations
import argparse, csv, json, os, sys, unicodedata, re
from dataclasses import dataclass
from collections import defaultdict, Counter

SEED = 42


@dataclass
class Config:
    input_csv: str = "data/train_triplets.csv"
    corpus_extra: str | None = None          # 외부 청크 풀(id,text) 추가
    corpus_id_col: str = "id"
    corpus_text_col: str = "passage"
    out_dir: str = "eval_graded/out"
    model: str = "BAAI/bge-m3"
    cross_encoder: str = "BAAI/bge-reranker-v2-m3"
    dense_topn: int = 100
    bm25_topn: int = 100
    t_high: float = 0.70                     # CE >= t_high → 등급2(사실상 정답)
    t_mid: float = 0.40                      # t_mid <= CE < t_high → 등급1(부분 관련)
    same_term_floor: int = 0                 # >0 이면 같은 term 문서 최소 등급 보장(FN-safety). 0=순수 CE
    batch_size: int = 64
    use_faiss: bool = True
    llm_judge: int = 0                       # >0 이면 샘플 N개 캘리브레이션 리포트
    dry_run: bool = False
    limit: int | None = None


def load_config() -> Config:
    ap = argparse.ArgumentParser(description="graded qrels 생성")
    ap.add_argument("--config")
    for f in ["input_csv", "corpus_extra", "out_dir", "model", "cross_encoder"]:
        ap.add_argument("--" + f.replace("_", "-"))
    for f in ["t_high", "t_mid"]:
        ap.add_argument("--" + f.replace("_", "-"), type=float)
    for f in ["dense_topn", "bm25_topn", "batch_size", "llm_judge", "limit", "same_term_floor"]:
        ap.add_argument("--" + f.replace("_", "-"), type=int)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = Config()
    if a.config and os.path.exists(a.config):
        try:
            import yaml
            for k, v in (yaml.safe_load(open(a.config, encoding="utf-8")) or {}).items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        except ImportError:
            print("[warn] pyyaml 없음 → config 무시", file=sys.stderr)
    for k, v in vars(a).items():
        # v is not False: store_true 미지정(False)만 제외. 0/0.0 은 유효값이므로 통과.
        if k != "config" and v is not None and v is not False and hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


# ── 유틸 ──────────────────────────────────────────────────────────────────
def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def nfc(s): return unicodedata.normalize("NFC", s or "")


def ngrams(s, n=3):
    s = re.sub(r"\s+", "", nfc(s)).lower()
    return {s[i:i+n] for i in range(max(0, len(s) - n + 1))}


def jac(a, b):
    A, B = ngrams(a), ngrams(b)
    return len(A & B) / (len(A | B) or 1)


def term_related(a, b):
    """같은 용어 또는 어근 포함관계(예: 후유장해 ⊂ 후유장해보험금)."""
    x, y = re.sub(r"\s+", "", nfc(a)), re.sub(r"\s+", "", nfc(b))
    if not x or not y:
        return False
    return x == y or (len(x) >= 2 and x in y) or (len(y) >= 2 and y in x)


# ── 코퍼스/쿼리 구축 ───────────────────────────────────────────────────────
def build(cfg, rows):
    doc_text, doc_meta = {}, {}
    for r in rows:
        doc_text.setdefault(r["positive_id"], r["positive"])
        doc_meta.setdefault(r["positive_id"], (r["term"], r["category"]))
        if r.get("negative_id"):
            doc_text.setdefault(r["negative_id"], r["negative"])
            doc_meta.setdefault(r["negative_id"], (r.get("term", ""), r.get("category", "")))
    if cfg.corpus_extra and os.path.exists(cfg.corpus_extra):
        for r in read_csv(cfg.corpus_extra):
            doc_text.setdefault(r[cfg.corpus_id_col], r[cfg.corpus_text_col])
            doc_meta.setdefault(r[cfg.corpus_id_col], ("", ""))
    queries = []
    for i, r in enumerate(rows):
        queries.append({"query_id": f"q{i}", "query": r["query"], "qtype": r["qtype"],
                        "category": r["category"], "term": r["term"],
                        "positive_id": r["positive_id"], "negative_id": r.get("negative_id", "")})
    return doc_text, doc_meta, queries


# ── 후보 채점 (실모델 / dry-run 스텁) ──────────────────────────────────────
def dense_candidates(cfg, queries, doc_text):
    ids = list(doc_text)
    if cfg.dry_run:
        gr = {i: ngrams(doc_text[i]) for i in ids}
        out = {}
        for q in queries:
            qg = ngrams(q["query"])
            sc = sorted(ids, key=lambda i: -(len(qg & gr[i]) / (len(qg | gr[i]) or 1)))
            out[q["query_id"]] = sc[:cfg.dense_topn]
        return out
    from sentence_transformers import SentenceTransformer
    import numpy as np
    m = SentenceTransformer(cfg.model)
    D = m.encode([doc_text[i] for i in ids], normalize_embeddings=True,
                 batch_size=cfg.batch_size, convert_to_numpy=True, show_progress_bar=True)
    Q = m.encode([q["query"] for q in queries], normalize_embeddings=True,
                 batch_size=cfg.batch_size, convert_to_numpy=True, show_progress_bar=True)
    out = {}
    for k, q in enumerate(queries):
        sims = D @ Q[k]
        top = np.argpartition(-sims, min(cfg.dense_topn, len(ids) - 1))[:cfg.dense_topn]
        out[q["query_id"]] = [ids[j] for j in top[np.argsort(-sims[top])]]
    return out


def bm25_candidates(cfg, queries, doc_text):
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        if not cfg.dry_run:
            print("[warn] rank_bm25 없음 → BM25 후보 생략", file=sys.stderr)
        return {q["query_id"]: [] for q in queries}
    ids = list(doc_text)
    bm = BM25Okapi([doc_text[i].split() for i in ids])
    out = {}
    for q in queries:
        sc = bm.get_scores(q["query"].split())
        order = sorted(range(len(ids)), key=lambda k: -sc[k])[:cfg.bm25_topn]
        out[q["query_id"]] = [ids[k] for k in order]
    return out


def ce_scores(cfg, pairs):
    """pairs: [(query_text, doc_text)] → [0,1] 점수. dry-run 은 어휘 자카드 프록시."""
    if cfg.dry_run:
        return [jac(q, d) for q, d in pairs]
    from sentence_transformers import CrossEncoder
    import numpy as np
    ce = CrossEncoder(cfg.cross_encoder)
    logits = ce.predict([[q, d] for q, d in pairs], batch_size=cfg.batch_size,
                        show_progress_bar=True, convert_to_numpy=True)
    return list(1 / (1 + np.exp(-np.asarray(logits))))   # 시그모이드


# ── 등급 판정 ─────────────────────────────────────────────────────────────
def grade(cfg, q, doc_id, doc_meta, ce):
    """전체 후보를 CE(리랭커)로 채점 → 점수 구간에 따라 2/1/0. positive_id 는 3.
    메타데이터는 등급을 강제하지 않고, same_term_floor(>0)일 때만 같은 term 최소 등급 보장."""
    if doc_id == q["positive_id"]:
        return 3
    g = 2 if ce >= cfg.t_high else (1 if ce >= cfg.t_mid else 0)
    if cfg.same_term_floor and term_related(doc_meta.get(doc_id, ("", ""))[0], q["term"]):
        g = max(g, cfg.same_term_floor)       # 같은 term 은 최소 등급 보장(FN-safety, 선택)
    return g


def main():
    cfg = load_config()
    os.makedirs(cfg.out_dir, exist_ok=True)
    rows = read_csv(cfg.input_csv)
    if cfg.limit:
        rows = rows[:cfg.limit]
    doc_text, doc_meta, queries = build(cfg, rows)
    print(f"쿼리 {len(queries)} | 코퍼스 {len(doc_text)} | dry_run={cfg.dry_run}")

    dense = dense_candidates(cfg, queries, doc_text)
    bm25 = bm25_candidates(cfg, queries, doc_text)

    # 후보 풀 = dense ∪ bm25 (+ positive 항상 포함)
    pool = {}
    for q in queries:
        s = set(dense.get(q["query_id"], [])) | set(bm25.get(q["query_id"], []))
        s.add(q["positive_id"])
        pool[q["query_id"]] = [d for d in s if d in doc_text]

    # CE 채점(후보만)
    flat = [(q["query_id"], d) for q in queries for d in pool[q["query_id"]]]
    q_by_id = {q["query_id"]: q for q in queries}
    scores = ce_scores(cfg, [(q_by_id[qid]["query"], doc_text[d]) for qid, d in flat])
    ce_map = defaultdict(dict)
    for (qid, d), s in zip(flat, scores):
        ce_map[qid][d] = float(s)

    # 등급 부여
    qrels = defaultdict(dict)
    dist = Counter()
    contamination = [0, 0]   # [neg가 등급>=2, 전체 neg]
    for q in queries:
        for d in pool[q["query_id"]]:
            g = grade(cfg, q, d, doc_meta, ce_map[q["query_id"]].get(d, 0.0))
            qrels[q["query_id"]][d] = g
            dist[g] += 1
        nid = q["negative_id"]
        if nid:
            contamination[1] += 1
            if qrels[q["query_id"]].get(nid, 0) >= 2:
                contamination[0] += 1

    # 저장
    with open(os.path.join(cfg.out_dir, "qrels.txt"), "w", encoding="utf-8") as f:
        for qid in qrels:
            for d, g in qrels[qid].items():
                f.write(f"{qid} 0 {d} {g}\n")
    with open(os.path.join(cfg.out_dir, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for d, t in doc_text.items():
            term, cat = doc_meta.get(d, ("", ""))
            f.write(json.dumps({"doc_id": d, "text": t, "term": term, "category": cat}, ensure_ascii=False) + "\n")
    with open(os.path.join(cfg.out_dir, "query_meta.jsonl"), "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    report = {
        "queries": len(queries), "corpus": len(doc_text),
        "grade_distribution": dict(dist),
        "avg_relevant_per_query(>=1)": round(
            sum(1 for qid in qrels for g in qrels[qid].values() if g >= 1) / len(queries), 2),
        "avg_gold(>=2)_per_query": round(
            sum(1 for qid in qrels for g in qrels[qid].values() if g >= 2) / len(queries), 2),
        "negative_contamination(>=2)": (
            f"{contamination[0]}/{contamination[1]} "
            f"({100*contamination[0]//(contamination[1] or 1)}%)"),
    }
    if cfg.llm_judge and not cfg.dry_run:
        report["llm_judge"] = llm_calibration(cfg, queries, pool, doc_text, ce_map)
    json.dump(report, open(os.path.join(cfg.out_dir, "qrels_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("\n=== qrels 리포트 ===")
    print(f"  등급 분포 3/2/1/0: {dist[3]}/{dist[2]}/{dist[1]}/{dist[0]}")
    print(f"  쿼리당 평균 관련(>=1): {report['avg_relevant_per_query(>=1)']} | 정답(>=2): {report['avg_gold(>=2)_per_query']}")
    print(f"  ★ negative 오염도(원본 TF-IDF neg가 사실 관련 문서였던 비율, 등급>=2): {report['negative_contamination(>=2)']}")
    print(f"  → {cfg.out_dir}/qrels.txt, corpus.jsonl, query_meta.jsonl, qrels_report.json")


def llm_calibration(cfg, queries, pool, doc_text, ce_map):
    """--llm-judge: 샘플 쿼리를 LLM으로 재채점해 임계값 캘리브레이션 참고치 제공(선택)."""
    return {"note": "llm-judge 훅 미구현 스텁 — 엔드포인트 지정 시 샘플 재채점", "sampled": min(cfg.llm_judge, len(queries))}


if __name__ == "__main__":
    main()
