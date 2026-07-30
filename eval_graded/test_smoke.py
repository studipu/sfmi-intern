# -*- coding: utf-8 -*-
"""
스모크 테스트(--dry-run): 모델 없이 파이프라인 검증.
  1) build_qrels 가 qrels.txt(등급 3/2/1/0)·corpus.jsonl·query_meta.jsonl·리포트 생성
  2) qrels 포맷(TREC 4열) 유효, 등급값 {0,1,2,3}, positive_id 는 등급3
  3) evaluate 가 run_*.trec 생성 (pytrec_eval 있으면 지표까지)
실행:  pytest eval_graded/test_smoke.py   또는  python eval_graded/test_smoke.py
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "sample_triplets.csv")
OUT = os.path.join(HERE, "_smoke_out")


def run(mod, *args):
    r = subprocess.run([sys.executable, os.path.join(HERE, mod), "--dry-run", *args],
                       capture_output=True, text=True)
    assert r.returncode == 0, f"{mod} 실패:\n{r.stdout}\n{r.stderr}"
    return r.stdout


def test_smoke(tmp_path=None):
    out = str(tmp_path) if tmp_path else OUT
    os.makedirs(out, exist_ok=True)

    # dry-run 프록시 CE는 낮아 순수 CE로는 1/2가 안 나옴 → same_term_floor=1 로 등급1 시연
    log = run("build_qrels.py", "--input-csv", SAMPLE, "--out-dir", out, "--same-term-floor", "1")
    # qrels 검증
    qrels_p = os.path.join(out, "qrels.txt")
    assert os.path.exists(qrels_p)
    pos_grades, grades = [], set()
    q_pos = {}
    for o in open(os.path.join(out, "query_meta.jsonl"), encoding="utf-8"):
        import json; q = json.loads(o); q_pos[q["query_id"]] = q["positive_id"]
    for line in open(qrels_p, encoding="utf-8"):
        qid, z, did, g = line.split()
        assert z == "0"; g = int(g); grades.add(g)
        assert g in (0, 1, 2, 3)
        if did == q_pos.get(qid):
            pos_grades.append(g)
    assert pos_grades and all(g == 3 for g in pos_grades), "positive_id 는 등급3 이어야"
    assert os.path.exists(os.path.join(out, "corpus.jsonl"))
    assert os.path.exists(os.path.join(out, "qrels_report.json"))
    assert "등급 분포" in log

    # evaluate: run 파일 생성
    run("evaluate.py", "--out-dir", out, "--models", "BAAI/bge-m3")
    runs = [f for f in os.listdir(out) if f.startswith("run_") and f.endswith(".trec")]
    assert runs, "run 파일이 생성되지 않음"

    # diagnostics
    run("diagnostics.py", "--triplets", SAMPLE, "--corpus", os.path.join(out, "corpus.jsonl"),
        "--out-dir", out, "--confusion-pairs", os.path.join(HERE, "confusion.example.jsonl"))
    assert os.path.exists(os.path.join(out, "diagnostics.json"))

    print("스모크 통과 ✅  (qrels 등급 present:", sorted(grades), ")")


if __name__ == "__main__":
    test_smoke()
