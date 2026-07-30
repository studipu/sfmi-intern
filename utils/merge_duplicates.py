# -*- coding: utf-8 -*-
"""
개념 중복(표기 변형) passage 안전 병합 + 중복쿼리 false-negative 정리.

[Part A] 안전 병합: 한자/영문/띄어쓰기만 다른 진짜 중복만 병합.
  - core term(표제어에서 한자·영문·/슬래시/·순수 한자/영문 괄호주석 제거, 한글 괄호는 유지)
    가 같고 + 정의 char-3gram 자카드 >= 0.6 인 것만 union.
  - 맥락 변형(전부손해(자동차)/(휴대폰), 입원의료비(산정특례), 자기부담금(자동차) 등)은
    한글 괄호가 core에 남아 자동 보존됨.
[Part B] FN 정리: 병합 후에도 남는 '동일 쿼리 → 다른 정답' 충돌을 정규화 쿼리 기준
  dedup(첫 행 유지)으로 제거. triplet의 self-negative(neg가 pos로 병합)도 제거.
[재분할] utils/resplit.py 의 그룹 분할로 train/eval 재생성.

대상 파일은 *.premerge 로 백업. 감사용 merge_report.csv + merged_terms.md 생성.
"""
import csv
import os
import re
import shutil
import unicodedata
from collections import defaultdict

import resplit  # 같은 utils 폴더의 그룹 재분할 재사용

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CORPUS = os.path.join(_DATA, "보험용어_corpus.csv")
PAIRS = os.path.join(_DATA, "train_pairs.csv")
TRIPLETS = os.path.join(_DATA, "train_triplets.csv")
REPORT = os.path.join(_DATA, "merge_report.csv")
SUMMARY = os.path.join(_DATA, "merged_terms.md")
DEF_SIM_THR = 0.6
EXTERNAL_CAT = "외부 용어사전"
CTX = re.compile(r"\((자동차|휴대폰|산정특례|생명보험|자기차량손해|조종|재물손해)")


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(p, rows, fields):
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def NFC(s):
    return unicodedata.normalize("NFC", s or "")


def core(t):
    """핵심 한글표제어: 한자·영문·/슬래시/·순수한자/영문 괄호 제거, 한글 괄호는 유지."""
    t = NFC(t)
    t = re.sub(r"/[^/]*/", "", t)
    t = re.sub(r"\(([^)]*)\)", lambda m: "" if not re.search(r"[가-힣]", m.group(1)) else m.group(0), t)
    t = re.sub(r"（([^）]*)）", lambda m: "" if not re.search(r"[가-힣]", m.group(1)) else m.group(0), t)
    t = re.sub(r"→.*$", "", t)
    t = re.sub(r"\b구\s+", "", t)
    t = re.sub(r"[A-Za-z]+", "", t)
    t = re.sub(r"[一-鿿]+", "", t)
    t = re.sub(r"[\s·,./\-~ㆍ'\"]+", "", t)
    return t.lower().strip()


def qnorm(s):
    return re.sub(r"\s+", "", NFC(s)).lower()


def grams(s, n=3):
    s = re.sub(r"\s+", "", NFC(s))
    return {s[i:i+n] for i in range(max(0, len(s) - n + 1))}


def jac(a, b):
    A, B = grams(a), grams(b)
    return len(A & B) / (len(A | B) or 1)


def id_num(i):
    m = re.match(r"INS_(\d+)", i or "")
    return int(m.group(1)) if m else 10**9


def main():
    corpus = read(CORPUS)
    cfields = list(corpus[0].keys())
    by_id = {r["id"]: r for r in corpus}

    # ── Part A: core term 그룹 → 정의 유사도로 병합 ──
    groups = defaultdict(list)
    for r in corpus:
        groups[core(r["term"])].append(r)

    remap = {}          # id -> canonical id
    canon_of = {}       # canonical id -> row
    merge_sets = []     # [(canonical_row, [merged_rows...])]
    for k, grp in groups.items():
        if not k or len(grp) < 2:
            continue
        # 근접-동일 정의끼리 union (base 연결)
        for base in grp:
            comp = [base]
            for r in grp:
                if r is not base and r["id"] not in remap and jac(base["definition"], r["definition"]) >= DEF_SIM_THR:
                    comp.append(r)
            if len(comp) >= 2 and base["id"] not in remap:
                canonical = min(comp, key=lambda r: (r["category"] == EXTERNAL_CAT,
                                                      -len(r["definition"]), id_num(r["id"])))
                canon_of[canonical["id"]] = canonical
                for r in comp:
                    remap[r["id"]] = canonical["id"]
                merge_sets.append((canonical, [r for r in comp if r["id"] != canonical["id"]]))

    dropped_ids = {i for i, c in remap.items() if i != c}
    new_corpus = [r for r in corpus if r["id"] not in dropped_ids]

    # 오병합(맥락표식 섞임) 검증
    risky = [ms for ms in merge_sets if len({bool(CTX.search(r["term"]))
             for r in [ms[0]] + ms[1]}) > 1]
    assert not risky, f"맥락 변형 오병합 감지: {[(c['term'], [m['term'] for m in ms]) for c, ms in risky]}"

    # ── 백업 ──
    for p in [CORPUS, PAIRS, TRIPLETS]:
        shutil.copy(p, p + ".premerge")

    write(CORPUS, new_corpus, cfields)

    # ── remap 헬퍼 ──
    def canon_row(i):
        cid = remap.get(i, i)
        return cid, (canon_of.get(cid) or by_id.get(cid))

    # ── Part A 적용 + Part B(정규화 쿼리 dedup) ──
    stats = {}
    for path, which in [(PAIRS, "pair"), (TRIPLETS, "triplet")]:
        rows = read(path)
        fields = list(rows[0].keys())
        out, seen_q, self_neg, coll = [], set(), 0, 0
        # 정규화 쿼리별 첫 positive_id 기록(교차 충돌 카운트용)
        for r in rows:
            pid, cr = canon_row(r["positive_id"])
            r["positive_id"] = pid
            r["positive"] = cr["passage"]; r["term"] = cr["term"]; r["category"] = cr["category"]
            if "term_key" in r:
                r["term_key"] = cr.get("term_key", cr["term"])
            if which == "triplet":
                nid, nr = canon_row(r["negative_id"])
                if nid == pid:                      # neg가 pos로 병합 = 원래 false negative
                    self_neg += 1
                    continue
                r["negative_id"] = nid; r["negative"] = nr["passage"]
            q = qnorm(r["query"])
            if q in seen_q:                          # 동일 쿼리 → 이미 채택된 정답과 충돌/중복 제거
                coll += 1
                continue
            seen_q.add(q)
            out.append(r)
        write(path, out, fields)
        stats[os.path.basename(path)] = (len(rows), len(out), self_neg, coll)

    # ── 리포트 ──
    rep = []
    for c, ms in merge_sets:
        for m in ms:
            rep.append({"canonical_id": c["id"], "canonical_term": c["term"],
                        "merged_id": m["id"], "merged_term": m["term"],
                        "def_sim": round(jac(c["definition"], m["definition"]), 3)})
    write(REPORT, rep, ["canonical_id", "canonical_term", "merged_id", "merged_term", "def_sim"])

    with open(SUMMARY, "w", encoding="utf-8") as f:
        f.write(f"# 병합된 용어 목록 ({len(merge_sets)}그룹, {len(dropped_ids)}개 흡수)\n\n")
        f.write("`canonical ← [흡수된 표기 변형]` (정의 유사도)\n\n")
        for c, ms in sorted(merge_sets, key=lambda x: id_num(x[0]["id"])):
            items = ", ".join(f"{m['term']}({round(jac(c['definition'], m['definition']),2)})" for m in ms)
            f.write(f"- **{c['term']}** `[{c['id']}]` ← {items}\n")

    # ── 재분할 ──
    resplit.resplit("train_pairs.csv", "train_queries.csv", "eval_queries.csv")
    resplit.resplit("train_triplets.csv", "train_triplets_train.csv", "train_triplets_eval.csv")

    # ── 로그 ──
    print(f"[Part A] 병합 그룹 {len(merge_sets)} | 흡수 passage {len(dropped_ids)} "
          f"| corpus {len(corpus)}→{len(new_corpus)} | 맥락 오병합 0 ✅")
    for name, (a, b, sn, coll) in stats.items():
        print(f"[Part B] {name}: {a}→{b}  (self-neg 제거 {sn}, 중복쿼리 제거 {coll})")
    print(f"요약: {SUMMARY} | 감사: {REPORT} | 백업 *.premerge")


if __name__ == "__main__":
    main()
