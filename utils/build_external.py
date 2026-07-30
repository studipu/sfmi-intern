# -*- coding: utf-8 -*-
"""
전체_용어_중복제거_정규화.csv(CP949)의 용어들을 보험용어_corpus.csv 형식으로 변환하여 append.

- category : "외부 용어사전" (통일)
- subgroup : 출처 사전명(단일) / "공통(N개 사전)"(다중) / ""(출처없음)
- term_key : 용어 (보험사별 동일 표제어는 같은 개념 -> 같은 키)
- 기존 corpus 행은 그대로 두고 뒤에 이어붙임(ID는 마지막+1부터)
- 완전중복(정규화된 term+definition)은 기존/신규 통틀어 1건만 유지
"""
import csv
import os
import re
import unicodedata

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
SRC = os.path.join(_DATA, "전체_용어_중복제거_정규화.csv")
CORPUS = os.path.join(_DATA, "보험용어_corpus.csv")
CATEGORY = "외부 용어사전"

FIELDS = ["id", "category", "subgroup", "term", "definition",
          "passage", "term_key", "char_len"]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    s = s.replace("​", "").replace("\r", " ").replace("\n", " ")
    s = re.sub(r"[ \t]+", " ", s).strip()
    return s


def clean_src(src: str) -> str:
    src = (src or "").strip()
    if not src:
        return ""
    parts = [p.strip() for p in src.split("|") if p.strip()]

    def one(p):
        p = re.sub(r"\.csv$", "", p)
        p = re.sub(r"^\d+_", "", p)
        p = re.sub(r"_\d{8}$", "", p)
        return p.replace("_", " ").strip()

    names = [one(p) for p in parts]
    if len(names) == 1:
        return names[0]
    return f"공통({len(names)}개 사전)"


def main():
    # 기존 corpus 로드
    existing = list(csv.DictReader(open(CORPUS, encoding="utf-8-sig")))
    seen = set()  # (norm_term, norm_def)
    max_idx = 0
    for r in existing:
        seen.add((norm(r["term"]), norm(r["definition"])))
        m = re.match(r"INS_(\d+)", r["id"])
        if m:
            max_idx = max(max_idx, int(m.group(1)))

    # 외부 CSV 로드/변환
    src_rows = list(csv.DictReader(open(SRC, encoding="cp949")))
    new_rows = []
    skipped_dup = 0
    skipped_bad = 0
    idx = max_idx
    for r in src_rows:
        term = norm(r.get("용어", ""))
        defi = norm(r.get("정의", ""))
        if not term or len(defi) < 2 or defi == term:
            skipped_bad += 1
            continue
        key = (term, defi)
        if key in seen:
            skipped_dup += 1
            continue
        seen.add(key)
        idx += 1
        passage = f"{term}: {defi}"
        new_rows.append({
            "id": f"INS_{idx:04d}",
            "category": CATEGORY,
            "subgroup": clean_src(r.get("출처파일", "")),
            "term": term,
            "definition": defi,
            "passage": passage,
            "term_key": term,
            "char_len": len(passage),
        })

    # 기존 + 신규 이어쓰기 (기존 행은 값 변경 없음)
    with open(CORPUS, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(existing)
        w.writerows(new_rows)

    print(f"기존 행: {len(existing)}")
    print(f"외부 원본행: {len(src_rows)} | 추가: {len(new_rows)} "
          f"| 중복스킵: {skipped_dup} | 불량스킵: {skipped_bad}")
    print(f"신규 ID: INS_{max_idx+1:04d} ~ INS_{idx:04d}")
    print(f"최종 총행: {len(existing) + len(new_rows)}")


if __name__ == "__main__":
    main()
