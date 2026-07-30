#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""chunks.jsonl(약관 조항 청크) → 약관 쿼리 생성용 코퍼스 CSV.

용어사전이 아니라 **실제 약관 조항**으로 학습 쿼리를 만들기 위한 전처리.
설계사의 실무 질문(보상 가능/면책/지급 절차)은 조항 유형에 직접 대응하므로,
그 세 유형만 뽑아 조(jo) 단위로 코퍼스를 구성한다.

■ 왜 이렇게 하나 (chunks.jsonl 실측 근거)
  - 검색 단위 = 조(jo). 항(hang)은 조의 하위라 맥락이 잘려 단독 검색에 부적합.
    jo 청크의 text 는 그 조의 항 내용을 이미 포함한다.
  - clause_type ∈ {지급사유, 면책, 지급세부} 만. '정의'는 용어사전과 겹치고 '기타'는 저가치.
  - 공유 표준약관은 청킹 단계에서 이미 1개 청크로 병합돼 products 에 여러 상품이 들어있다
    (중복 청크가 아님). 그래서 jo·핵심유형에서는 본문이 전부 고유 → 단일 정답(single-positive).
    multi-positive 가 필요하면 이 코퍼스에 대해 별도 CE 유사도 패스를 돌려야 한다(후속 작업).

출력 CSV 스키마는 generate_queries.py 가 그대로 읽을 수 있게 맞춘다:
  id, term(=조 제목), definition/passage(=조 본문), category, subgroup(=clause_type),
  그리고 프롬프트 분기·맥락용 추가 컬럼(clause_type, product_name, n_products, section, gwan, context).

사용:
    python build_policy_corpus.py                       # 기본: 핵심 3유형, jo 단위
    python build_policy_corpus.py --clause-types 지급사유 면책 지급세부 정의
    python build_policy_corpus.py --max-chars 3000      # 너무 긴 조는 잘라 저장
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

CORE_TYPES = ["지급사유", "면책", "지급세부"]


# NUL(\x00) 등 제어문자. 원본 약관 텍스트에 드물게 섞여 있어 CSV 를 깨뜨린다
# (csv 모듈이 "line contains NUL" 로 거부). 탭·개행만 남기고 제거한다.
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def sanitize(text: str) -> str:
    return _CTRL_RE.sub("", text or "")


def body_of(text: str) -> str:
    """text 첫 줄은 context 헤더('[...] > 제N조(...)')이므로 본문만 남긴다."""
    text = sanitize(text)
    return text.split("\n", 1)[1].strip() if "\n" in text else text.strip()


def norm_body(text: str) -> str:
    return re.sub(r"\s+", " ", body_of(text)).strip()


_STUB_RE = re.compile(r"(준용|에서 정한|에 따릅니다|와 같습니다|에 정한 바|를 따릅니다|에 의합니다)")
_REF_JO_RE = re.compile(r"제\s*(\d+)\s*조")


def extract_refs(text: str, self_jo_no) -> list[str]:
    """본문이 가리키는 '다른 조'의 번호를 뽑는다(자기 조 번호는 제외).

    RAG 때 검색으로 이 조항을 찾은 뒤, 여기 담긴 조 번호를 따라 참조 조항을 ID 로
    펼치기(reference expansion) 위한 구조적 링크. '일반사항'(조번호 없이 base 약관을
    가리킴)은 general_ref 로 따로 표시한다.
    """
    self_no = str(self_jo_no) if self_jo_no not in (None, "") else None
    nums = [n for n in dict.fromkeys(_REF_JO_RE.findall(body_of(text))) if n != self_no]
    return nums


def is_stub(text: str) -> bool:
    """짧으면서 다른 조/항 참조가 본문의 핵심인 스텁 조항. 본문만으로 답이 안 나온다."""
    b = body_of(text)
    return len(b) < 250 and bool(_STUB_RE.search(b)) and bool(re.search(r"제\s*\d+\s*[조항]", b))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=Path, default=Path("chunks.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/policy_corpus.csv"))
    ap.add_argument("--level", default="jo", help="검색 단위 (기본 jo)")
    ap.add_argument("--clause-types", nargs="+", default=CORE_TYPES)
    ap.add_argument("--max-chars", type=int, default=0, help="본문 최대 길이(0=무제한). 초과분은 잘라 저장")
    ap.add_argument("--drop-stubs", action="store_true",
                    help="다른 조 참조 위주의 스텁 조항 제외(본문만으로 답이 안 나오는 것)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    keep_types = set(args.clause_types)
    rows = []
    with open(args.chunks, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"입력 청크 {len(rows):,}")

    # 1) 필터: 지정 level + 지정 clause_type
    sel = [o for o in rows
           if o.get("level") == args.level and o.get("clause_type") in keep_types]
    print(f"  level={args.level} & clause_type∈{sorted(keep_types)} → {len(sel):,}")

    # 2a) 스텁 조항 제외(옵션)
    if args.drop_stubs:
        before = len(sel)
        sel = [o for o in sel if not is_stub(o["text"])]
        print(f"  스텁 조항 제외: {before:,} → {len(sel):,} (-{before - len(sel)})")
    else:
        n_stub = sum(1 for o in sel if is_stub(o["text"]))
        print(f"  (참고) 스텁 조항 {n_stub}건 — 본문만으로 답 어려움. 빼려면 --drop-stubs")

    # 2b) 본문 dedup (혹시 남아있을 완전중복 제거, 대표는 products 가 가장 많은 것)
    groups: dict[str, list] = defaultdict(list)
    for o in sel:
        groups[hashlib.md5(norm_body(o["text"]).encode()).hexdigest()].append(o)
    reps = [max(g, key=lambda o: o.get("n_products", 1)) for g in groups.values()]
    if len(reps) < len(sel):
        print(f"  본문 완전중복 제거: {len(sel):,} → 대표 {len(reps):,}")

    reps.sort(key=lambda o: o.get("chunk_id", ""))   # 재현성 있는 순서
    if args.limit:
        reps = reps[: args.limit]

    # 3) CSV 작성
    #    - passage(=학습 positive_text / 검색 인덱스 대상): 상품맥락(context) + 본문.
    #      상품·관·조 경로가 앞에 실려 근사중복 조항이 임베딩상 구별된다(256자 절단 충돌 53%→17%).
    #      RAG 인덱스도 반드시 같은 형식(context+본문)으로 임베딩해야 학습과 일치한다.
    #    - definition(=LLM 프롬프트 입력): 상품맥락 없는 순수 본문. LLM 은 상품명이 아니라
    #      조항 '내용'으로 질문을 만들어야 하므로 prefix 를 주지 않는다.
    #    - products: 이 조항이 적용되는 전체 상품(파이프 구분). RAG 에서 상품 메타필터로 쓴다.
    FIELDS = ["id", "term", "definition", "passage", "category", "subgroup",
              "clause_type", "product_name", "n_products", "products",
              "refs", "general_ref", "section", "gwan", "context"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    empty_title = truncated = 0
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for o in reps:
            text = body_of(o["text"])
            if args.max_chars and len(text) > args.max_chars:
                text = text[: args.max_chars]; truncated += 1
            title = (o.get("jo_title") or "").strip()
            if not title:
                title = (o.get("clause_type") or o.get("gwan") or "약관 조항").strip()
                empty_title += 1
            jo_no = o.get("jo_no")
            term = f"제{jo_no}조({title})" if jo_no else title
            ctx = sanitize(o.get("context") or "").strip()
            passage = f"{ctx}\n{text}" if ctx else text     # 상품맥락 + 본문
            products = o.get("products") or [o.get("product_name", "")]
            refs = extract_refs(o["text"], o.get("jo_no"))
            w.writerow({
                "id": o["chunk_id"],
                "term": term,                       # generate_queries.read_csv 가 non-empty 요구
                "definition": text,                 # 순수 본문(프롬프트용)
                "passage": passage,                 # 상품맥락+본문(positive_text/인덱스용)
                "category": o.get("category", "") or "",
                "subgroup": o.get("clause_type", "") or "",
                "clause_type": o.get("clause_type", "") or "",
                "product_name": o.get("product_name", "") or "",
                "n_products": o.get("n_products", 1),
                "products": "|".join(p for p in products if p),
                "refs": "|".join(refs),             # 이 조항이 가리키는 다른 조 번호(RAG 참조펼침용)
                "general_ref": "1" if "일반사항" in text else "",  # base 약관(일반사항) 참조 여부
                "section": o.get("section", "") or "",
                "gwan": o.get("gwan", "") or "",
                "context": ctx,
            })

    print(f"\n→ {args.out}  ({len(reps):,}행)")
    print(f"  clause_type: {dict(Counter(o.get('clause_type') for o in reps))}")
    print(f"  category: {dict(Counter(o.get('category') for o in reps))}")
    print(f"  jo_title 없어 대체한 행 {empty_title} | max-chars 로 자른 행 {truncated}")
    shared = sum(1 for o in reps if o.get("n_products", 1) > 1)
    allprod = {p for o in reps for p in (o.get("products") or [])}
    print(f"  공유 표준약관(n_products>1): {shared:,} ({shared/len(reps):.0%}) | 등장 상품 {len(allprod)}개")
    print("  passage = 상품맥락(context) + 본문  |  definition = 순수 본문(프롬프트용)")
    print("  ※ RAG: products 컬럼으로 상품 필터 → 그 안에서 dense 검색. "
          "인덱스도 passage 와 같은 형식(context+본문)으로 임베딩할 것.")


if __name__ == "__main__":
    main()
