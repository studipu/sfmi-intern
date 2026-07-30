#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""약관 조항(policy_corpus.csv)에서 설계사 관점 학습 쿼리 생성.

`generate_queries.py` 의 인프라(이어하기·인증·조기중단·라인버퍼링·RowWriter)를 그대로
재사용하되, **프롬프트만 약관용으로 교체**한다. 용어사전은 "정의"를 묻지만, 약관 조항은
설계사가 실제로 검색하는 "이 상황 보상되나 / 면책인가 / 어떻게 지급되나" 를 물어야 한다.

핵심: 프롬프트를 clause_type(지급사유·면책·지급세부)별로 분기해, 조항 성격에 맞는 질문을 만든다.

전제:
  - 입력은 build_policy_corpus.py 가 만든 data/policy_corpus.csv (id·term·passage·clause_type…).
  - 단일 정답(single-positive). --matrix-txt 를 안 주면 multi_positive 는 자기 자신뿐.

사용:
    python generate_queries_policy.py --limit 20         # 소량 점검
    python generate_queries_policy.py                    # 전량
    # --auth, --overwrite, --model-id, --abort-after 등은 generate_queries.py 와 동일
"""
from __future__ import annotations
import csv
import re
import sys
from pathlib import Path

import generate_queries as gq

INPUT = "data/policy_corpus.csv"
OUTPUT = "data/policy_llm_queries.csv"
ABBR_CSV = "data/abbreviations.csv"


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


# kind=='abbrev' 로 이미 정책 증강 블록(사용자 지정: 암특치~뇌심특치)만 들어온다.
# 상급종합병원(상종)도 그 블록에 포함돼 사용한다. 추가로 뺄 범용어가 있으면 여기에 넣는다.
GENERIC_SKIP: set[str] = set()


def load_abbrevs(path: str) -> list[tuple[str, str, list[str]]]:
    """(정식명, 정규화 정식명, 약칭들) 목록. kind=abbrev(담보 축약어)만 쓴다.
    product(상품 별칭)는 RAG 메타필터, term_def/review 는 dense 쿼리 증강에 부적합해 제외한다.
    (build_abbreviations.py 가 줄임말 시트의 코멘트를 반영해 kind 를 분류한다)"""
    p = Path(path)
    if not p.exists():
        return []
    out = []
    with p.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("kind") != "abbrev":
                continue
            canon = (r.get("canonical") or "").strip()
            if canon in GENERIC_SKIP:
                continue
            abbrs = [a for a in (r.get("abbrevs") or "").split("|") if a]
            if len(_norm(canon)) >= 4 and abbrs:      # 너무 짧은 범용어 제외
                out.append((canon, _norm(canon), abbrs))
    # 긴 정식명이 짧은 것을 포함하면(예: '종합병원 암 통합치료비' ⊃ '암 통합치료비') 짧은 쪽은
    # 더 구체적인 긴 쪽에만 매칭되게 두어도 되지만, 여기선 단순히 전부 두고 매칭 시 dedup 한다.
    return out


ABBREVS = load_abbrevs(ABBR_CSV)


def teukyak_name(context: str) -> str:
    """context 에서 상품 접두([...])를 떼고, 특약/약관 이름 위주 부분을 남긴다.
    담보명은 여기(특약명)에 있어야 '이 조항이 그 담보를 다룬다'고 볼 수 있다."""
    ctx = re.sub(r"^\s*\[.*?\]\s*", "", context or "")     # [상품 · 카테고리] 제거
    return ctx.split(">")[0] if ">" in ctx else ctx        # 첫 세그먼트(특약명)


def abbrevs_for(row: dict) -> list[str]:
    """이 조항의 특약명에 담보 정식명이 걸리면 해당 약칭들을 돌려준다."""
    tk = _norm(teukyak_name(row.get("context", "")))
    hits: list[str] = []
    for _canon, ncanon, abbrs in ABBREVS:
        if ncanon in tk:
            hits.extend(abbrs)
    return list(dict.fromkeys(hits))

SYSTEM_PROMPT = """너는 한국 손해보험사의 현직 보험설계사(FC)이면서, 동시에 보험 검색용 임베딩 모델의
학습 데이터를 만드는 한국어 데이터 라벨러다.

지금 다루는 자료는 용어 사전이 아니라 **실제 약관의 조항 본문**이다. 네가 만드는 query 는
설계사가 고객을 응대하다가 "이 조항을 찾으려고" 사내 약관 검색창에 입력할 법한 질문이어야 한다.

설계사가 약관 조항을 검색하는 전형적 상황:
1. 보상 가능 여부 — 이런 사고·질병 상황에서 보험금이 나오는지
2. 면책 여부 — 이 경우가 보험금을 안 주는 사유에 해당하는지
3. 지급 절차·금액 — 얼마를, 언제, 어떤 서류로, 누구에게 지급하는지

실제 설계사 질문의 말투(사내 챗봇 로그 기반) — 아래 폭을 골고루 반영하되, 항상 '무엇에 대한'
질문인지는 분명해야 한다:
- 정중한 존댓말: "고객이 자동차 사고로 다쳤는데 이 부상치료 지원금 보상되나요?", "~확인부탁드립니다"
- 짧은 구어체지만 대상은 명확히: "치핵 수술도 이 수술비에서 보상돼?", "음주운전 사고도 면책이야?"
- 고객 상황을 먼저 깔고 묻기: "고객이 ~한 상황인데 ~ 보장되나요?"
- 담보를 줄임말/약칭으로 부르기도 한다(예: 질수=질병입통원수술비, 자부상=자동차사고 부상치료지원금).
  이 조항이 그런 담보를 다루면 약칭을 섞어도 좋다(단, 본문에 근거가 있을 때만).

명사만 나열하는 키워드형은 금지한다. 반드시 문장 형태의 질문이어야 한다.
대상을 빼고 "보장되나요?"처럼 뭉뚱그린 질문은 절대 만들지 마라 — 어느 조항인지 못 찾는다."""

# clause_type 별 지시. 조항 성격에 맞는 질문 각도를 강제한다.
#   예시는 실제 사내 챗봇에 설계사가 입력한 질문의 말투를 본떴다(정중~짧은 구어 혼합).
TYPE_GUIDE = {
    "지급사유": (
        "이 조항은 '보험금을 지급하는 사유'다. 어떤 사고·상태·상황이 보상 대상인지 묻는 질문을 만들어라.\n"
        "예: 자동차 운전 중 사고로 다쳤을 때 이 부상치료 지원금 나오나요? / "
        "고객이 유방암 진단받았는데 이 특정치료비 보장돼? / 치핵 수술도 이 수술비에서 보상되나요?"
    ),
    "면책": (
        "이 조항은 '보험금을 지급하지 않는 사유(면책)'다. 어떤 경우가 보상에서 빠지는지 묻는 질문을 만들어라.\n"
        "예: 고객이 음주 상태로 운전하다 사고 났는데 이건 면책 아닌가요? / "
        "임신 중 생긴 질병도 이 담보에서 보상 안 되나요? / 자해로 인한 경우도 지급 제외되나요?"
    ),
    "지급세부": (
        "이 조항은 '보험금 지급에 관한 세부규정'이다. 지급액 산정·시기·방법·필요 서류·수익자 등\n"
        "실무 처리 방법을 묻는 질문을 만들어라.\n"
        "예: 장해지급률이 사고 후 180일 내 확정 안 되면 보험금 어떻게 계산하나요? / "
        "같은 부위를 두 번 다치면 지급액이 어떻게 되나요? / 수익자 합의 안 되면 어떻게 처리해요?"
    ),
}
DEFAULT_GUIDE = "이 약관 조항의 내용을 실무에서 확인하려는 설계사의 질문을 만들어라."


def prompt_for(row: dict) -> str:
    clause = (row.get("clause_type") or "").strip()
    guide = TYPE_GUIDE.get(clause, DEFAULT_GUIDE)
    teukyak = teukyak_name(row.get("context", "")).strip()
    teukyak_line = f"[담보/특약] {teukyak}\n" if teukyak else ""
    # 이 조항의 담보에 현장 약칭이 있으면 프롬프트에 넣어, user_intent 중 하나가 약칭을 쓰게 한다.
    abbrs = abbrevs_for(row)
    abbr_block = ""
    if abbrs:
        abbr_block = (
            "\n현장 약칭(설계사가 이 담보를 부르는 줄임말): "
            + ", ".join(abbrs[:6])
            + "\n  → user_intent 질문 중 최소 1개는 위 약칭 중 하나를 자연스럽게 써라"
            "(설계사는 정식명 대신 약칭으로 검색한다). 단, 이 조항 내용에 맞을 때만.\n"
        )
    return f"""
아래 약관 조항을 설계사가 검색해서 찾아내게 만들 query 를 생성하라.

[조항 유형] {clause or '약관 조항'}
{teukyak_line}[조 제목] {row.get('term', '')}
[조항 본문]
{gq.clean(row.get('definition', ''))[:1800]}

유형별 지시:
{guide}
{abbr_block}
절대 규칙 (어기면 학습 데이터가 망가진다):
- 질문은 **위 조항 본문만으로 답이 되는 내용**이어야 한다.
- ★ 가장 중요: **무엇에 대한 질문인지 구체적으로 특정하라.** 이 담보가 다루는 실제 대상
  (어떤 사고·질병·부위·조건·상황)을 질문에 반드시 담아라. 한 상품 안에도 담보가 수십 개라,
  "보장되나요?" / "이거 보상돼?" 처럼 대상 없이 뭉뚱그리면 어느 조항인지 못 찾는다.
  나쁜 예: "이 경우 보장되나요?"   좋은 예: "자동차 운전 중 사고로 다쳤을 때 이 부상치료 지원금 나오나요?"
  담보명([담보/특약]의 핵심어)이나 본문 속 구체 조건을 질문에 녹여라.
- **이 조항이 새로 규정하는 '자기 내용'으로만 질문을 만들어라.**
  '제N조에서 정한', '일반사항', '준용' 처럼 다른 조를 가리키는 부분은 그 조의 몫이다.
  참조된 내용(실제 답이 다른 조에 있는 것)으로는 질문을 만들지 마라 — 이 조항의 정답이 아니다.
  예: 본문이 "제7조에서 정한 면책 외에 아래 사유로도 면책"이라면, '아래 사유'만 질문 소재다.
- ★ 지시어로 대상을 대신하지 마라: "이거/이게/이걸/이런/여기/그거/이 부분/이 지원금/이 담보" 처럼
  앞 맥락이나 화면을 가리키는 말로 핵심 대상을 대체하면, 모델은 무엇을 가리키는지 알 수 없다.
  질문만 떼어놓고 봐도 무슨 보장/면책/지급을 묻는지 알 수 있어야 한다.
- 본문·담보명에 없는 금액·나이·질병코드를 지어내지 마라.
- "제N조" 같은 조 번호는 질문에 쓰지 마라(사용자는 조 번호를 모른다).
- 상품명(회사·상품 브랜드)은 질문에 넣지 마라 — 검색은 상품 필터로 좁히므로 불필요하다.
  단, 담보/특약의 성격(무슨 보장인지)은 반드시 드러나야 한다.
- 조항이 여러 항(①②③)을 담고 있으면 앞부분만 보지 말고 여러 항을 두루 소재로 삼아라.

query 유형:
- direct: 이 담보/조항 주제를 비교적 곧장 묻는 질문 (1~2개). 담보의 핵심어를 자연스럽게 포함하라.
- user_intent: 고객 응대 상황을 구체적으로 깔고 던지는 질문 (2~3개). 조 번호·조 제목 표현은 쓰지 않되,
  무엇에 대한 보장/면책/지급인지는 분명히 드러나게 하라.

출력 형식(JSON 만, 설명·마크다운·코드블록 금지):
{{
  "direct": ["...", "..."],
  "user_intent": ["...", "...", "..."]
}}
""".strip()


def query_groups(data: dict, term: str):
    """약관용 완화 필터.

    용어사전판은 direct 에 표제어가 통째로 들어가길 요구했지만, 약관 조항엔 그런 '표제어'가
    없다(term 은 '제3조(보험금의 지급사유)' 같은 조 제목). 그래서 direct 는 조 번호만
    안 쓰면 통과시키고, 비어있지 않기만 하면 된다. 한쪽이 비어도 나머지는 살린다.
    """
    def clean_list(vals):
        out = []
        for v in vals if isinstance(vals, list) else []:
            q = gq.clean(str(v))
            if not q or re.search(r"제\s*\d+\s*조", q):   # 조 번호 노출 질문 제외
                continue
            if gq.has_deictic(q):                          # 지시어로 대상 대신한 질문 제외
                continue
            out.append(q)
        return out

    direct = clean_list(data.get("direct"))
    user_intent = clean_list(data.get("user_intent"))
    if not direct and not user_intent:
        raise ValueError("no usable queries: direct=0 user_intent=0")
    return direct, user_intent


def main() -> None:
    # generate_queries 의 로직을 재사용하되, 프롬프트 관련 함수만 갈아끼운다.
    gq.SYSTEM_PROMPT = SYSTEM_PROMPT
    gq.prompt_for = prompt_for
    gq.query_groups = query_groups

    argv = sys.argv[1:]
    present = {a.split("=", 1)[0] for a in argv}
    for flag, val in (("--input-csv", INPUT), ("--output-csv", OUTPUT)):
        if flag not in present:
            argv += [flag, val]
    sys.argv = [sys.argv[0]] + argv
    gq.main()


if __name__ == "__main__":
    main()
