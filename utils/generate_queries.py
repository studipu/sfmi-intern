# -*- coding: utf-8 -*-
"""
보험용어_corpus.csv 의 각 passage에서 합성 쿼리를 생성하여
임베딩 파인튜닝용 학습쌍(train_pairs.csv)을 만든다.

출력 포맷 (sentence-transformers의 MultipleNegativesRankingLoss 기준):
    query, positive, positive_id, category, qtype
- query    : 합성 검색 질의
- positive : 정답 passage (corpus의 passage 컬럼)
- 학습 시 배치 내 다른 positive들이 자동으로 negative(in-batch negative)가 됨.
- hard negative가 필요하면 mine_hard_negatives.py 로 추가 컬럼을 붙인다.

LLM 호출은 Anthropic Claude를 사용한다.
    pip install anthropic
    export ANTHROPIC_API_KEY=...   (또는 Claude Code 환경 자격증명)
"""
import csv
import json
import os
import re
import time

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CORPUS = os.path.join(_DATA, "보험용어_corpus.csv")
OUT = os.path.join(_DATA, "train_pairs.csv")
MODEL = "claude-haiku-4-5-20251001"   # 대량 생성용. 품질 원하면 claude-sonnet-5 로 교체
QUERIES_PER_PASSAGE = 4               # passage당 생성할 쿼리 수
BATCH = 10                            # 한 번의 API 호출에 넣을 passage 수

PROMPT_SYS = (
    "당신은 한국어 보험 도메인 검색 데이터셋을 만드는 어노테이터입니다. "
    "주어진 '용어 정의'를 검색해서 찾고 싶은 사용자가 입력할 법한 다양한 질의를 생성합니다."
)

PROMPT_TMPL = """다음은 보험 용어 사전의 항목들입니다. 각 항목(id)마다 그 정의를 검색해 찾으려는 사용자가
입력할 법한 한국어 질의를 정확히 {n}개씩 만들어 주세요.

질의는 서로 다른 유형으로 다양하게 구성합니다:
1) 정의형   : "OOO(이)란 무엇인가요?" 처럼 용어 뜻을 묻는 질문
2) 상황/실무형 : 실제 보험 상황에서 그 개념이 궁금해 던지는 질문 (예: "~한 경우 보상되나요?")
3) 키워드형 : 검색창에 칠 법한 짧은 명사구 (표제어를 그대로 쓰지 말고 정의 내용을 활용)
4) 구어체형 : 표제어를 모른 채 풀어서 설명하듯 묻는 질문

규칙:
- 표제어(term)를 그대로 복붙하지 말고, 정의 내용을 이해해야 답할 수 있는 질의로 만드세요.
- 각 질의는 한 문장, 자연스러운 한국어.
- 반드시 아래 JSON 형식으로만 출력. 다른 설명 금지.

출력형식:
{{"항목id": ["질의1", "질의2", ...], ...}}

항목:
{items}
"""


def get_client():
    from anthropic import Anthropic
    return Anthropic()  # ANTHROPIC_API_KEY 환경변수 사용


def call_llm(client, batch_rows):
    items = "\n".join(
        f'- {r["id"]} | 표제어: {r["term"]} | 정의: {r["definition"]}'
        for r in batch_rows
    )
    prompt = PROMPT_TMPL.format(n=QUERIES_PER_PASSAGE, items=items)
    for attempt in range(4):
        try:
            msg = client.messages.create(
                model=MODEL,
                max_tokens=2000,
                system=PROMPT_SYS,
                messages=[{"role": "user", "content": prompt}],
            )
            text = msg.content[0].text
            text = re.sub(r'^```(?:json)?|```$', '', text.strip(), flags=re.M).strip()
            return json.loads(text)
        except Exception as e:  # noqa
            print(f"  재시도 {attempt+1}: {e}")
            time.sleep(2 * (attempt + 1))
    return {}


def main():
    rows = list(csv.DictReader(open(CORPUS, encoding="utf-8-sig")))
    by_id = {r["id"]: r for r in rows}

    # 이어하기 지원: 이미 생성된 id는 건너뜀
    done_ids = set()
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT, encoding="utf-8-sig")):
            done_ids.add(r["positive_id"])
    todo = [r for r in rows if r["id"] not in done_ids]
    print(f"대상 passage: {len(todo)} / 전체 {len(rows)} (완료 {len(done_ids)})")

    client = get_client()
    write_header = not os.path.exists(OUT)
    fout = open(OUT, "a", encoding="utf-8-sig", newline="")
    w = csv.DictWriter(fout, fieldnames=[
        "query", "positive", "positive_id", "category", "term"])
    if write_header:
        w.writeheader()

    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        result = call_llm(client, batch)
        n = 0
        for pid, queries in result.items():
            if pid not in by_id:
                continue
            r = by_id[pid]
            for q in queries:
                q = q.strip()
                if not q:
                    continue
                w.writerow({
                    "query": q,
                    "positive": r["passage"],
                    "positive_id": r["id"],
                    "category": r["category"],
                    "term": r["term"],
                })
                n += 1
        fout.flush()
        print(f"  {i+len(batch)}/{len(todo)} passage 처리, 이번 배치 쿼리 {n}개")

    fout.close()
    print(f"완료 -> {OUT}")


if __name__ == "__main__":
    main()
