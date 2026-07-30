from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any


# ap-northeast-2 에는 4.5 세대의 apac. 프로파일이 없어 global. 프로파일을 쓴다.
# (global. 은 전 세계 리전으로 라우팅될 수 있음 — 데이터 소재지 정책 확인 필요)
# 컬럼 순서를 상수로 고정한다. 이어하기(append) 시 순서가 흔들리면 파일이 깨진다.
FIELDNAMES = [
    "query", "positive_id", "term", "positive_text", "query_type",
    "multi_positive_ids", "category", "subgroup", "definition", "query_id",
]

DEFAULT_REGION = "ap-northeast-2"
DEFAULT_MODEL_ID = "global.anthropic.claude-opus-4-8"
MAX_DEFINITION_CHARS = 1500

# 이 임베딩 모델의 실제 사용자는 '현직 보험설계사'다. 그래서 학습 쿼리도 일반 가입자가 아니라
# 설계사가 업무 중 검색창에 치는 질문 분포를 따라가야 한다.
SYSTEM_PROMPT = """너는 한국 보험사의 현직 보험설계사(FC)이면서, 동시에 보험 검색용 임베딩 모델의
학습 데이터를 만드는 한국어 데이터 라벨러다.

네가 만드는 query 는 "설계사가 업무 중 사내 용어·약관 검색창에 실제로 입력할 법한 질문"이어야 한다.
일반 가입자가 아니라 **고객을 앞에 두고 답을 찾아야 하는 실무자**의 시점으로 써라.

설계사가 검색하는 전형적 상황:
1. 인수 심사 — 이 고객 조건(나이·직업·병력·기존 계약)으로 신규 계약이 되는지
2. 정합성·승환 — 고객이 기존에 가입한 상품을 내가 제안하는 상품으로 대체해도 되는지, 뭘 확인해야 하는지
3. 보상 가능 여부 — 이런 사고·질병 상황에서 보험금이 나오는지, 면책 사유는 아닌지
4. 지급 절차 — 청구에 필요한 서류, 지급 시기, 일부 선지급 가능 여부
5. 계약 관리 — 실효·부활·해지환급금·보험료 납입 관련 처리
6. 용어 확인 — 약관에서 본 낯선 용어가 정확히 무슨 뜻인지

실제 설계사 질문의 말투(사내 챗봇 로그 기반) — 아래 폭을 골고루 반영하라:
- 정중한 존댓말: "~확인부탁드립니다", "~문의드립니다", "~궁금합니다", "~인지 확인하고 싶습니다"
- 짧은 구어체: "~뭐예요?", "~알려줘", "이거 되나요?", "~차이가 뭐예요?"
- 상황을 먼저 깔고 묻기: "고객이 ~했는데 ~인가요?", "~했으나 ~안 됩니다. 왜 그런가요?"
- 담보·상품을 줄임말/약칭으로 부르기도 한다(예: 납면=납입면제, 질수=질병수술비).

단, 명사만 나열하는 키워드형은 금지한다. 반드시 문장 형태의 질문이어야 한다."""


def read_csv(path: Path) -> list[dict[str, str]]:
    for encoding in ("utf-8-sig", "utf-8", "cp949"):
        try:
            with path.open("r", encoding=encoding, newline="") as f:
                return [row for row in csv.DictReader(f) if row.get("id") and row.get("term")]
        except UnicodeDecodeError:
            pass
    raise ValueError(f"could not decode {path}")


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def norm(text: str) -> str:
    return "".join(ch for ch in text if ch.isalnum()).lower()


def contains_term(query: str, term: str) -> bool:
    return bool(term) and norm(term) in norm(query)


TERM_SPLIT_RE = re.compile(r"[,/·・]|\s*및\s*|\s*또는\s*")


def base_term(term: str) -> str:
    """표제어에서 괄호 주석(한자·영문·법조문)과 뒤에 붙은 영문 표기를 걷어낸다.

    '설계판매(設計販賣) selling by design' → '설계판매'
    """
    base = clean(re.sub(r"[（(].*?[)）]", " ", term))
    return clean(re.sub(r"[A-Za-z][A-Za-z\s\-']*$", "", base))


def term_variants(term: str) -> list[str]:
    """direct 판정에 쓸 표제어 후보들.

    코퍼스 표제어의 49%가 괄호 주석을 달고 있고, '습관성 유산, 불임 및 인공수정' 처럼
    여러 개념을 묶은 것도 있다. 이런 표제어는 자연스러운 질문에 통째로 들어갈 수 없어서
    전체 일치만 요구하면 direct 가 영영 만들어지지 않는다(기존 CSV 에서 괄호 표제어의
    direct 는 1,220개 중 10개뿐이었다). 그래서 괄호를 벗긴 형태와, 구분자로 나눈
    각 조각도 인정한다.
    """
    base = base_term(term)
    variants = [clean(term), base]
    parts = [clean(p) for p in TERM_SPLIT_RE.split(base)]
    if len(parts) > 1:
        variants.extend(parts)
    return [v for v in dict.fromkeys(variants) if len(norm(v)) >= 2]


def definition_text(text: str) -> str:
    """정의 전문을 프롬프트에 넘긴다.

    이전 구현(first_sentence)은 첫 문장만 넘겼다. 코퍼스의 38.5%(960/2,491)가 여러 문장이라
    그 항목들은 평균 62.9%의 내용이 LLM 에 전달되지 않았고, 특히 '다만~' 단서조항(7.3%)과
    ①②③ 항목 나열(7.6%)이 통째로 빠졌다. 학습 타깃인 positive_text 는 passage 전문인데
    쿼리는 그 33% 만 보고 만들어져, 뒷부분 내용으로는 검색되는 쿼리가 아예 없었다.
    현재 코퍼스의 최대 정의 길이는 906자라 아래 상한에 걸리는 항목은 없다.
    """
    return clean(text)[:MAX_DEFINITION_CHARS]


def read_matrix(path: Path, min_score: int) -> dict[str, list[str]]:
    positives: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 4:
                source_id, _zero, doc_id, score = parts
            elif len(parts) == 3:
                source_id, doc_id, score = parts
            else:
                continue
            if int(score) >= min_score:
                positives.setdefault(source_id, [])
                if doc_id not in positives[source_id]:
                    positives[source_id].append(doc_id)
    return positives


def prompt_for(row: dict[str, str]) -> str:
    return f"""
아래 정답 passage를 설계사가 검색해서 찾아내게 만들 query를 생성하라.

정답 용어: {row["term"]}
정답 정의: {definition_text(row.get("definition", ""))}

가장 중요:
- 규칙 기반 템플릿처럼 만들지 마라.
- 정의 문장을 복사하거나 살짝 바꿔 쓰지 마라.
- 키워드 나열형 질문을 만들지 마라.
- user_intent는 정답 용어를 모른 채, 고객 응대 중 마주친 상황으로 묻는 말이어야 한다.
  시스템 지시의 6가지 상황(인수심사·정합성/승환·보상가능·지급절차·계약관리·용어확인) 중
  이 정의로 답할 수 있는 것을 골라 서로 다른 상황으로 구성하라.
- 고객을 지칭하는 실무 표현을 섞어라. 예: 고객이, 계약자분이, 청약서에, 약관에서 뭐라고 보나.

좋은 스타일 예시(실제 설계사가 사내 챗봇에 입력한 질문의 말투):
- 지정대리청구인이 무엇이고 어떻게 지정해야 하는지 확인부탁드립니다.
- 배서서류 제출 시 원본으로 제출해야 하는 경우가 어떤 건지 확인부탁드립니다.
- 보험료 안정화할인이 무엇인지 문의드립니다.
- 인감증명서 발급일자가 3개월 경과한 경우도 인정되나요?
- 실효된 계약은 언제까지 부활이 가능한가요?
- 실효최고 선녹취란 무엇인가요?
- 질권해지 서류 뭐예요?
- 고객 직업이 바뀌었는데 알리지 않으면 나중에 문제가 되나요?

절대 규칙 (어기면 학습 데이터가 망가진다):
- 질문은 **위 정의만으로 답이 되는 내용**이어야 한다.
- ★ 무엇에 대한 질문인지 반드시 드러나게 하라. 이 용어가 가리키는 대상(개념·상황·조건)이
  질문 안에 구체적으로 담겨야 한다. 검색 모델은 질문 문장만 보고 정답을 찾으므로,
  질문만 떼어놓고 봐도 무슨 개념을 묻는지 알 수 있어야 한다.
- ★ 지시어로 대상을 대신하지 마라: "이거/이게/이걸/이런/여기/그거/이 부분/이 사람/이 금액" 처럼
  앞 맥락이나 화면을 가리키는 말로 핵심 대상을 대체하면, 모델은 무엇을 가리키는지 알 수 없다.
  나쁜 예: "청약서에 x+t세로 표시된 부분이 있는데 이게 무슨 뜻인가요?"(무엇을 묻는지 불명)
  좋은 예: "청약서에 x+t세로 나오는 나이 표기는 현재 나이에 경과 연수를 더한 값인가요?"(대상 명시)
- 정의에 없는 상품명·특약명·회사명·금액·나이 기준을 지어내지 마라.
  ("삼성화재 무배당 건강보험", "40세 남성 기준" 처럼 정의에 없는 구체값 금지)
- 상황 설정은 정의가 다루는 개념 범위 안에서만 하라.

규칙:
- JSON만 출력한다. 설명, 마크다운, 코드블록은 금지한다.
- direct는 1~2개 생성한다.
- user_intent는 1~3개 생성한다.
- direct에는 정답 용어명을 자연스럽게 포함한다.
- user_intent에는 정답 용어명을 그대로 복붙하진 마라. 다만 **무슨 개념·대상을 묻는지는 반드시
  드러나게** 하라(용어의 핵심 어근이나 정의 속 구체 대상을 질문에 녹여라). 용어를 완전히
  숨겨 상황만 뭉뚱그리면, 그 상황이 여러 용어에 걸려 어느 것이 정답인지 특정할 수 없다.
- 반드시 정답 positive passage 하나를 더 잘 찾도록 의도를 명확히 한다.
- 정의가 여러 문장이면 앞부분만 보지 말고 전체를 고르게 다뤄라.
  특히 "다만~" 같은 예외·단서 조항과 ①②③ 로 나열된 항목도 질문 소재로 삼아라.

출력 형식:
{{
  "direct": ["...", "..."],
  "user_intent": ["...", "...", "..."]
}}
""".strip()


def parse_json(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text.strip(), flags=re.S)
    if not match:
        raise ValueError(f"no json object: {text[:120]}")
    return json.loads(match.group(0))


def call_bedrock(client: Any, model_id: str, prompt: str, temperature: float) -> dict[str, Any]:
    # 설계사 시점 질문은 상황 설명이 붙어 길어지므로 maxTokens 는 1000 으로 여유를 둔다.
    # (부족하면 JSON 이 잘려 parse_json 이 실패하고 해당 용어가 통째로 스킵된다)
    # temperature 는 일부 최신 모델(예: Sonnet 4.5)에서 deprecated → 넘기면 ValidationException.
    # temperature < 0 이면 아예 전달하지 않아 모델 기본값을 쓰게 한다.
    cfg: dict[str, Any] = {"maxTokens": 1000}
    if temperature is not None and temperature >= 0:
        cfg["temperature"] = temperature
    response = client.converse(
        modelId=model_id,
        system=[{"text": SYSTEM_PROMPT}],       # 보험설계사 페르소나
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig=cfg,
    )
    return parse_json(response["output"]["message"]["content"][0]["text"])


def make_row(row: dict[str, str], query: str, query_type: str, multi_positive_ids: list[str]) -> dict[str, str]:
    return {
        "query": query,
        "positive_id": row["id"],
        "term": row["term"],
        "positive_text": row.get("passage") or f"{row['term']}: {row.get('definition', '')}",
        "query_type": query_type,
        "multi_positive_ids": "|".join(multi_positive_ids),
        "category": row.get("category", ""),
        "subgroup": row.get("subgroup", ""),
        "definition": row.get("definition", ""),
    }


# 대상을 가리키는 지시어. 이런 말로 핵심 대상을 대신하면 검색 모델이 무엇을 묻는지 알 수 없어
# 학습쌍이 망가진다(실측: 완전실패 쿼리의 40%가 지시어 포함). 생성 시점에 걸러낸다.
_DEICTIC_RE = re.compile(
    r"이게|이거|이걸|이런|이거를|여기에|여기서|여긴|그거|저거|"
    r"이 사람|이 금액|이 부분|이 상품|이 지원금|이 담보|이 특약|이 제도|이 계약|이 서류|이건"
)


def has_deictic(query: str) -> bool:
    return bool(_DEICTIC_RE.search(query))


def filtered_queries(values: Any, blocked_terms: list[str]) -> list[str]:
    if not isinstance(values, list):
        return []
    out = []
    for value in values:
        query = clean(str(value))
        if not query or has_deictic(query):     # 지시어로 대상을 대신한 질문 제외
            continue
        if not any(contains_term(query, term) for term in blocked_terms):
            out.append(query)
    return out


def direct_queries(values: Any, term: str) -> list[str]:
    variants = term_variants(term)
    return [
        query
        for query in filtered_queries(values, [])
        if any(contains_term(query, variant) for variant in variants)
    ]


def query_groups(data: dict[str, Any], term: str) -> tuple[list[str], list[str]]:
    """한쪽이 비어도 나머지는 살린다.

    이전에는 direct 와 user_intent 중 하나만 비어도 그 용어 전체를 버렸다. 그런데
    복합·괄호 표제어는 direct 가 잘 만들어지지 않아서, 쓸 만한 user_intent 까지 함께
    폐기되고 그 passage 는 학습 데이터에서 통째로 빠졌다(기존 CSV 도 실제로는 2,420개 중
    1,254개가 user_intent 만 갖고 있다). 둘 다 비었을 때만 실패로 본다.

    user_intent 차단 목록에는 표제어 전체와 괄호를 벗긴 형태만 넣는다. 분절 조각까지
    막으면 '습관성 유산, 불임 및 인공수정' 에서 '불임' 을 쓸 수 없게 되어 과하다.
    """
    direct = direct_queries(data.get("direct"), term)
    user_intent = filtered_queries(data.get("user_intent"), [term, base_term(term)])
    if not direct and not user_intent:
        raise ValueError("no usable queries: direct=0 user_intent=0")
    return direct, user_intent


def write_failed_log(output_csv: Path, failed_terms: list[str]) -> Path:
    """실패 목록을 즉시 남긴다.

    이전에는 성공 CSV 를 쓴 뒤에야 기록해서, 전량 실패하면(= 진단이 가장 필요할 때)
    아무 기록도 남지 않았다.
    """
    path = output_csv.with_suffix(output_csv.suffix + ".failed.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(failed_terms), encoding="utf-8")
    return path


def load_existing(path: Path) -> tuple[set[str], set[tuple[str, str]], dict[str, int]]:
    """이어하기용. 이미 만들어진 출력 CSV 에서 진행 상황을 복원한다.

    반환: (완료된 positive_id, 이미 쓴 (positive_id, query) 쌍, positive_id 별 query_id 일련번호)
    파일이 없으면 빈 상태를 돌려준다.
    """
    done: set[str] = set()
    seen: set[tuple[str, str]] = set()
    counts: dict[str, int] = {}
    if not path.exists():
        return done, seen, counts
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pid = (row.get("positive_id") or "").strip()
            if not pid:
                continue
            done.add(pid)
            seen.add((pid, (row.get("query") or "").strip()))
            counts[pid] = counts.get(pid, 0) + 1
    return done, seen, counts


class RowWriter:
    """생성 즉시 append 로 흘려 쓴다.

    전량을 메모리에 모았다가 마지막에 한 번 쓰면, 중간에 끊겼을 때(인증 만료, OOM,
    세션 종료) 그때까지의 결과가 전부 사라진다. 용어 하나가 끝날 때마다 flush 한다.
    새 파일은 utf-8-sig(BOM), 이어쓸 때는 utf-8 로 연다 — append 에 utf-8-sig 를 쓰면
    파일 중간에 BOM 이 끼어 그 행이 깨진다.
    """

    def __init__(self, path: Path, counts: dict[str, int]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not path.exists()
        self._f = path.open("a", encoding="utf-8-sig" if is_new else "utf-8", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=FIELDNAMES)
        if is_new:
            self._w.writeheader()
        self.counts = counts
        self.written = 0

    def write(self, row: dict[str, str]) -> None:
        pid = row["positive_id"]
        self.counts[pid] = self.counts.get(pid, 0) + 1
        row["query_id"] = f"Q_{pid}_{self.counts[pid]}"
        self._w.writerow({k: row.get(k, "") for k in FIELDNAMES})
        self.written += 1

    def flush(self) -> None:
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def main() -> None:
    # nohup 등으로 stdout 이 파일로 가면 블록 버퍼링(약 8KB)이 걸려 로그가 한참 안 보인다.
    # 장시간 배치라 진행 상황이 바로 보여야 하므로 줄 단위 버퍼링으로 바꾼다.
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--api-key-env", default="AWS_BEARER_TOKEN_BEDROCK")
    parser.add_argument(
        "--auth", choices=("auto", "api-key", "role"), default="auto",
        help="auto: API 키가 있으면 키, 없으면 역할(기본). api-key: 키 강제(없으면 실패). "
             "role: 셸의 키를 무시하고 역할 강제",
    )
    parser.add_argument(
        "--abort-after", type=int, default=5,
        help="연속 실패가 이 횟수에 도달하면 즉시 중단(0=끄기). 인증 오류로 전량 헛돌기 방지",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="이어하기 대신 기존 출력 CSV 를 지우고 처음부터 생성",
    )
    parser.add_argument("--matrix-txt", type=Path)
    parser.add_argument("--min-score", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument(
        "--temperature", type=float, default=-1.0,
        help="음수면 전달 안 함(모델 기본값). Sonnet 4.5 등 최신 모델은 temperature 미지원이라 기본 -1. "
             "구형 모델에서 다양성을 높이려면 0.9 등 양수 지정",
    )
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()

    # 인증 경로를 고르고, 어느 쪽을 썼는지 반드시 출력한다.
    # Bedrock API 키는 '발급 리전 전용'이라, 다른 리전에서 쓰면 키가 멀쩡해도
    #   "Authentication failed: Please make sure your API Key is valid."
    # 가 뜬다. 키 만료로 오해하기 쉬우니 리전을 함께 찍어 둔다.
    # 반면 역할 자격증명에 Bedrock 권한이 없으면 메시지가 달라진다("no identity-based policy").
    api_key = (os.environ.get(args.api_key_env) or os.environ.get("BEDROCK_API_KEY") or "").strip()
    if args.auth == "api-key" and not api_key:
        raise SystemExit(f"--auth api-key 인데 {args.api_key_env} 가 비어 있습니다.")
    if args.auth != "role" and api_key:
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = api_key      # 공백·개행 제거본으로 재설정
        print(f"인증: API 키 ({args.api_key_env}, {len(api_key)}자) | region={args.region}")
    else:
        dropped = [k for k in ("AWS_BEARER_TOKEN_BEDROCK", "BEDROCK_API_KEY") if os.environ.pop(k, None)]
        print("인증: 역할 자격증명"
              + (f" (--auth role 이라 {', '.join(dropped)} 무시)" if dropped else "")
              + f" | region={args.region}")

    if args.overwrite and args.output_csv.exists():
        args.output_csv.unlink()
        print(f"--overwrite: 기존 {args.output_csv} 삭제")

    all_rows = read_csv(args.input_csv)
    done_ids, seen, counts = load_existing(args.output_csv)
    rows = [r for r in all_rows if r["id"] not in done_ids]
    if done_ids:
        print(f"이어하기: 완료 {len(done_ids):,}개 건너뜀 → 남은 {len(rows):,}개 "
              f"(기존 행 {sum(counts.values()):,})")
    if args.limit:
        rows = rows[: args.limit]          # 남은 것 기준으로 자른다
    if not rows:
        raise SystemExit("처리할 용어가 없습니다 (모두 완료됨).")
    matrix = read_matrix(args.matrix_txt, args.min_score) if args.matrix_txt else {}

    import boto3

    client = boto3.client("bedrock-runtime", region_name=args.region)
    writer = RowWriter(args.output_csv, counts)
    failed_terms: list[str] = []
    partial_direct: list[str] = []
    partial_intent: list[str] = []
    consecutive_failures = 0
    multi_rows = 0

    for index, row in enumerate(rows, start=1):
        multi_positive_ids = [row["id"]]
        multi_positive_ids.extend(doc_id for doc_id in matrix.get(row["id"], []) if doc_id not in multi_positive_ids)

        accepted_queries: tuple[list[str], list[str]] | None = None
        for attempt in range(args.retries + 1):
            try:
                data = call_bedrock(client, args.model_id, prompt_for(row), args.temperature)
                accepted_queries = query_groups(data, row["term"])
                break
            except Exception as exc:
                if attempt >= args.retries:
                    print(f"skip id={row['id']} term={row['term']} error={exc}")
                else:
                    time.sleep(1 + attempt)
        if not accepted_queries:
            failed_terms.append(row["id"])
            consecutive_failures += 1
            if args.abort_after and consecutive_failures >= args.abort_after:
                writer.flush(); writer.close()
                log = write_failed_log(args.output_csv, failed_terms)
                raise SystemExit(
                    f"연속 {consecutive_failures}건 실패로 중단합니다 "
                    f"(처리 {index}/{len(rows)}, 저장된 행 {writer.written:,}). "
                    f"같은 명령을 다시 실행하면 이어서 진행합니다. 실패 목록: {log}"
                )
            continue
        consecutive_failures = 0

        direct, user_intent = accepted_queries
        if not direct:
            partial_direct.append(row["id"])        # user_intent 만 확보 (예전엔 통째로 버려지던 경우)
        if not user_intent:
            partial_intent.append(row["id"])
        for query_type, queries in (("direct", direct), ("user_intent", user_intent)):
            for query in queries:
                new_row = make_row(row, query, query_type, multi_positive_ids)
                key = (new_row["positive_id"], new_row["query"])
                if key in seen:            # 이어하기 시 같은 쿼리를 두 번 쓰지 않는다
                    continue
                seen.add(key)
                writer.write(new_row)
                if "|" in new_row["multi_positive_ids"]:
                    multi_rows += 1
        writer.flush()                     # 용어 하나 끝날 때마다 디스크에 반영

        if index % 20 == 0:
            print(f"processed={index}/{len(rows)} rows={writer.written} failed={len(failed_terms)}")
        time.sleep(args.sleep)

    writer.close()
    failed_path = write_failed_log(args.output_csv, failed_terms)
    if writer.written == 0:
        raise SystemExit(f"no rows generated (실패 {len(failed_terms)}건, 목록: {failed_path})")
    print(
        f"done input_terms={len(rows)} output_rows={writer.written} "
        f"multi_rows={multi_rows} failed_terms={len(failed_terms)} "
        f"direct_only_missing={len(partial_direct)} intent_only_missing={len(partial_intent)} "
        f"output={args.output_csv} failed_log={failed_path}"
    )


if __name__ == "__main__":
    main()
