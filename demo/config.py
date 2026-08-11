from pathlib import Path


DEMO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DEMO_DIR.parent
ARTIFACT_DIR = DEMO_DIR / "artifacts"

POLICY_DIR = DEMO_DIR / "policy" / "KR1335P_0_20260606_file1"
CHUNKS_PATH = POLICY_DIR / "insurance_chunks_v5.json"
TREE_PATH = POLICY_DIR / "insurance_document_tree_v5.json"

# A/B로 비교할 임베딩 모델. 키는 색인 파일명에 쓰이므로 영숫자·하이픈만 씁니다.
# 모델 디렉터리는 용량 때문에 .gitignore 대상이라 각자 내려받아 두어야 합니다.
EMBEDDING_MODELS = {
    "merged-single": str(PROJECT_ROOT / "bge_m3_merged_single" / "final"),
    "merged-v58": str(PROJECT_ROOT / "bge-m3-merged-v58" / "final"),
}

# 기존 Bedrock 사용 환경을 기준으로 둔 기본값입니다.
AWS_REGION = "ap-northeast-2"
BEDROCK_MODEL_ID = "global.anthropic.claude-sonnet-4-5-20250929-v1:0"

# 리랭커 선택지. 키는 UI 표시와 평가 로그에 쓰입니다.
RERANKER_MODELS = {
    "bge-reranker-v2-m3 (원본)": "BAAI/bge-reranker-v2-m3",
    "merged (파인튜닝)": str(PROJECT_ROOT / "bge-reranker-merged" / "final"),
}
EMBED_MAX_LENGTH = 256
RERANK_MAX_LENGTH = 512
# ponytail: Bedrock 입력 토큰을 사전 계산하지 않고 문자 예산으로 통제한다. 엄밀한 토큰 비교가 필요하면 generator tokenizer 기준으로 교체한다.
MAX_CONTEXT_CHARS = 12_000
MAX_ANSWER_TOKENS = 1_000
