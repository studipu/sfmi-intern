# 보험 약관 Retrieval 실험 데모

단일 약관(`KR1335P_0_20260606_file1`)에 대해 **서로 다른 데이터셋으로 학습한 임베딩 모델 두 개**의 검색 근거와 고정 Bedrock LLM 답변을 A/B로 비교합니다. 색인 단위·검색 방식·Parent·Reference 확장은 A/B 공통으로 두어 모델 효과만 분리합니다.

## 1. 설치

```bash
pip install -r demo/requirements.txt
```

## 2. 임베딩 모델 경로 설정

`demo/config.py`에 비교할 모델 두 개를 등록합니다. 키는 색인 파일명(`embeddings_<키>_<단위>.npy`)에 쓰이므로 영숫자·하이픈만 씁니다.

```python
EMBEDDING_MODELS = {
    "merged-single": ".../bge_m3_merged_single/final",
    "merged-v58": ".../bge-m3-merged-v58/final",
}
```

세 개 이상 등록해도 되며, UI의 A/B 선택기에 모두 나타납니다. Bedrock 모델 ID와 리전도 같은 파일에서 바꿀 수 있습니다.

## 3. 색인 생성

```bash
python demo/build_index.py --check
python demo/build_index.py --batch-size 16
```

원본 청크, 계층 트리는 읽기만 하며 결과는 모두 `demo/artifacts/`에 저장합니다.

## 4. 실행

```bash
streamlit run demo/app.py
```

## 실험 축

- **A/B 축: 임베딩 모델** — `EMBEDDING_MODELS`에 등록한 모델 중 두 개를 골라 비교
- 색인 단위: `child`(원본 항/청크), `article`(조), `multi`(항+조)
- 검색: Dense, BM25, Hybrid RRF
- 구조 확장: Parent 조항, 명시적으로 언급된 같은 특약 내 참조 조항
- Reranker: `사용 안 함` / `BAAI/bge-reranker-v2-m3`(원본) / `bge-reranker-merged`(파인튜닝) — `RERANKER_MODELS`에서 추가·교체

리랭커 점수는 모델마다 스케일이 다릅니다(원본은 양수, merged는 음수 로짓). 같은 질문 안에서의 **순서만** 의미가 있고, 리랭커끼리 절댓값을 비교하면 안 됩니다.

모델 비교는 `Dense`로 해야 합니다. `Sparse (BM25)`는 임베딩을 쓰지 않아 두 모델의 결과가 같고, `Hybrid (RRF)`는 절반만 반영됩니다.

`policy.db`(레코드 메타)는 모델과 무관해 한 벌만 만들고, 벡터만 모델별로 `embeddings_<키>_<단위>.npy`에 나뉩니다.

Bedrock 답변은 동일 모델·prompt·temperature=0으로 호출하고 `artifacts/answer_cache.json`에 캐시합니다. A/B 정성 평가는 `artifacts/evaluations.jsonl`에 저장됩니다.
