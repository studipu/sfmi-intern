# 보험 임베딩 다중관련도(graded) 평가 파이프라인

보험은 **유사 용어가 많아 한 쿼리에 여러 문서가 정답**인 게 정상이다. 그래서
단일정답 지표(Recall@1, MRR)로 헤드라인을 잡으면 평가가 왜곡된다.
**등급(3/2/1/0) qrels + NDCG@K(graded)** 를 주력으로 평가한다.

## 왜 NDCG@K(graded)가 주력이고 Recall@1을 헤드라인으로 쓰면 안 되나
- 한 쿼리에 정답급 문서가 여러 개(예: `장해`↔`후유장해`↔`후유장해보험금`)면, Recall@1은
  "1등이 그 중 하나"인지만 봐서 **다른 정답을 오답 취급**하고 순위 품질도 못 본다.
- NDCG@K는 **등급(3=정확·2=사실상정답·1=부분관련)과 순위**를 함께 반영 → 다중정답에 정합.
- MAP·Recall@K는 보조, `recip_rank`(MRR)·P@1은 참고용. **엄격판(`*_rel2`)** 은 등급≥2만 정답으로
  본 이진 재계산(가장 정확한 용어만 맞혔는지).

## 파이프라인
```
train_triplets.csv
  │  build_qrels.py : 코퍼스·쿼리 구성 → 후보(dense∪BM25) → CE 채점 → 등급(3/2/1/0)
  ▼
qrels.txt + corpus.jsonl + query_meta.jsonl + qrels_report.json
  │  evaluate.py : 모델별 run(faiss) → pytrec_eval(NDCG@K graded + rel2 엄격) → qtype/category 분해·모델비교
  │  diagnostics.py : 혼동쌍 판별 정확도 + triplet accuracy
  ▼
eval_report.md / eval_metrics.json / diagnostics.json
```

## 등급 기준 (3/2/1/0)
| 등급 | 조건 |
|---|---|
| **3** | 정확히 그 정답 문서(`doc_id == positive_id`) |
| **2** | CE(리랭커) ≥ `t_high`(0.7) → 사실상 정답 |
| **1** | `t_mid`(0.4) ≤ CE < t_high → 부분 관련 |
| **0** | CE < t_mid |
- **전체 후보를 cross-encoder로 채점해 점수 구간에 따라 2/1/0** 을 부여한다(메타데이터가 등급을 강제하지 않음). 등급 1·2 경계를 리랭커 점수가 일관되게 결정.
- (선택) `same_term_floor`>0 이면 같은 term 문서에 최소 등급을 보장(FN-safety). **기본 0 = 순수 CE.**

## 설치
```bash
pip install -r eval_graded/requirements.txt
```

## 사용
```bash
# 0) 모델 없이 파이프라인 검증
python eval_graded/test_smoke.py        # 또는 pytest eval_graded/test_smoke.py

# 1) qrels 생성 (GPU 권장: bge-m3 + reranker)
python eval_graded/build_qrels.py --config eval_graded/config.yaml

# 2) 평가·비교 (base vs 파인튜닝 나란히)
python eval_graded/evaluate.py --config eval_graded/config.yaml \
    --models BAAI/bge-m3 bge-m3-insurance/final

# 3) 진단 (혼동쌍·triplet)
python eval_graded/diagnostics.py --models BAAI/bge-m3 bge-m3-insurance/final \
    --confusion-pairs eval_graded/confusion.example.jsonl
```

## 산출물
| 파일 | 내용 |
|---|---|
| `qrels.txt` | TREC 4열 `query_id 0 doc_id grade` |
| `corpus.jsonl` / `query_meta.jsonl` | 문서(id·text·term·category) / 쿼리 메타 |
| `qrels_report.json` | 등급 분포·쿼리당 정답 수·**negative 오염도** |
| `run_<model>.trec` | 모델별 TREC run |
| `eval_report.md` / `eval_metrics.json` | 전체+qtype+category 분해, 모델 비교 |
| `diagnostics.json` | 혼동쌍 판별 정확도, triplet accuracy |

## negative 오염도 리포트
`qrels_report.json`의 `negative_contamination(>=2)` = **원본 TF-IDF negative가 사실은 등급≥2
관련 문서였던 비율**. 높으면 기존 negative에 false negative가 많았다는 뜻 → 하드네거티브
재마이닝(`hardneg/`)의 필요성을 정량 확인.

## 지표 요약
- **주력**: `ndcg_cut_5`, `ndcg_cut_10` (graded)
- **보조**: `map`, `recall_10/20/50`, `recip_rank`(MRR), `P_1/P_5`
- **엄격판**: 위 이진지표의 `*_rel2` (등급≥2만 정답)
- **분해**: 전체 / `qtype`(definition·situational·keyword) / `category`
- **진단**: 혼동쌍 `sim(q,correct)>sim(q,confusable)` 비율, triplet `sim(q,pos)>sim(q,neg)` 비율

## 버전 안전성 / 주의
- `pytrec_eval`은 graded NDCG를 등급값 그대로 사용하고, `relevance_level=2`로 이진지표를
  엄격 재계산한다(NDCG는 등급 그대로). 실제 API만 사용.
- heavy 라이브러리는 지연 임포트 → `--dry-run` 은 어휘 프록시로 모델 없이 로직 검증.
  (dry-run은 CE가 약해 등급 1은 잘 안 나옴 — 실모델에서 채워짐.)
- 재현성 seed 고정, 후보 풀만 CE 채점(전체 코퍼스 채점 금지)로 효율화.
