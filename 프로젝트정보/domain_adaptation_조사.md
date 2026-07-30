# 임베딩 Domain Adaptation 사례 조사
### 보험 특화 한국어 임베딩 모델(bge-m3) 설계를 위한 레퍼런스

> 결론 먼저: **도메인 적응은 "인-도메인 검색 성능"을 확실히 올리지만, 일반/평균 벤치마크에서는 거의 안 오르거나 소폭 하락**한다. 우리와 가장 결이 비슷한 한국어·규제산업 사례에서 **MAP@10이 0.39 → 0.71(약 2배)** 까지 오른 케이스가 있고, 성패는 하나같이 **query-positive-negative 데이터를 어떻게 만드느냐(합성 쿼리 + hard negative)** 에 달려 있었다. 이는 기획서에서 짚은 핵심과 정확히 일치한다.

---

## 1. 우리와 가장 직접적으로 유사한 사례 (한국어 + bge-m3 + 규제/금융 도메인)

이 섹션이 실질적으로 가장 중요하다. 언어(한국어), 베이스 모델(bge-m3), 도메인 성격(규제 문서)이 모두 겹친다.

**① SecMulti-RAG — 한국어 자동차산업 규제 문서 (가장 강력한 근거)**
bge-m3를 인-도메인 QA + 키워드–리포트 쌍으로 파인튜닝했더니 리트리버 성능이 대폭 상승:
- MAP@1: 0.2855 → **0.5965**
- MAP@5: 0.3793 → **0.7027**
- MAP@10: 0.3925 → **0.7099** (약 **+80%**)
- 학습: 10 epochs, 4×A6000
- 시사점: **한국어 규제산업 문서에서 bge-m3 도메인 적응 시 MAP가 거의 2배**가 현실적 목표치가 될 수 있다.
- 출처: https://arxiv.org/abs/2504.13425

**② dragonkue/BGE-m3-ko — 한국어 금융 도메인 (트레이드오프를 명확히 보여줌)**
AutoRAG 한국어 금융 벤치마크에서 base bge-m3 대비:
- Top-1 (Recall=Precision=NDCG): 0.6578 → **0.7456** (+0.088)
- Top-3 Recall: 0.8508 → 0.9035 / Top-10 Recall: 0.9386 → 0.9736
- **단, 일반 도메인(MIRACL-ko 위키)에서는 NDCG@10이 오히려 약 0.02 하락.**
- → "인-도메인 상승 / 오픈도메인 소폭 하락"이라는 도메인 특화의 전형적 트레이드오프를 실측으로 보여줌.
- 출처(HF 모델카드, 자체 측정): https://huggingface.co/dragonkue/BGE-m3-ko

**③ dragonkue/bge-reranker-v2-m3-ko — 리랭커가 더 큰 레버리지**
같은 금융 벤치마크에서 base bge-reranker-v2-m3 대비:
- Top-1 Recall: 0.8772 → **0.9123**
- 리랭킹 최종(0.9123)이 bi-encoder 단독(0.7456)보다 훨씬 높음 → **"검색 → 리랭킹" 2단계 파이프라인이 단일 임베딩보다 고레버리지**.
- 출처: https://huggingface.co/dragonkue/bge-reranker-v2-m3-ko

**④ KURE-v1 (고려대) — 평균 벤치마크에서는 이득이 작다는 반례**
8개 혼합 도메인 한국어 데이터 평균에서 base bge-m3 대비 NDCG@10 0.6872 → 0.6947 (+0.0075)로 **미미**. 큰 이득은 도메인이 집중될 때만 나온다는 점을 재확인.
- 학습: CachedGISTEmbedLoss, 한국어 query–doc–hardneg(5개) 200만 쌍, batch 4096, 1 epoch.
- 출처: https://huggingface.co/nlpai-lab/KURE-v1 · https://github.com/nlpai-lab/KURE

**⑤ TWICE / KorFinMTEB — 번역 데이터의 함정 (평가 설계 경고)**
GPT-4o로 번역한 금융 벤치마크와 네이티브 한국어 금융 벤치마크를 비교했더니, 여러 모델이 네이티브에서 0.14~0.20점 하락. **번역으로 만든 평가셋은 한국어 도메인 성능을 과대평가**한다 → 우리 평가셋은 반드시 네이티브 한국어 보험 데이터로 구축해야 함.
- 출처(arXiv, ICLR 2025): https://arxiv.org/html/2502.07131v1

---

## 2. 금융·법률 도메인 (영어권, 성능 개선폭이 큰 사례들)

**voyage-finance-2** — 금융 11개 리트리벌셋 평균 NDCG@10 **0.831** vs 최고 범용모델(OpenAI v3-large) 0.762 (약 +7%). 숫자·표 중심 셋에서 격차 큼(ConvFinQA 0.820 vs 0.550).
출처: https://blog.voyageai.com/2024/06/03/domain-specific-embeddings-finance-edition-voyage-finance-2/

**BAM (mE5 파인튜닝, EMNLP 2024)** — 금융 1,430만 query–passage 쌍 + InfoNCE + hard negative로 학습. **Recall@1 62.8% vs 최고 범용(OpenAI) 39.2%** (+23.6%p, 상대 +60%).
출처: https://arxiv.org/abs/2411.07142

**voyage-law-2** — 법률 8개셋 평균 NDCG@10 **65.39** vs OpenAI 59.22 vs **BGE-large 39.22**. 비영어 법률 데이터에서 범용 BGE는 붕괴(GerDaLIR 3.96). → 특화의 가치가 가장 큰 영역.
출처: https://blog.voyageai.com/2024/04/15/domain-specific-embeddings-and-retrieval-legal-edition-voyage-law-2/

**⚠ Fin-E5 (FinMTEB, EMNLP 2025) — 반대 경고 신호**
강력한 범용 베이스(e5-mistral-7b) 대비 retrieval-specific 이득은 +5% 수준에 그쳤고, 오히려 최상위 범용모델(voyage-3-large)에 밀림. → **"도메인 특화면 검색에서 무조건 이긴다"는 보장은 없다.** 베이스가 이미 강하면 이득이 작아진다.
출처: https://arxiv.org/html/2502.10990v1

**⚠ FinBERT는 좋은 리트리버가 아니다** — FinMTEB retrieval에서 0.11로 매우 낮음. **MLM식 도메인 사전학습(FinBERT)만으로는 검색 임베딩이 안 좋아진다. contrastive 파인튜닝이 관건.** (우리가 MLM 대신 contrastive/합성쿼리 경로를 택해야 하는 근거)
출처: https://arxiv.org/html/2502.10990v1

---

## 3. 의료·특허·과학 도메인 (기법 다양성 참고)

- **MedCPT (의료)**: PubMed 검색로그 **2.55억 query–click 쌍**으로 contrastive 사전학습한 retriever+reranker. BEIR 바이오의료 5셋 평균 nDCG@10 0.510 vs BM25 0.454. 175B OpenAI 모델보다 작으면서도 앞섬. 출처: https://arxiv.org/abs/2307.00589
- **BMRetriever (의료)**: 2단계(도메인 contrastive 사전학습 → 라벨+**LLM 합성 쿼리** + hard negative instruction 튜닝). 410M이 최대 11.7배 큰 모델을 능가. 출처: https://www.cs.emory.edu/~jyang71/files/bmretriever.pdf
- **PaECTER (특허)**: BERT-for-Patents를 **심사관 인용 트리플렛**으로 파인튜닝. MAP 66.91 vs BM25 51.84, MRR@10 88.03 vs 76.61. 출처: https://arxiv.org/abs/2402.19411
- **SciNCL (과학)**: 인용그래프 이웃 기반 contrastive. SciDocs 평균 81.8 vs SPECTER 80.0. 출처: https://aclanthology.org/2022.emnlp-main.802.pdf

공통점: **인용/클릭로그 같은 도메인 고유의 (query, positive) 신호 + hard negative**가 지배적 학습 신호.

---

## 4. 라벨 없는 상황(문서만 존재)의 도메인 적응 기법 — 우리 상황에 직결

보험 약관/용어집은 있지만 라벨된 (질문–정답문서) 쌍은 없다. 이 경우 검증된 레시피들:

**GPL (Generative Pseudo Labeling) — 가장 직접적 레시피 (NAACL 2022)**
① T5로 청크마다 합성 쿼리 생성 → ② 기존 dense retriever로 hard negative 마이닝 → ③ cross-encoder가 margin score로 pseudo-label → ④ bi-encoder를 MarginMSE로 distillation.
- **강한 zero-shot dense retriever 대비 최대 +9.3 nDCG@10**, 라벨 불필요.
- **TSDAE로 타깃 코퍼스 사전학습을 먼저 하면 추가 +1.4 nDCG@10.**
- 우리 기획서의 임베딩 학습전략(합성쿼리 → pos-neg 구축)과 리랭커 전략(teacher score → KD)을 **하나로 통합한 형태**라 참고가치 높음.
- 출처: https://arxiv.org/abs/2112.07577 · https://github.com/UKPLab/gpl

**Promptagator (ICLR 2023)** — LLM few-shot(2~8개 예시)로 태스크별 쿼리 생성. BEIR 11셋 평균 47.8 nDCG@10로 ColBERTv2(46.2) 상회. 같은 합성데이터로 리랭커까지 붙이면 +5.0. 출처: https://arxiv.org/abs/2209.11755

**InPars / InPars-v2** — LLM로 문서당 쿼리 생성 후 reranker 점수로 필터링. v2가 발표 시점 BEIR 평균 SOTA. 출처: https://arxiv.org/abs/2301.01820

**Contriever / TSDAE** — 라벨 없는 코퍼스로 사전학습해 파인튜닝 출발점으로 사용. TSDAE는 GPL이 테스트한 6개 사전학습법 중 최고. 출처: https://arxiv.org/abs/2112.09118 · https://arxiv.org/abs/2104.06979

**MarginMSE distillation** — cross-encoder(teacher)의 margin을 bi-encoder(student)가 회귀. GPL 마지막 단계이자, 우리 리랭커 KD 전략의 표준 메커니즘.

---

## 5. 보험 도메인 특화 자료 (평가셋 후보)

- **InsuranceQA** (Feng 2015): 정통 보험 QA/검색 벤치마크. 16,889 QA쌍, 500개 후보 중 정답 선택, P@1로 평가. 출처: https://paperswithcode.com/dataset/insuranceqa
- **InsQABench** (2025, 중국어): **보험 약관 PDF를 파싱→문단화→QA 생성→후보 5~7개(정답1+distractor, 코사인 과유사 제외)**. 우리 "보험 약관 RAG" 설정과 거의 동일한 데이터 구성. 출처: https://arxiv.org/html/2501.10943
- **Quebec 자동차보험 RAG** (2024): 보험 RAG end-to-end 사례. 전문가 시험점수 27.4%→51.7%. **단, 최적 구성에서도 답변의 5~13%에 허위 진술 잔존** — 규제 도메인의 리스크 경고. 출처: https://arxiv.org/html/2410.09623v1

---

## 6. bge-m3 베이스라인 스펙 (설계 참고)

- XLM-RoBERTa 기반 단일 인코더로 **Dense(1024d) + Sparse(lexical) + ColBERT(multi-vector)** 3종 표현 동시 산출, **최대 8192 토큰**(긴 약관 조항에 유리), 100+ 언어, 568M.
- MIRACL nDCG@10: dense-only 67.8 / 3종 결합 70.0. 자체 self-knowledge distillation으로 학습.
- 한국어 MTEB 상위권·MIT 라이선스로 한국어 RAG 1순위로 흔히 채택.
- FlagEmbedding 파인튜닝 레시피: `hn_mine.py`로 top 2~200에서 ~15개 hard negative 샘플 → `encoder_only.m3` 통합 파인튜닝(self-distillation step 500~, lr 5e-6, temp 0.05, cls pooling).
- 출처: https://huggingface.co/BAAI/bge-m3 · https://arxiv.org/abs/2402.03216 · https://huggingface.co/BAAI/bge-reranker-v2-m3

---

## 7. 우리 프로젝트 설계에 대한 시사점

1. **기대 성능 목표**: 유사한 한국어 규제산업 사례(SecMulti-RAG)에서 MAP가 약 2배 올랐다. 인-도메인 보험 검색에서 base bge-m3 대비 **Recall@K/NDCG@K 두 자릿수 % 개선**은 현실적 목표. 단, 오픈도메인 성능은 소폭 하락을 각오.
2. **MLM 도메인 사전학습(FinBERT식)은 피하고**, 합성쿼리 + hard negative 기반 **contrastive 파인튜닝**으로 간다 — 검색 임베딩에서 검증된 경로.
3. **라벨이 없으므로 GPL/Promptagator 계열이 핵심 레시피**: 약관·용어집 청킹 → LLM 합성 쿼리 → hard negative 마이닝 → (임베딩) contrastive FT / (리랭커) cross-encoder margin KD. 기획서의 두 전략과 정확히 일치한다.
4. **리랭커가 고레버리지**: 한국어 금융에서 리랭킹이 bi-encoder 단독보다 Top-1 Recall을 크게 끌어올림 → "검색 top-100 → 리랭킹" 파이프라인 우선.
5. **평가셋은 네이티브 한국어 보험 데이터로 자체 구축**(번역 금지). InsQABench의 약관→QA 구성 방식을 벤치마킹. 정성평가 병행(규제 도메인 허위 진술 리스크).
6. **줄임말(마헬파/암특치) 처리**를 정량화한 선행 연구는 공개 자료상 없음 → 이 부분이 우리 과제의 **차별화 지점이자 미개척 영역**. 합성쿼리 생성 시 줄임말↔정식명칭 쌍을 positive로 명시 주입하는 전략을 자체 설계·검증해야 함.

---

### 출처 신뢰도 표기
- **논문/공식 문서(신뢰 높음)**: voyage 블로그, arXiv 논문들, BGE 공식 문서, MIRACL/BEIR 수치.
- **HF 모델카드 자체측정(실측이나 저자 자체, 소규모셋)**: dragonkue/BGE-m3-ko, KURE-v1, bge-reranker-v2-m3-ko.
- **벤더 마케팅(방향성 참고)**: Upstage, 보험 RAG 도입 블로그.
