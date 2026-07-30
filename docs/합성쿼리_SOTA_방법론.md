# 합성쿼리로 임베딩 학습하기 — 최신 SOTA 방법론 정리 (2024~2026)

> 합성쿼리 기반 임베딩 학습은 크게 두 계보로 나뉜다.
> **(A) LLM 전량 합성 계보** — 라벨/코퍼스 없이 LLM으로 (query, positive, hard-negative)를 통째로 생성해 범용 SOTA 임베딩을 만드는 방식(E5-mistral → Gecko → Gemini/Qwen3).
> **(B) 문서-only 도메인 적응 계보** — 우리처럼 **도메인 문서는 있으나 라벨이 없는** 상황에서, 문서로부터 쿼리를 합성해 파인튜닝하는 방식(GPL → R-GPL, Promptagator, InPars+, DUQGen, RAGen).
> **우리 프로젝트(보험 약관·용어집 보유, 라벨 없음)에는 (B)가 정답**이고, (A)의 핵심 테크닉(LLM relabeling, 페르소나 생성, task 다양화)을 흡수하는 게 최신 트렌드다.

---

## Part A. LLM 전량 합성으로 범용 SOTA 임베딩 만들기

### A-1. E5-mistral — 합성 데이터 임베딩의 출발점 (Microsoft, 2024)
**논문**: Wang et al., *Improving Text Embeddings with Large Language Models*, ACL 2024 — https://arxiv.org/abs/2401.00368

핵심 방법론:
- **task 분류 체계(taxonomy)** 를 먼저 정의(비대칭 short-long, long-short, 대칭 STS 등).
- **2단계 프롬프팅**: ① brainstorm 프롬프트로 다양한 task 설명을 대량 생성 → ② generation 프롬프트로 각 task에 대해 (query, positive, hard-negative) 트리플을 생성. 쿼리 길이·난이도·명확성·언어를 속성으로 제어.
- GPT-4/3.5로 ~50만 예시·93개 언어 생성 → Mistral-7B를 **InfoNCE**로 파인튜닝(LoRA).
- 결과: MTEB 평균 ~66.6, 당시 SOTA. **라벨 없이 합성만으로도 경쟁력** 입증.

### A-2. Gecko — "LLM relabeling"의 등장 (Google DeepMind, 2024)
**논문**: Lee et al., *Gecko: Versatile Text Embeddings Distilled from LLMs* — https://arxiv.org/abs/2403.20327

핵심 방법론(가장 중요한 혁신):
- ① 웹 패시지에서 LLM이 **다양한 task 설명 + 그 패시지가 답이 될 query**를 생성.
- ② **LLM relabeling(핵심)**: 생성한 query로 기존 임베딩이 후보를 검색 → **같은 LLM이 후보를 재평가**해 진짜 best positive(원래 seed 패시지가 아닐 수 있음)와 hard-negative를 재선정. "seed 문서가 최적 정답"이라는 가정을 교정.
- 결과: Gecko-768이 MTEB 66.31로, 7배 큰 모델과 경쟁.
- **시사점**: 합성 데이터의 품질은 "생성"보다 **"positive/negative를 다시 라벨링"** 하는 데서 크게 올라간다.

### A-3. Qwen3-Embedding — 페르소나 생성 + 유사도 필터 + 모델 병합 (Alibaba, 2025)
**논문**: *Qwen3 Embedding*, 2025 — https://arxiv.org/abs/2506.05176

핵심 방법론:
- Qwen3-32B로 ~1.5억 쌍의 다국어·멀티태스크 약지도 데이터 생성.
- **페르소나(역할) 부여 생성**: 각 문서에 가상의 사용자 역할을 배정해 실제 사용자가 던질 법한 쿼리를 시뮬레이션(쿼리 유형·길이·난이도·언어 제어).
- **다단계 학습**: ① 합성 쌍으로 대규모 대조 사전학습 → ② 코사인 유사도 >0.7로 걸러낸 ~1,200만 고품질 쌍으로 SFT → ③ **체크포인트 병합(model merging)** 으로 강건성 확보.
- 결과: 8B 모델이 MTEB Multilingual 70.58로 당시 1위(Gemini Embedding 상회).

### A-4. Gemini Embedding — FRet/SWIM-IR을 Gemini로 스케일업 (Google, 2025)
**논문**: Lee, Chen, Dua, Cer et al., *Gemini Embedding*, 2025 — https://arxiv.org/abs/2503.07891
- Gecko의 LLM relabeling을 Gemini로 확장(positive/hard-negative 재선정 + 합성 데이터 품질 필터링). MMTEB(250+ 언어)에서 SOTA.

> **A 계보의 교훈 3가지**: ① task/쿼리 유형을 **다양화**한다, ② 생성 후 **LLM으로 positive·negative를 재라벨링**한다, ③ **유사도/관련도로 필터링**한다. 이 세 가지가 우리 (B) 파이프라인에 그대로 이식된다.

---

## Part B. 문서-only 도메인 적응 — 우리 프로젝트에 직결되는 계보

### B-1. GPL — 표준 레시피 (NAACL 2022)
**논문**: Wang et al., *GPL: Generative Pseudo Labeling* — https://arxiv.org/abs/2112.07577

파이프라인:
1. **쿼리 생성**: T5가 각 도메인 패시지에서 합성 쿼리 생성 → (query, positive) 쌍.
2. **hard-negative 마이닝**: 기존 dense retriever로 각 쿼리의 hard-negative 확보.
3. **pseudo-labeling**: cross-encoder가 (q,pos)·(q,neg) 점수 → margin δ 계산.
4. **distillation**: bi-encoder(student)를 **MarginMSE**로 δ에 맞춰 학습.
- 성능: 강한 zero-shot retriever 대비 6개 도메인 BEIR에서 **최대 +9.3 nDCG@10**. 문서-only 도메인 적응의 사실상 표준 베이스라인.

### B-2. R-GPL — GPL의 직접 후속, 현재 가장 최신 진화형 (2025)
**논문**: *Remining Hard Negatives for Generative Pseudo Labeled Domain Adaptation*, 2025 — https://arxiv.org/abs/2501.14434

핵심 변경(작지만 고가치):
- GPL은 hard-negative를 **비적응 모델로 한 번만** 마이닝. R-GPL은 **distillation 도중 주기적으로 negative 인덱스를 갱신** → 부분 적응된 모델이 더 도메인-관련성 높은(더 어려운) negative를 다시 발굴.
- 성능: **BEIR 13/14, LoTTE 9/12 데이터셋에서 GPL 대비 개선**.
- **우리에게**: "hard-negative 주기적 re-mining"은 저비용·고효율 업그레이드. 앞선 3대 레버 판단(‘hard negative + denoising’)과 정확히 맞물림.

### B-3. Promptagator — few-shot 생성 + 라운드트립 필터 (Google, ICLR 2023)
**논문**: Dai et al., *Promptagator* — https://arxiv.org/abs/2209.11755
- ① 2~8개 예시로 LLM few-shot 쿼리 생성 → ② **round-trip consistency 필터**(생성 쿼리로 검색했을 때 원문이 top-K에 다시 잡히는 것만 유지) → ③ dual-encoder 학습, ④ ++는 reranker 추가.
- 필터링이 BEIR 8/11에서 +2.5 nDCG@10. **round-trip 필터는 현재 거의 표준 관행**.

### B-4. InPars 계열 — reranker로 합성쿼리 필터 (최신: InPars+, 2025)
**논문**: InPars-v2 https://arxiv.org/abs/2301.01820 · **InPars+** (2025) https://arxiv.org/abs/2508.13930
- LLM로 문서당 쿼리 생성 → **강한 reranker(monoT5-3B) 점수로 상위만 선별**.
- InPars+(최신): ① 쿼리 생성 LLM을 **CPO(Contrastive Preference Optimization)** 로 파인튜닝, ② 정적 프롬프트를 **DSPy 최적화 CoT 프롬프트**로 교체 → **생성 품질을 올려 과도한 필터링 의존을 줄임**.
- 주의: InPars 산출물은 주로 **reranker**. bi-encoder는 별도 distillation 필요.

### B-5. DUQGen — 다양성 중심 쿼리 생성 (NAACL 2024)
**논문**: Chandradevan et al., *DUQGen* — https://arxiv.org/abs/2404.02489
- 코퍼스를 **클러스터링 → 클러스터 간 확률 샘플링**으로 다양한 seed 문서 선정 → few-shot 쿼리 생성 → 랭커 파인튜닝.
- 성능: BEIR **16/18에서 zero-shot 대비 +4%**.
- **우리에게**: 약관은 **near-duplicate 조항이 편중**되기 쉬워, 클러스터링 다양화가 합성쿼리 쏠림을 방지.

### B-6. RAGen — 문서-only 엔터프라이즈 RAG 특화 데이터 생성 (2025, 가장 우리와 유사)
**논문**: *RAGen: Domain-Specific Data Generation Framework for RAG Adaptation*, 2025 — https://arxiv.org/abs/2510.11217
- 시맨틱 청킹 → 계층적 개념 추출(청크→문서 수준) → **교차-청크 근거 조합** → **Bloom's Taxonomy 기반 다양한 질문 생성** → (Q, A, Context) 생성. 특히 **4종 컨텍스트 변형**: 완전지지/부분지지/무관/**오도(misleading distractor)** 를 만들어, InfoNCE 학습 시 무관 1 + 오도 1을 negative로 사용.
- 성능(사설 3개 도메인): BGE-large가 TradePolicy에서 R@1 0.196→0.389, R@10 0.621→0.890, MRR@10 0.315→0.559. bge-m3 포함 전반 개선.
- **우리에게 가장 이식성 높은 아이디어**: 랜덤 negative 대신 **교차-청크 질문 + 도메인 특화 "오도(distractor)" negative**를 생성. 보험의 near-duplicate 조항이 딱 이 오도 negative에 해당.

---

## Part C. 2025~2026 핵심 베스트프랙티스 & 경고

**C-1. (베스트프랙티스) 단순 대조학습보다 cross-encoder listwise distillation** — 그리고 쿼리 유형 다양화
**논문**: Tamber, Kazi, Lin (Waterloo), 2025 — https://arxiv.org/abs/2505.19274
- 강한 임베딩 모델을 합성쿼리로 **plain InfoNCE 파인튜닝하면 오히려 성능 하락**하는 경우多.
- **cross-encoder listwise distillation(teacher·student 점수분포 KL 최소화)** 은 일관되게 개선 → 권장 목적함수.
- **질문·키워드·주장(claim) 등 쿼리 유형을 섞으면** 단일 유형보다 우수. 합성쿼리는 사람이 쓴 쿼리와 거의 동등한 학습 가치.

**C-2. (경고) LLM이 "생성"한 hard-negative는 아직 마이닝을 못 이긴다**
**논문**: Sinha, 2025 — https://arxiv.org/abs/2504.21015
- LLM 생성 negative는 positive와 코사인 ~1.0로 뭉쳐 **사실상 false negative** → 평균 nDCG@10 0.292(LLM) vs 0.359(BM25) vs 0.366(cross-encoder). **코퍼스 마이닝 negative가 여전히 우위**. (SyNeg https://arxiv.org/abs/2412.17250 처럼 생성 negative는 마이닝의 보조로만.)

**C-3. (경고) 합성 데이터 이득은 국소적**
**논문**: *Understanding the Influence of Synthetic Data for Text Embedders*, 2025 — https://arxiv.org/abs/2509.06184
- 합성 데이터 이득이 특정 데이터셋에 국한되고, 한 태스크 개선이 다른 태스크를 악화시키기도 함. **범용성 과신 금물** → 우리는 보험 도메인 평가셋으로 직접 검증 필수.

---

## Part D. 우리 보험 프로젝트를 위한 권장 SOTA 레시피

가장 일관되게 지지되는 방법을 종합하면(GPL/R-GPL + Promptagator + DUQGen + RAGen + 2505.19274):

1. **쿼리 생성**: instruction-tuned LLM으로 각 약관 청크에서 합성 쿼리 생성. **쿼리 유형 다양화**(질문형·키워드형·비교형·조건부(면책/감액)형) + **줄임말 버전**(마헬파/암특치)을 명시 생성해 정식명칭 청크를 positive로 페어링. **DUQGen식 클러스터링 샘플링**으로 조항 편중 방지.
2. **쿼리 필터(2중 게이트)**: ① **round-trip consistency**(Promptagator) — 생성 쿼리가 원 청크를 top-K로 되찾는지 ② **cross-encoder 관련도 필터**(InPars-v2/Doc2Query--) — 환각 쿼리 제거.
3. **positive/negative 재라벨링**: **Gecko식 LLM relabeling** — 검색 후보를 LLM/cross-encoder로 재평가해 best positive 재선정 + hard-negative 선별.
4. **hard-negative 마이닝**: **하이브리드(BM25+dense)** 로 마이닝 + **positive 유사도 상한(NV-Retriever TopK-PercPos)** 으로 false-negative 제거 + **R-GPL식 주기적 re-mining**. RAGen식 "오도 distractor"를 보조로 소량 추가(단, 마이닝 negative가 backbone).
5. **학습 목적함수**: cross-encoder teacher로 pseudo-label → **MarginMSE 또는 (권장) listwise KL distillation**. 강한 bge-m3에 단순 InfoNCE만 쓰지 말 것.
6. **검증**: 네이티브 한국어 보험 평가셋으로 Recall@K(임베딩)·NDCG@K/MRR/MAP(리랭커) + 정성평가.

**한 줄 요약**: 문서-only인 우리에게 최신 SOTA는 **GPL → R-GPL 계보**(합성쿼리 → 하이브리드 hard-negative + 주기적 re-mining → cross-encoder distillation)를, **round-trip·reranker 2중 필터 + Gecko식 LLM relabeling + 쿼리 유형/줄임말 다양화(RAGen·DUQGen)** 로 강화하고, 목적함수는 **listwise distillation**을 쓰는 것.

---

## 참조 논문 목록
**LLM 전량 합성 계보**
- E5-mistral (Microsoft, ACL 2024): https://arxiv.org/abs/2401.00368
- Gecko / LLM relabeling (Google DeepMind, 2024): https://arxiv.org/abs/2403.20327
- NV-Embed (NVIDIA, ICLR 2025): https://arxiv.org/abs/2405.17428
- NV-Retriever / positive-aware hard-negative (NVIDIA, 2024): https://arxiv.org/abs/2407.15831
- Linq-Embed-Mistral (2024): https://arxiv.org/abs/2412.03223
- Qwen3-Embedding (Alibaba, 2025): https://arxiv.org/abs/2506.05176
- Gemini Embedding (Google, 2025): https://arxiv.org/abs/2503.07891
- Promptriever (instruction retriever, 2024): https://arxiv.org/abs/2409.11136

**문서-only 도메인 적응 계보**
- GPL (NAACL 2022): https://arxiv.org/abs/2112.07577
- R-GPL (2025): https://arxiv.org/abs/2501.14434
- Promptagator (ICLR 2023): https://arxiv.org/abs/2209.11755
- InPars-v2 (2023): https://arxiv.org/abs/2301.01820 / InPars+ (2025): https://arxiv.org/abs/2508.13930
- Doc2Query-- (ECIR 2023): https://arxiv.org/abs/2301.03266
- DUQGen (NAACL 2024): https://arxiv.org/abs/2404.02489
- RAGen (2025): https://arxiv.org/abs/2510.11217

**베스트프랙티스 / 경고**
- Listwise distillation > InfoNCE + 쿼리 유형 다양화 (2025): https://arxiv.org/abs/2505.19274
- LLM 생성 negative의 한계 (2025): https://arxiv.org/abs/2504.21015 / SyNeg: https://arxiv.org/abs/2412.17250
- 합성 데이터 영향 분석 (2025): https://arxiv.org/abs/2509.06184

> 신뢰도: 위 arXiv ID는 직접 확인 또는 다중 출처 교차검증한 것. 조사 중 2026년으로 표기된 일부 미확인 ID(예: 'Gemini Embedding 2')는 검색엔진 환각으로 판단해 제외함. RAGen·InPars+ 수치는 단일 논문/사설 도메인 기준이라 방향성으로 해석.
