# 보험용어 검색 임베딩 파인튜닝 파이프라인

보험 약관·용어 사전을 정제해 **검색용 임베딩 모델(bge-m3)** 을 파인튜닝하는 전체 파이프라인입니다.
원문 용어사전 → 정규화 → 검색 코퍼스(CSV) → 합성 쿼리 생성 → 학습쌍/삼중항 → 학습·평가 순으로 이어집니다.

---

## 1. 전체 흐름

```
보험용어.txt (원문, 약관 용어 붙여넣기)
      │  ① 형식 통일·줄바꿈 정리·중복 제거 (수작업 편집)
      ▼
보험용어_정리.txt
      │  ② build_corpus.py
      ▼
보험용어_corpus.csv  (INS_0001~0511)
      │  ③ build_external.py  ← 전체_용어_중복제거_정규화.csv (CP949, 외부 사전)
      ▼
보험용어_corpus.csv  (INS_0001~2544, 총 2,544 passage)   ★검색 인덱스★
      │  ④ prep_chunks.py → chunks/chunk_*.jsonl
      │  ⑤ 합성 쿼리 생성(LLM) → chunks/out_*.jsonl
      │  ⑥ assemble_train.py
      ▼
train_pairs.csv (7,632) ─ train_queries.csv(6,870) / eval_queries.csv(762)
      │  ⑦ mine_hardneg.py
      ▼
train_triplets.csv (7,632) ─ train_triplets_train.csv(6,870) / _eval.csv(762)
      │  ⑧ train_bge.py  또는  bge_m3_finetune_colab.ipynb
      ▼
bge-m3-insurance/final   │  ⑨ eval_bge.py (Recall@k·MRR·nDCG)
```

---

## 2. 파일 구성

### 디렉토리 구조
```
sfmi-intern/
├── train_bge.py, eval_bge.py             # 학습·평가 (루트)
├── bge_m3_finetune_colab.ipynb / _local.ipynb
├── requirements.txt, README.md
├── 보험용어.txt                          # 원문 (루트)
├── data/                                 # 모든 데이터(CSV·정제본)
│   ├── 보험용어_정리.txt, 보험용어_corpus.csv
│   ├── train_pairs.csv, train_queries.csv, eval_queries.csv
│   └── train_triplets.csv, train_triplets_train.csv, train_triplets_eval.csv
├── utils/                                # 파이프라인 스크립트
│   ├── build_corpus.py, build_external.py, prep_chunks.py
│   └── generate_queries.py, assemble_train.py, mine_hardneg.py
├── chunks/                               # 청크·합성쿼리 중간 산출물
└── 보험약관/                             # 원본 약관 PDF
```
> 스크립트는 `__file__` 기준 절대경로로 `data/`·`chunks/`를 참조하므로 **어느 위치에서 실행해도** 동작합니다.

### 입력 데이터
| 파일 | 설명 |
|---|---|
| `보험용어.txt` | 약관에서 붙여넣은 원문 용어 (형식 뒤섞임·줄바꿈 오류 포함) |
| `보험용어_정리.txt` | 위를 형식 통일·중복 제거한 정제본 (INS_0001~0511의 원본) |
| `전체_용어_중복제거_정규화.csv` | 외부 보험사 용어사전 병합본 (**CP949 인코딩**, 2,037행) |

### 스크립트
| 스크립트 | 역할 | 입력 → 출력 |
|---|---|---|
| `build_corpus.py` | 정제본을 검색 코퍼스로 파싱 | `보험용어_정리.txt` → `보험용어_corpus.csv` |
| `build_external.py` | 외부 사전을 코퍼스 형식으로 변환·append | `전체_용어_중복제거_정규화.csv` → `보험용어_corpus.csv` |
| `prep_chunks.py` | 코퍼스를 LLM 생성용 청크로 분할 | `보험용어_corpus.csv` → `chunks/chunk_*.jsonl` |
| `generate_queries.py` | (대안) Anthropic API로 쿼리 일괄 생성 | `보험용어_corpus.csv` → `train_pairs.csv` |
| `assemble_train.py` | 생성된 쿼리 + 코퍼스 조인 → 학습쌍 | `chunks/out_*.jsonl` → `train_pairs/queries/eval.csv` |
| `mine_hardneg.py` | hard negative 채굴 → 삼중항 | `train_pairs.csv` → `train_triplets*.csv` |
| `train_bge.py` | bge-m3 파인튜닝 (로컬/GPU) | `train_triplets_train.csv` → `bge-m3-insurance/final` |
| `eval_bge.py` | 검색 성능 평가·모델 비교 | `eval` + `corpus` → metrics |
| `bge_m3_finetune_colab.ipynb` | Colab용 학습·평가 노트북 | — |

### 산출물
| 파일 | 내용 |
|---|---|
| `보험용어_corpus.csv` | 검색 인덱스 (2,544 passage) |
| `train_pairs.csv` / `train_triplets.csv` | 전체 학습쌍 / 삼중항 (각 7,632) |
| `*_train.csv` / `*_eval.csv` | 90% 학습 / 10% 평가 분할 (qtype 층화) |
| `chunks/` | 청크·합성쿼리 중간 산출물 (재생성·디버깅용) |

---

## 3. 데이터 스키마

**`보험용어_corpus.csv`** — 검색 대상 문서(passage) 단위
```
id, category, subgroup, term, definition, passage, term_key, char_len
```
- `passage` = `"용어: 정의"` (임베딩 대상 텍스트)
- `category` = 대분류 (hard negative 샘플링·평가 층화에 사용)
- `term_key` = 동일 표제어·다른 정의 구분 키 (false negative 방지)

**`train_pairs.csv` / `train_queries.csv` / `eval_queries.csv`**
```
query, positive, positive_id, category, term, term_key, qtype
```

**`train_triplets*.csv`**
```
query, positive, negative, positive_id, negative_id, category, term, qtype
```
- `qtype` ∈ {`definition`(정의형), `situational`(상황·실무형), `keyword`(키워드형)}
- passage당 3개 쿼리 생성 → 삼중항은 3개 쿼리에 서로 다른 hard negative 배정

---

## 4. 단계별 실행

### 사전 준비
```bash
pip install -r requirements.txt   # 학습·평가용 (sentence-transformers 등)
```

### ② 코퍼스 생성 (정제본 → CSV)
```bash
python3 utils/build_corpus.py           # data/보험용어_정리.txt → data/보험용어_corpus.csv (511개)
```

### ③ 외부 사전 병합
```bash
python3 utils/build_external.py         # + data/전체_용어_중복제거_정규화.csv → 총 2,544개
```
> 완전 중복(term+정의 동일)만 제거, 보험사별 표현 차이는 유지. 기존 ID는 보존됩니다.

### ④~⑥ 합성 쿼리 생성 → 학습쌍
```bash
python3 utils/prep_chunks.py            # 코퍼스를 16개 청크로 분할
# --- 각 chunks/chunk_XX.jsonl 에 대해 LLM으로 쿼리 3개씩 생성 → chunks/out_XX.jsonl ---
#   (본 프로젝트는 Claude 서브에이전트로 생성. 아래는 API 대안)
python3 utils/assemble_train.py         # out_*.jsonl + corpus → data/train_pairs·queries·eval.csv
```
**쿼리 생성 방법 (택1)**
- **A. 청크 기반(사용한 방식)**: `prep_chunks.py`로 나눈 뒤, 각 청크에 대해 LLM이
  `{"positive_id","qtype","query"}` JSONL(`chunks/out_XX.jsonl`)을 생성 → `assemble_train.py`로 조립.
- **B. API 일괄**: `ANTHROPIC_API_KEY` 설정 후 `python3 utils/generate_queries.py`
  (코퍼스에서 바로 `train_pairs.csv` 생성, 이어하기 지원).

### ⑦ hard negative 채굴 (삼중항)
```bash
python3 utils/mine_hardneg.py           # data/train_pairs.csv → data/train_triplets*.csv
```
> 문자 n-gram TF-IDF로 "정답 다음으로 헷갈리는 오답"을 negative로 선택.
> 동일 `term_key`·표제어 정규화 동일·정의 near-dup은 false negative로 제외.

### ⑧ 학습
```bash
python3 train_bge.py              # 로컬 GPU. ./bge-m3-insurance/final 저장
```
또는 **Colab**: `bge_m3_finetune_colab.ipynb` 열기 → 런타임을 **GPU(T4+)** 로 설정 →
CSV 3개(`보험용어_corpus.csv`, `train_triplets_train.csv`, `train_triplets_eval.csv`) 업로드 → 순서대로 실행.

### ⑨ 평가
```bash
python3 eval_bge.py BAAI/bge-m3 bge-m3-insurance/final   # base vs 파인튜닝 비교
```
→ Recall@1/5/10, MRR@10, nDCG@10 와 개선폭 출력.

---

## 5. 학습 설정 요약
- **베이스 모델**: `BAAI/bge-m3` (한국어 강한 다국어, 지시문 불필요)
- **손실**: `MultipleNegativesRankingLoss` — 삼중항이면 hard negative + 배치 내 negative 동시 활용
- **배치 샘플러**: `BatchSamplers.NO_DUPLICATES` — 같은 positive가 한 배치에 충돌하는 false negative 방지
- 기본 하이퍼파라미터: `EPOCHS=3, LR=2e-5, MAXLEN=256`, batch는 GPU 메모리에 맞게(T4 기준 16)

---

## 6. 용어 정의 수정 방법
코퍼스는 여러 파일에 퍼져 있으므로(정리본·corpus·학습쌍·삼중항, 다른 용어의 negative로도 사용) 일관 반영이 필요합니다.
기존 용어의 정의를 고칠 때는 `data/`의 corpus·학습쌍·삼중항에서 해당 `id`의 `passage`(및 다른 용어의 `negative`로 쓰인 셀)까지 함께 갱신해야 하며, 정의가 크게 바뀌면 그 용어의 합성쿼리도 교체합니다.
새 용어를 추가할 때는 `data/보험용어_정리.txt`에 정리 형식으로 붙인 뒤 아래 순서로 재생성합니다.

> ⚠️ **주의**: `utils/build_corpus.py`는 `data/보험용어_정리.txt`만으로 코퍼스를 **재생성**하므로,
> 단독 실행 시 외부 사전(INS_0512~)이 사라집니다. 반드시 `utils/build_corpus.py` **다음에 `utils/build_external.py`를 이어서** 실행하세요.

---

## 7. 참고 / 주의사항
- `전체_용어_중복제거_정규화.csv`는 **CP949 인코딩**입니다 (다른 파일은 UTF-8).
- 외부 사전 일부 항목은 **표제어–정의 불일치**(병합 오류)가 있습니다. 쿼리는 실제 정의 텍스트 기준으로 생성돼 검색에는 정합하나, 원본 정제 시 점검이 필요합니다.
- 이 저장소 환경엔 `torch`/`sentence-transformers`가 미설치라 **학습은 GPU 환경(로컬 CUDA / Colab)** 에서 실행하세요.
- 쿼리 3개가 같은 positive를 갖는 것은 **검색 학습에서 정상**입니다 (정답 문서는 용어당 1개). 자세한 배경은 대화 기록 참고.
