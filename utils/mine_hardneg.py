# -*- coding: utf-8 -*-
"""
train_pairs.csv 를 hard negative가 붙은 삼중항으로 변환.

방식: 문자 n-gram(2,3) TF-IDF 역색인으로 각 '정답 passage'와 가장 유사한
      (=헷갈리는) 다른 passage들을 hard negative 후보로 뽑아, 한 용어의 3개
      쿼리에 서로 다른 negative를 배정.
false negative 방지 가드:
  - positive 자신 제외
  - 같은 term_key 제외
  - 표제어 정규화 후 동일(한자/괄호/'및·또는'/공백 차이) 제외
  - positive와 거의 동일한 정의(정의 오입력/중복) 제외 (n-gram Jaccard>0.85)

산출물:
  train_triplets.csv               전체 (query, positive, negative, ...)
  train_triplets_train.csv (90%)   qtype 층화
  train_triplets_eval.csv  (10%)
"""
import csv, math, os, random, re, unicodedata
from collections import defaultdict, Counter

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CORPUS = os.path.join(_DATA, "보험용어_corpus.csv")
PAIRS = os.path.join(_DATA, "train_pairs.csv")
OUT = os.path.join(_DATA, "train_triplets.csv")
TR = os.path.join(_DATA, "train_triplets_train.csv")
EV = os.path.join(_DATA, "train_triplets_eval.csv")
EVAL_RATIO, SEED = 0.10, 42
NGRAMS = (2, 3)
JACCARD_DUP = 0.85   # 이 이상 겹치면 near-dup 으로 보고 negative 제외
FIELDS = ["query", "positive", "negative", "positive_id", "negative_id",
          "category", "term", "qtype"]


def ngrams(s):
    s = unicodedata.normalize("NFC", s or "").lower()
    s = re.sub(r"\s+", "", s)
    grams = []
    for n in NGRAMS:
        if len(s) >= n:
            grams += [s[i:i+n] for i in range(len(s)-n+1)]
    return grams


def norm_term(t):
    """표제어 정규화: 괄호(한자/영문)·연결어·공백/기호 제거 후 비교용 키."""
    t = re.sub(r"[\(（\[][^)）\]]*[\)）\]]", "", t or "")   # (失踪宣告), (1 Account) 등 제거
    t = re.sub(r"(또는|및|이나|그리고)", "", t)
    t = re.sub(r"[\s·/,\-~ㆍ]+", "", t).lower()
    return t


def main():
    corpus = list(csv.DictReader(open(CORPUS, encoding="utf-8-sig")))
    P = len(corpus)
    pid_idx = {r["id"]: i for i, r in enumerate(corpus)}

    # --- 인덱스 구축 ---
    doc_grams = [Counter(ngrams(r["passage"])) for r in corpus]
    doc_gramset = [set(g) for g in doc_grams]
    df = Counter()
    for g in doc_gramset:
        df.update(g)
    idf = {t: math.log(1 + P / (1 + df[t])) for t in df}

    postings = defaultdict(list)   # ngram -> [(doc_idx, tfidf)]
    doc_norm = [0.0] * P
    for i, g in enumerate(doc_grams):
        ss = 0.0
        for t, tf in g.items():
            w = (1 + math.log(tf)) * idf.get(t, 0.0)
            postings[t].append((i, w))
            ss += w * w
        doc_norm[i] = math.sqrt(ss) or 1.0

    def search(query, topk=25):
        qg = Counter(ngrams(query))
        scores = defaultdict(float)
        qn = 0.0
        for t, tf in qg.items():
            w = (1 + math.log(tf)) * idf.get(t, 0.0)
            qn += w * w
            for di, dw in postings.get(t, ()):  # 역색인: 겹치는 문서만
                scores[di] += w * dw
        qn = math.sqrt(qn) or 1.0
        ranked = sorted(scores.items(), key=lambda x: -x[1] / doc_norm[x[0]])
        return ranked[:topk]

    def jaccard(a, b):
        A, B = doc_gramset[a], doc_gramset[b]
        if not A or not B:
            return 0.0
        return len(A & B) / len(A | B)

    # --- 정답 passage별 hard negative 후보 풀(상위 POOL_K) 구축 ---
    POOL_K = 3
    norm_terms = [norm_term(r["term"]) for r in corpus]
    stat = Counter()
    neg_pool = {}   # positive_idx -> [neg_idx, ...]
    for pi in range(P):
        pool = []
        for di, _ in search(corpus[pi]["passage"], topk=40):
            if di == pi:
                continue
            if corpus[di]["term_key"] == corpus[pi]["term_key"]:
                stat["skip_sametermkey"] += 1
                continue
            if norm_terms[di] == norm_terms[pi]:      # 한자/괄호/연결어 변형 동일개념
                stat["skip_normterm"] += 1
                continue
            if jaccard(di, pi) >= JACCARD_DUP:
                stat["skip_neardup"] += 1
                continue
            pool.append(di)
            if len(pool) >= POOL_K:
                break
        neg_pool[pi] = pool

    # --- 삼중항 생성: 한 용어의 3개 쿼리에 서로 다른 negative 배정 ---
    pairs = list(csv.DictReader(open(PAIRS, encoding="utf-8-sig")))
    rnd = random.Random(SEED)
    seen_cnt = Counter()   # positive_id별 등장 순번
    rows = []
    for r in pairs:
        pid = r["positive_id"]
        pi = pid_idx[pid]
        pool = neg_pool[pi]
        k = seen_cnt[pid]
        seen_cnt[pid] += 1
        if pool:
            neg_i = pool[k % len(pool)]
            stat["mined"] += 1
        else:                                  # 폴백: 무작위 다른 개념
            while True:
                di = rnd.randrange(P)
                if di != pi and corpus[di]["term_key"] != corpus[pi]["term_key"]:
                    neg_i = di
                    break
            stat["fallback_random"] += 1
        if corpus[neg_i]["category"] == r["category"]:
            stat["neg_same_category"] += 1
        rows.append({
            "query": r["query"], "positive": r["positive"],
            "negative": corpus[neg_i]["passage"],
            "positive_id": pid, "negative_id": corpus[neg_i]["id"],
            "category": r["category"], "term": r["term"], "qtype": r["qtype"],
        })

    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader(); w.writerows(rows)

    # train/eval 분할: passage(positive_id) 단위 그룹핑.
    #   eval 용어가 반드시 train에도 존재하도록(=같은 passage를 '다른 쿼리'로 검색) 1개만 eval로.
    groups = defaultdict(list)
    for r in rows:
        groups[r["positive_id"]].append(r)
    term_ids = list(groups.keys())
    rnd.shuffle(term_ids)
    n_eval = int(len(rows) * EVAL_RATIO)
    train, ev = [], []
    for i, tid in enumerate(term_ids):
        g = groups[tid][:]
        rnd.shuffle(g)
        if i < n_eval and len(g) >= 2:
            ev.append(g[0]); train.extend(g[1:])
        else:
            train.extend(g)
    rnd.shuffle(train); rnd.shuffle(ev)
    for path, data in [(TR, train), (EV, ev)]:
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader(); w.writerows(data)

    print(f"삼중항 총계: {len(rows)}")
    print(f"  채굴 성공: {stat['mined']} | 폴백(무작위): {stat['fallback_random']}")
    print(f"  negative가 같은 category: {stat['neg_same_category']} "
          f"({100*stat['neg_same_category']//len(rows)}%)")
    print(f"  false-neg 가드 스킵: 동일term_key {stat['skip_sametermkey']}, "
          f"표제어정규화동일 {stat['skip_normterm']}, near-dup {stat['skip_neardup']}")
    print(f"-> {OUT} / {TR}({len(train)}) / {EV}({len(ev)})")


if __name__ == "__main__":
    main()
