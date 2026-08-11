from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import config


TOKEN_RE = re.compile(r"[가-힣A-Za-z0-9]+")
ARTICLE_RE = re.compile(r"^제\s*(\d+)\s*조")
ARTICLE_REF_RE = re.compile(r"제\s*(\d+)\s*조")


def numpy_module():
    import numpy as np

    return np


def resolve_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch, "xpu", None) and torch.xpu.is_available():
        return "xpu"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Record:
    record_id: str
    node_id: str
    article_node_id: str
    source_chunk_ids: list[str]
    title: str
    path: list[str]
    text: str
    raw_text: str
    product_or_rider: str
    article: str
    page_start: int
    page_end: int
    reference_ids: list[str]


@dataclass
class Hit:
    record: Record
    score: float
    source: str = "direct"


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def article_number(title: str) -> str | None:
    match = ARTICLE_RE.match(title or "")
    return match.group(1) if match else None


def read_policy() -> tuple[list[dict], dict[str, dict]]:
    chunks = json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))
    tree = json.loads(config.TREE_PATH.read_text(encoding="utf-8"))
    return chunks, {node["node_id"]: node for node in tree["nodes"]}


def find_article_ancestor(node_id: str, nodes: dict[str, dict]) -> str:
    current = nodes.get(node_id)
    while current:
        if article_number(current.get("title", "")):
            return current["node_id"]
        current = nodes.get(current.get("parent_id"))
    return ""


def make_records() -> dict[str, list[Record]]:
    chunks, nodes = read_policy()
    child_records: list[Record] = []
    article_groups: dict[str, list[dict]] = defaultdict(list)

    for chunk in chunks:
        article_node_id = find_article_ancestor(chunk["node_id"], nodes)
        record = Record(
            record_id=f"child::{chunk['chunk_id']}",
            node_id=chunk["node_id"],
            article_node_id=article_node_id,
            source_chunk_ids=[chunk["chunk_id"]],
            title=chunk.get("title", ""),
            path=chunk.get("path", []),
            text=chunk["text"],
            raw_text=chunk.get("raw_text", chunk["text"]),
            product_or_rider=chunk.get("product_or_rider", ""),
            article=chunk.get("article", ""),
            page_start=chunk.get("page_start", 0),
            page_end=chunk.get("page_end", 0),
            reference_ids=[],
        )
        child_records.append(record)
        if article_node_id:
            article_groups[article_node_id].append(chunk)

    article_records: list[Record] = []
    for article_node_id, members in article_groups.items():
        node = nodes[article_node_id]
        first = members[0]
        article_records.append(
            Record(
                record_id=f"article::{article_node_id}",
                node_id=article_node_id,
                article_node_id=article_node_id,
                source_chunk_ids=[member["chunk_id"] for member in members],
                title=node["title"],
                path=node.get("path", []),
                text=" > ".join(node.get("path", []))
                + "\n"
                + "\n\n".join(member.get("raw_text", member["text"]) for member in members),
                raw_text="\n\n".join(member.get("raw_text", member["text"]) for member in members),
                product_or_rider=first.get("product_or_rider", ""),
                article=node["title"],
                page_start=min(member.get("page_start", 0) for member in members),
                page_end=max(member.get("page_end", 0) for member in members),
                reference_ids=[],
            )
        )

    article_lookup = {
        (record.product_or_rider, article_number(record.article)): record.record_id
        for record in article_records
        if article_number(record.article)
    }

    def add_references(record: Record) -> None:
        refs = []
        for number in ARTICLE_REF_RE.findall(record.raw_text):
            target = article_lookup.get((record.product_or_rider, number))
            if target and target != f"article::{record.article_node_id}" and target not in refs:
                refs.append(target)
        record.reference_ids = refs

    for record in child_records + article_records:
        add_references(record)

    return {
        "child": child_records,
        "article": article_records,
        "multi": child_records + article_records,
    }


def validate_records(records_by_unit: dict[str, list[Record]]) -> None:
    assert records_by_unit["child"], "원본 청크가 없습니다."
    assert records_by_unit["article"], "조 단위 레코드를 만들지 못했습니다."
    child_ids = {record.record_id for record in records_by_unit["child"]}
    article_ids = {record.record_id for record in records_by_unit["article"]}
    assert len(child_ids) == len(records_by_unit["child"]), "원본 청크 ID가 중복됩니다."
    assert len(article_ids) == len(records_by_unit["article"]), "조 단위 ID가 중복됩니다."


def db_path() -> Path:
    return config.ARTIFACT_DIR / "policy.db"


def embedding_path(model_key: str, unit: str) -> Path:
    return config.ARTIFACT_DIR / f"embeddings_{model_key}_{unit}.npy"


def write_metadata(records_by_unit: dict[str, list[Record]]) -> None:
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path()) as connection:
        connection.execute("DROP TABLE IF EXISTS records")
        connection.execute(
            """
            CREATE TABLE records (
                index_unit TEXT NOT NULL,
                position INTEGER NOT NULL,
                record_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (index_unit, record_id)
            )
            """
        )
        for unit, records in records_by_unit.items():
            connection.executemany(
                "INSERT INTO records VALUES (?, ?, ?, ?)",
                [
                    (unit, position, record.record_id, json.dumps(asdict(record), ensure_ascii=False))
                    for position, record in enumerate(records)
                ],
            )

    manifest = {
        "policy_dir": str(config.POLICY_DIR),
        "record_counts": {unit: len(records) for unit, records in records_by_unit.items()},
        "embedding_models": config.EMBEDDING_MODELS,
    }
    (config.ARTIFACT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_records(unit: str) -> list[Record]:
    with sqlite3.connect(db_path()) as connection:
        rows = connection.execute(
            "SELECT payload_json FROM records WHERE index_unit = ? ORDER BY position", (unit,)
        ).fetchall()
    return [Record(**json.loads(row[0])) for row in rows]


class BM25:
    def __init__(self, texts: Iterable[str], k1: float = 1.5, b: float = 0.75):
        np = numpy_module()
        self.documents = [Counter(tokenize(text)) for text in texts]
        self.k1 = k1
        self.b = b
        self.lengths = np.array([sum(doc.values()) for doc in self.documents], dtype=np.float32)
        self.avg_length = float(self.lengths.mean()) or 1.0
        document_frequency: Counter[str] = Counter()
        for document in self.documents:
            document_frequency.update(document.keys())
        total = len(self.documents)
        self.idf = {
            term: math.log(1.0 + (total - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }

    def score(self, query: str):
        np = numpy_module()
        scores = np.zeros(len(self.documents), dtype=np.float32)
        for term in tokenize(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, document in enumerate(self.documents):
                term_frequency = document.get(term, 0)
                if not term_frequency:
                    continue
                denominator = term_frequency + self.k1 * (
                    1 - self.b + self.b * self.lengths[index] / self.avg_length
                )
                scores[index] += idf * term_frequency * (self.k1 + 1) / denominator
        return scores


class Reranker:
    def __init__(self, model_id: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.model_id = model_id
        self.device = resolve_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.model.to(self.device).eval()
        if self.device == "cuda":
            self.model.half()

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        batch = self.tokenizer(
            [query] * len(passages),
            passages,
            padding=True,
            truncation=True,
            max_length=config.RERANK_MAX_LENGTH,
            return_tensors="pt",
        ).to(self.device)
        with self.torch.inference_mode():
            logits = self.model(**batch).logits.view(-1)
        return logits.float().cpu().tolist()


class RetrievalEngine:
    def __init__(self, embedding_models: dict):
        np = numpy_module()
        self.embedding_models = embedding_models
        self.records_by_unit = {unit: load_records(unit) for unit in ("child", "article", "multi")}
        # 레코드와 BM25는 모델과 무관하므로 한 벌만 두고, 벡터만 모델별로 나눈다.
        self.embeddings_by_model = {
            model_key: {unit: np.load(embedding_path(model_key, unit)) for unit in self.records_by_unit}
            for model_key in embedding_models
        }
        self.bm25_by_unit = {
            unit: BM25(record.text for record in records)
            for unit, records in self.records_by_unit.items()
        }
        self.article_by_id = {
            record.record_id: record for record in self.records_by_unit["article"]
        }

    def _dense_scores(self, query: str, model_key: str, unit: str):
        vector = self.embedding_models[model_key].encode(
            [query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )[0]
        return self.embeddings_by_model[model_key][unit] @ vector

    @staticmethod
    def _rrf(*score_sets, k: int = 60):
        np = numpy_module()
        combined = np.zeros_like(score_sets[0], dtype=np.float32)
        for scores in score_sets:
            order = np.argsort(-scores)
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(order) + 1)
            combined += 1.0 / (k + ranks)
        return combined

    def search(
        self,
        query: str,
        model_key: str,
        unit: str,
        mode: str,
        candidate_k: int,
        final_k: int,
        reranker: Reranker | None,
    ) -> list[Hit]:
        dense_scores = self._dense_scores(query, model_key, unit)
        sparse_scores = self.bm25_by_unit[unit].score(query)
        if mode == "Dense":
            scores = dense_scores
        elif mode == "Sparse (BM25)":
            scores = sparse_scores
        else:
            scores = self._rrf(dense_scores, sparse_scores)

        np = numpy_module()
        candidate_count = min(candidate_k, len(scores))
        candidate_indices = np.argsort(-scores)[:candidate_count]
        records = self.records_by_unit[unit]
        hits = [Hit(records[index], float(scores[index])) for index in candidate_indices]

        if reranker:
            rerank_scores = reranker.score(query, [hit.record.text for hit in hits])
            hits = [Hit(hit.record, score) for hit, score in zip(hits, rerank_scores)]
            hits.sort(key=lambda hit: hit.score, reverse=True)

        if unit == "multi":
            deduplicated = []
            covered_chunk_ids: set[str] = set()
            for hit in hits:
                source_ids = set(hit.record.source_chunk_ids)
                if source_ids & covered_chunk_ids:
                    continue
                deduplicated.append(hit)
                covered_chunk_ids.update(source_ids)
            hits = deduplicated
        return hits[:final_k]

    def expand(
        self,
        hits: list[Hit],
        include_parent: bool,
        include_references: bool,
        max_chars: int,
    ) -> list[Hit]:
        expanded: list[Hit] = []
        seen: set[str] = set()

        def add(record: Record, score: float, source: str) -> None:
            if record.record_id not in seen:
                seen.add(record.record_id)
                expanded.append(Hit(record, score, source))

        for hit in hits:
            add(hit.record, hit.score, "direct")
        if include_parent:
            for hit in hits:
                parent = self.article_by_id.get(f"article::{hit.record.article_node_id}")
                if parent:
                    add(parent, hit.score, "parent")
        if include_references:
            for hit in hits:
                for reference_id in hit.record.reference_ids:
                    reference = self.article_by_id.get(reference_id)
                    if reference:
                        add(reference, hit.score, "reference")

        selected: list[Hit] = []
        used = 0
        for hit in expanded:
            size = len(hit.record.text)
            if selected and used + size > max_chars:
                continue
            selected.append(hit)
            used += size
            if used >= max_chars:
                break
        return selected


def format_context(evidence: list[Hit]) -> str:
    blocks = []
    for index, hit in enumerate(evidence, start=1):
        path = " > ".join(hit.record.path)
        blocks.append(
            f"[E{index} | {hit.source}]\n경로: {path}\n쪽: {hit.record.page_start}-{hit.record.page_end}\n본문:\n{hit.record.text}"
        )
    return "\n\n".join(blocks)


def answer_prompt(query: str, context: str) -> str:
    return f"""다음 보험 약관 근거만 사용하여 질문에 답하세요.

규칙:
1. 지급 조건, 제한 조건, 예외 및 면책을 빠뜨리지 마세요.
2. 근거에 없는 내용은 추측하지 마세요.
3. 근거가 부족하면 답변할 수 없다고 명시하세요.
4. 각 핵심 주장 뒤에 근거 번호([E1] 등)를 표시하세요.

[질문]
{query}

[근거]
{context}
"""


def answer_cache_path() -> Path:
    return config.ARTIFACT_DIR / "answer_cache.json"


def call_bedrock(query: str, evidence: list[Hit]) -> str:
    import boto3

    context = format_context(evidence)
    prompt = answer_prompt(query, context)
    cache_key = hashlib.sha256(
        json.dumps(
            {
                "model": config.BEDROCK_MODEL_ID,
                "prompt": prompt,
                "max_tokens": config.MAX_ANSWER_TOKENS,
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    cache = {}
    if answer_cache_path().exists():
        cache = json.loads(answer_cache_path().read_text(encoding="utf-8"))
    if cache_key in cache:
        return cache[cache_key]

    client = boto3.client("bedrock-runtime", region_name=config.AWS_REGION)
    response = client.converse(
        modelId=config.BEDROCK_MODEL_ID,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": config.MAX_ANSWER_TOKENS, "temperature": 0},
    )
    answer = "".join(block.get("text", "") for block in response["output"]["message"]["content"])
    cache[cache_key] = answer
    answer_cache_path().write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return answer


def evidence_metadata(hit: Hit) -> dict:
    return {
        "record_id": hit.record.record_id,
        "chunk_ids": hit.record.source_chunk_ids,
        "page_start": hit.record.page_start,
        "page_end": hit.record.page_end,
        "source": hit.source,
        "score": round(hit.score, 6),
    }


def _compact_legacy_evidence(evidence: list[dict]) -> list[dict]:
    compacted = []
    for item in evidence:
        if "record" not in item:
            compacted.append(item)
            continue
        record = item["record"]
        compacted.append(
            {
                "record_id": record["record_id"],
                "chunk_ids": record["source_chunk_ids"],
                "page_start": record["page_start"],
                "page_end": record["page_end"],
                "source": item["source"],
                "score": round(item["score"], 6),
            }
        )
    return compacted


def migrate_evaluations() -> None:
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    path = config.ARTIFACT_DIR / "evaluations.json"
    legacy_path = config.ARTIFACT_DIR / "evaluations.jsonl"
    if path.exists() or not legacy_path.exists():
        return
    evaluations = [json.loads(line) for line in legacy_path.read_text(encoding="utf-8").splitlines() if line]
    for evaluation in evaluations:
        for key in ("evidence_a", "evidence_b"):
            evaluation[key] = _compact_legacy_evidence(evaluation.get(key, []))
    path.write_text(json.dumps(evaluations, ensure_ascii=False, indent=2), encoding="utf-8")
    legacy_path.rename(legacy_path.with_suffix(".jsonl.bak"))


def save_evaluation(payload: dict) -> None:
    migrate_evaluations()
    path = config.ARTIFACT_DIR / "evaluations.json"
    evaluations = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    evaluations.append(payload)
    path.write_text(json.dumps(evaluations, ensure_ascii=False, indent=2), encoding="utf-8")
