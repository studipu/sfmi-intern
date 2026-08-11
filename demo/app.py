import streamlit as st
from sentence_transformers import SentenceTransformer

import config
from core import RetrievalEngine, Reranker, call_bedrock, evidence_metadata, format_context, resolve_device, save_evaluation


st.set_page_config(page_title="보험 약관 Retrieval 실험", layout="wide")
st.title("보험 약관 Retrieval 실험 데모")
st.caption("같은 약관·같은 질문에 대해 임베딩 모델·리랭커·검색 설정을 A/B로 비교합니다.")

NO_RERANKER = "사용 안 함"


@st.cache_resource(show_spinner="임베딩 모델과 색인을 불러오는 중입니다.")
def load_engine() -> RetrievalEngine:
    if not config.EMBEDDING_MODELS:
        raise ValueError("demo/config.py의 EMBEDDING_MODELS를 채우세요.")
    device = resolve_device()
    models = {}
    for model_key, model_path in config.EMBEDDING_MODELS.items():
        model = SentenceTransformer(model_path, device=device)
        model.max_seq_length = config.EMBED_MAX_LENGTH
        models[model_key] = model
    return RetrievalEngine(models)


@st.cache_resource(show_spinner="리랭커를 불러오는 중입니다.")
def load_reranker(reranker_key: str) -> Reranker:
    return Reranker(config.RERANKER_MODELS[reranker_key])


def get_reranker(reranker_key: str) -> Reranker | None:
    return None if reranker_key == NO_RERANKER else load_reranker(reranker_key)


def search_settings(label: str) -> dict:
    unit = st.selectbox("색인 단위", ["child", "article", "multi"], key=f"{label}_unit")
    mode = st.selectbox("1차 검색", ["Dense", "Sparse (BM25)", "Hybrid (RRF)"], key=f"{label}_mode")
    candidate_k = st.slider("1차 검색 후보 수", 1, 50, 20, key=f"{label}_candidate_k")
    final_key = f"{label}_final_k"
    if st.session_state.get(final_key, 1) > candidate_k:
        st.session_state[final_key] = candidate_k
    final_k = st.slider("리랭킹 후 최종 근거 수", 1, candidate_k, min(5, candidate_k), key=final_key)
    parent = st.checkbox("Parent 조항 확장", key=f"{label}_parent")
    reference = st.checkbox("명시적 참조 조항 확장", key=f"{label}_reference")
    return {
        "unit": unit,
        "mode": mode,
        "candidate_k": candidate_k,
        "final_k": final_k,
        "parent": parent,
        "reference": reference,
    }


def run_query(engine: RetrievalEngine, reranker: Reranker | None, query: str, model_key: str, setting: dict):
    hits = engine.search(
        query,
        model_key,
        setting["unit"],
        setting["mode"],
        setting["candidate_k"],
        setting["final_k"],
        reranker,
    )
    evidence = engine.expand(
        hits,
        include_parent=setting["parent"],
        include_references=setting["reference"],
        max_chars=config.MAX_CONTEXT_CHARS,
    )
    return hits, evidence


def show_result(label: str, model_key: str, reranker_key: str, evidence, answer: str | None, blind: bool) -> None:
    st.markdown(f"### {label}" if blind else f"### {label} · `{model_key}` + `{reranker_key}`")
    if answer:
        st.markdown(answer)
    else:
        st.info("근거 검색이 완료되었습니다. 위 버튼으로 고정 Bedrock LLM 답변을 생성하세요.")

    with st.expander("검색 및 확장 근거 보기", expanded=True):
        st.caption(f"문맥 문자 수: {len(format_context(evidence)):,} / {config.MAX_CONTEXT_CHARS:,}")
        for index, hit in enumerate(evidence, start=1):
            st.markdown(
                f"**E{index} · {hit.source} · score={hit.score:.4f}**  \n"
                + f"chunk_id: {', '.join(hit.record.source_chunk_ids)}"
            )
            st.code(hit.record.text, language=None)


if not (config.ARTIFACT_DIR / "policy.db").exists():
    st.warning("색인이 없습니다. config.py에 EMBEDDING_MODELS를 채운 뒤 `python demo/build_index.py`를 실행하세요.")
    st.stop()

query = st.text_area("질문", placeholder="예: 보험금 지급사유는 무엇인가요?", height=100)

compare_mode = st.toggle("A/B 비교 모드", value=True)
sync_settings = st.checkbox(
    "검색 설정 A/B 동기화 (모델·리랭커만 비교)",
    value=True,
    help="끄면 색인 단위·검색 방식·후보 수까지 A/B가 따로 움직입니다.",
)
blind = st.checkbox("모델명 가리기 (블라인드 평가)", value=False)

model_keys = list(config.EMBEDDING_MODELS)
reranker_keys = [NO_RERANKER, *config.RERANKER_MODELS]
default_reranker = min(1, len(reranker_keys) - 1)

left, right = st.columns(2)
with left:
    st.markdown("#### A")
    model_a = st.selectbox("임베딩 모델", model_keys, index=0, key="A_model")
    reranker_a = st.selectbox("리랭커", reranker_keys, index=default_reranker, key="A_reranker")
    setting_a = search_settings("A")
with right:
    st.markdown("#### B")
    model_b = st.selectbox("임베딩 모델", model_keys, index=min(1, len(model_keys) - 1), key="B_model")
    reranker_b = st.selectbox("리랭커", reranker_keys, index=default_reranker, key="B_reranker")
    if sync_settings:
        st.caption("검색 설정은 A와 동일합니다. (동기화 해제 시 개별 지정)")
        setting_b = setting_a
    else:
        setting_b = search_settings("B")

if compare_mode:
    differences = []
    if model_a != model_b:
        differences.append("임베딩 모델")
    if reranker_a != reranker_b:
        differences.append("리랭커")
    if setting_a != setting_b:
        differences.append("검색 설정")

    if not differences:
        st.warning("A와 B가 완전히 동일합니다. 결과가 같게 나옵니다.")
    elif len(differences) > 1:
        st.warning(
            f"{' · '.join(differences)}가 동시에 다릅니다. "
            "어느 쪽 효과인지 분리되지 않으니 한 번에 하나만 바꾸세요."
        )
    if model_a != model_b and setting_a["mode"] == setting_b["mode"] == "Sparse (BM25)":
        st.warning("BM25는 임베딩을 쓰지 않아 모델 차이가 반영되지 않습니다. 모델 비교는 Dense로 하세요.")

if st.button("검색 실행", type="primary", disabled=not query.strip()):
    try:
        engine = load_engine()
        st.session_state["query"] = query.strip()
        st.session_state["model_a"] = model_a
        st.session_state["reranker_a"] = reranker_a
        st.session_state["setting_a"] = setting_a
        st.session_state["model_b"] = model_b if compare_mode else None
        st.session_state["reranker_b"] = reranker_b if compare_mode else None
        st.session_state["setting_b"] = setting_b if compare_mode else None
        st.session_state["result_a"] = run_query(
            engine, get_reranker(reranker_a), query.strip(), model_a, setting_a
        )
        st.session_state["result_b"] = (
            run_query(engine, get_reranker(reranker_b), query.strip(), model_b, setting_b)
            if compare_mode
            else None
        )
        st.session_state.pop("answer_a", None)
        st.session_state.pop("answer_b", None)
    except Exception as error:
        st.exception(error)

if "result_a" in st.session_state:
    answer_columns = st.columns(2) if st.session_state.get("result_b") else [st.container()]
    result_sets = [
        ("A", "result_a", "answer_a", "model_a", "reranker_a"),
        ("B", "result_b", "answer_b", "model_b", "reranker_b"),
    ]
    for column, (label, result_key, answer_key, model_state, reranker_state) in zip(answer_columns, result_sets):
        result = st.session_state.get(result_key)
        if not result:
            continue
        with column:
            _, evidence = result
            if st.button(f"{label} 답변 생성", key=f"generate_{label}"):
                try:
                    st.session_state[answer_key] = call_bedrock(st.session_state["query"], evidence)
                except Exception as error:
                    st.exception(error)
            show_result(
                label,
                st.session_state[model_state],
                st.session_state[reranker_state],
                evidence,
                st.session_state.get(answer_key),
                blind,
            )

    if st.session_state.get("result_b"):
        st.divider()
        st.subheader("블라인드 정성 평가")
        preference = st.radio("어느 답변이 더 적절한가?", ["A", "B", "동등", "둘 다 부적절"], horizontal=True)
        reasons = st.multiselect(
            "판단 이유",
            ["조건 누락", "예외·면책 누락", "숫자 오류", "근거 오류", "과잉 해석", "상품·특약 혼동", "더 명확한 설명"],
        )
        note = st.text_area("평가 메모")
        if st.button("평가 저장"):
            payload = {
                "query": st.session_state["query"],
                "preference": preference,
                "reasons": reasons,
                "note": note,
                "model_a": st.session_state["model_a"],
                "model_b": st.session_state["model_b"],
                "reranker_a": st.session_state["reranker_a"],
                "reranker_b": st.session_state["reranker_b"],
                "setting_a": st.session_state["setting_a"],
                "setting_b": st.session_state["setting_b"],
                "answer_a": st.session_state.get("answer_a", ""),
                "answer_b": st.session_state.get("answer_b", ""),
                "evidence_a": [evidence_metadata(hit) for hit in st.session_state["result_a"][1]],
                "evidence_b": [evidence_metadata(hit) for hit in st.session_state["result_b"][1]],
            }
            save_evaluation(payload)
            st.success("평가를 artifacts/evaluations.json에 저장했습니다.")
