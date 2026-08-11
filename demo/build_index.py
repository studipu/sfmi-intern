import argparse
from pathlib import Path

import config
from core import embedding_path, make_records, resolve_device, validate_records, write_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="보험 약관 데모 색인 생성")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--check", action="store_true", help="원본 구조와 레코드 생성만 검증")
    args = parser.parse_args()

    records_by_unit = make_records()
    validate_records(records_by_unit)
    print({unit: len(records) for unit, records in records_by_unit.items()})
    if args.check:
        print("구조 검증 완료")
        return

    if not config.EMBEDDING_MODELS:
        raise SystemExit("demo/config.py의 EMBEDDING_MODELS를 채운 뒤 실행하세요.")
    for model_key, model_path in config.EMBEDDING_MODELS.items():
        if not Path(model_path).exists():
            raise SystemExit(f"임베딩 모델 경로를 찾지 못했습니다: {model_key} -> {model_path}")

    import numpy as np
    from sentence_transformers import SentenceTransformer

    write_metadata(records_by_unit)
    device = resolve_device()

    # 모델을 하나씩 올렸다 내려 두 모델을 동시에 메모리에 두지 않는다.
    for model_key, model_path in config.EMBEDDING_MODELS.items():
        print(f"\n[{model_key}] {model_path} ({device})")
        model = SentenceTransformer(model_path, device=device)
        model.max_seq_length = config.EMBED_MAX_LENGTH

        for unit, records in records_by_unit.items():
            print(f"{model_key} · {unit} 임베딩 생성: {len(records):,}개")
            embeddings = model.encode(
                [record.text for record in records],
                batch_size=args.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            np.save(embedding_path(model_key, unit), embeddings.astype(np.float32))
        del model

    print(f"완료: {config.ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
