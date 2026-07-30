#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""corpus_v2 + qrels_passage_v3.txt 로 쿼리 생성 (v2 런처).

`generate_queries.py` 를 그대로 재사용한다(페르소나·이어하기·인증·조기중단 로직 전부 동일).
바뀌는 것은 두 가지뿐:
  1) 기본 입력/출력/관계점수 경로가 v2 로 지정된다.
  2) 실행 직전에 **관계점수 파일의 등급 분포를 출력**하고, --min-score 로 어떤 등급이
     positive 로 승격되는지 보여준다.

■ 점수체계 주의 (v1 ≠ v2)
  v1(data/qrels_passage.txt)  : 등급 3/2/1/0  — 3 = group 기반(같은 group)
  v2(qrels_passage_v2.txt)    : 등급 2/1/0    — group 미사용, CE 점수로만 2/1
  read_matrix 는 "등급 >= --min-score" 를 positive 로 쓴다.
  기본값 2 는 두 파일 모두 "등급 2 = 사실상 같은 개념" 을 잡는다(v2 에 3 이 없어도 무방).
  등급 1(관련되나 다른 개념)은 positive 가 아니라 confusion pair 감이라 기본 제외한다.
  → 다른 채점기로 만든 파일은 등급 의미가 다를 수 있으니, 아래 pre-flight 출력을 꼭 확인하라.

사용:
    python generate_queries_v2.py                 # 기본 v2 경로로 실행
    python generate_queries_v2.py --limit 20      # 소량 점검
    python generate_queries_v2.py --min-score 1   # 등급 1 까지 positive 로 (권장 안 함)
    # 그 외 모든 인자(--auth, --overwrite, --model-id 등)는 generate_queries.py 와 동일
"""
import argparse
import collections
import os
import sys
import unicodedata
from pathlib import Path

import generate_queries as gq

V2_INPUT = "data/보험용어_corpus_v3.csv"
V2_OUTPUT = "data/보험용어_llm_queries_v4.csv"
V2_MATRIX = "eval_graded/out_passage_v2/qrels_passage_v2.txt"


def resolve_path(p: str) -> str:
    """존재하는 실제 경로를 돌려준다. macOS 에서 업로드하면 한글 파일명이 NFD(자소분리)로
    저장돼, NFC 문자열로는 os.path.exists 가 실패한다. 같은 폴더에서 정규화 비교로 찾는다."""
    if os.path.exists(p):
        return p
    d, name = os.path.split(p)
    d = d or "."
    if os.path.isdir(d):
        want = unicodedata.normalize("NFC", name)
        for f in os.listdir(d):
            if unicodedata.normalize("NFC", f) == want:
                return os.path.join(d, f)
    return p          # 못 찾으면 원본 그대로(아래에서 진단 출력)


def require(p: str, label: str) -> str:
    real = resolve_path(p)
    if os.path.exists(real):
        return real
    print(f"✗ {label} 를 찾지 못했습니다: {p}")
    d = os.path.dirname(p) or "."
    if os.path.isdir(d):
        print(f"  {d}/ 안의 파일:")
        for f in sorted(os.listdir(d)):
            if f.endswith((".csv", ".txt")):
                print(f"    - {f}")
    else:
        print(f"  {d}/ 폴더가 없습니다. 리포 루트에서 실행 중인지 확인하세요 (현재 {os.getcwd()}).")
    raise SystemExit(f"{label} 없음 — 위 목록과 대조해 업로드/경로를 확인하세요.")


def align_matrix_to_corpus(matrix_path: str, corpus_path: str) -> str:
    """관계점수(qrels)를 **실제 입력 corpus 의 id 집합**에 맞춰 정렬한다.

    corpus 버전이 바뀌면(예: v2 → v3, 일부 항목 삭제) qrels 에는 새 corpus 에 없는 id 가
    남는다. gq.main 은 matrix.get(id) 결과를 corpus 존재 여부와 무관하게 multi_positive_ids
    에 넣으므로, 정렬 없이 쓰면 **삭제된 passage 를 정답으로 가리키는** 잘못된 multipos 가 된다.
    여기서 source·doc 둘 다 corpus 에 있는 줄만 남긴 파일을 만들어 그 경로를 돌려준다.

    (전제: 남은 id 의 passage 내용이 그대로여야 CE 점수가 유효하다. v3 는 v2 의 부분집합이라
     이 전제가 성립한다. corpus 가 재인덱싱되었거나 passage 가 바뀌었다면 CE 재채점이 필요하다.)
    """
    corpus_ids = {r["id"] for r in gq.read_csv(Path(corpus_path))}

    kept = dropped = 0
    src_with_pos: set = set()
    out_lines = []
    with open(matrix_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 4:
                continue
            src, _z, doc, grade = parts
            if src in corpus_ids and doc in corpus_ids:
                out_lines.append(line if line.endswith("\n") else line + "\n")
                kept += 1
                src_with_pos.add(src)
            else:
                dropped += 1

    corpus_stem = Path(corpus_path).stem
    aligned = str(Path(matrix_path).with_name(f"{Path(matrix_path).stem}.for_{corpus_stem}.txt"))
    with open(aligned, "w", encoding="utf-8") as w:
        w.writelines(out_lines)

    no_cov = len(corpus_ids - src_with_pos)
    print(f"[정렬] 관계점수를 corpus({corpus_stem}, id {len(corpus_ids):,}개)에 맞춤")
    print(f"  유지 {kept:,}줄 | 삭제 {dropped:,}줄(corpus 에 없는 id 참조)")
    print(f"  → {aligned}")
    if dropped:
        print(f"  corpus 에 없어 정답에서 제외된 passage 참조를 걸러냄(multipos 재매칭 완료)")
    if no_cov:
        print(f"  참고: qrels 에 source 로 안 나오는 corpus passage {no_cov:,}개 → 이들은 단일 정답")
    return aligned


def grade_report(matrix_path: Path, min_score: int) -> None:
    """관계점수 파일의 등급 분포와, min_score 로 positive 가 될 쌍 수를 출력한다."""
    dist: collections.Counter = collections.Counter()
    bad_lines = 0
    with open(matrix_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 4:
                try:
                    dist[int(parts[3])] += 1
                except ValueError:
                    bad_lines += 1
            elif parts:
                bad_lines += 1

    grades = sorted(dist, reverse=True)
    print(f"[관계점수] {matrix_path}")
    print("  등급 분포: " + "  ".join(f"{g}:{dist[g]:,}" for g in grades)
          + (f"  (형식 이상 줄 {bad_lines})" if bad_lines else ""))
    pos = sum(v for g, v in dist.items() if g >= min_score)
    print(f"  --min-score {min_score} → 등급 {min_score} 이상 {pos:,}쌍을 positive(multi_positive_ids)로 사용")
    if not grades:
        print("  ⚠️ 유효한 등급 줄이 없습니다. 파일 경로/형식을 확인하세요.")
    elif min_score > max(grades):
        print(f"  ⚠️ 이 파일의 최고 등급은 {max(grades)} 인데 --min-score 가 {min_score} 입니다 "
              f"→ positive 가 하나도 안 생겨 전부 단일 정답이 됩니다.")


def main() -> None:
    argv = sys.argv[1:]
    present = {a.split("=", 1)[0] for a in argv}
    for flag, val in (("--input-csv", V2_INPUT),
                      ("--output-csv", V2_OUTPUT),
                      ("--matrix-txt", V2_MATRIX)):
        if flag not in present:
            argv += [flag, val]

    # 실제 파싱은 generate_queries.main() 이 하고, 여기선 peek 만 한다.
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument("--input-csv")
    peek.add_argument("--matrix-txt")
    peek.add_argument("--min-score", type=int, default=2)
    known, _ = peek.parse_known_args(argv)

    # NFC/NFD 를 흡수해 실제 존재하는 경로로 바꾼다(입력 CSV·관계점수는 반드시 있어야 함).
    # generate_queries.read_csv 는 정규화를 안 하므로, 여기서 확정해 넘긴다.
    real_input = require(known.input_csv, "입력 코퍼스(--input-csv)")
    real_matrix = require(known.matrix_txt, "관계점수(--matrix-txt)") if known.matrix_txt else None
    argv = _replace_arg(argv, "--input-csv", real_input)

    if real_matrix:
        # 관계점수를 실제 corpus 에 맞춰 정렬(삭제된 id 참조 제거) → multipos 재매칭
        aligned = align_matrix_to_corpus(real_matrix, real_input)
        argv = _replace_arg(argv, "--matrix-txt", aligned)
        grade_report(Path(aligned), known.min_score)
    print()

    sys.argv = [sys.argv[0]] + argv
    gq.main()


def _replace_arg(argv: list, flag: str, value: str) -> list:
    """argv 안의 `flag <old>` 또는 `flag=<old>` 를 `flag <value>` 로 바꾼다."""
    out, i = [], 0
    while i < len(argv):
        a = argv[i]
        if a == flag:
            out += [flag, value]; i += 2
        elif a.startswith(flag + "="):
            out += [flag, value]; i += 1
        else:
            out.append(a); i += 1
    return out


if __name__ == "__main__":
    main()
