# -*- coding: utf-8 -*-
"""
보험용어_정리.txt -> 임베딩 파인튜닝용 corpus CSV 생성기.

블록(빈 줄로 구분) 단위로 파싱하여 (category, subgroup, term, definition) 레코드를 추출한다.
- 섹션 헤더(■)는 category로 사용
- '[...]' / '<...>' 라벨은 하위그룹 또는 법령 표제로 처리
- 한 블록에 'term: def' 라인이 2개 이상이면 각 라인을 개별 엔트리로 분리
- 그 외에는 블록 전체를 하나의 엔트리(여러 줄 정의)로 처리
"""
import csv
import os
import re
import unicodedata

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
SRC = os.path.join(_DATA, "보험용어_정리.txt")
OUT = os.path.join(_DATA, "보험용어_corpus.csv")

# 'term: definition' 시작 라인 (·, 가./나. 등의 접두 허용)
ENTRY_RE = re.compile(r'^(?:[·]\s*)?(?:[가-하]\.\s*)?([^:：\n]{1,45}?)\s*[:：]\s+(.+)$')
# 열거형(1) 2) ① (1) - 등)으로 시작하는 줄은 정의 본문의 연속이지 표제어가 아님
BULLET_START_RE = re.compile(r'^\s*(?:[0-9]+[).]|\([0-9]+\)|[①-⑳]|[-–]|주\s*[0-9]?\))')


def is_entry(line):
    """유효한 'term: def' 표제어 줄인지 검증하여 match 또는 None 반환."""
    if BULLET_START_RE.match(line):
        return None
    m = ENTRY_RE.match(line)
    if not m:
        return None
    term = m.group(1)
    # 괄호가 열리기만 하고 닫히지 않으면 '(예: ...)' 처럼 본문 속 콜론을 오인한 것
    if term.count('(') != term.count(')') or term.count('「') != term.count('」'):
        return None
    return m
LABEL_RE = re.compile(r'^\s*(?:\[[^\]]+\]|<[^>]+>|【[^】]+】)\s*$')
BULLET_RE = re.compile(r'^\s*(?:[0-9]+[).]|[①-⑳]|\([0-9]+\)|[-·※]|주\s*[0-9]?\)|가\.|나\.|다\.|라\.|마\.|바\.|사\.|아\.)')


def clean(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = s.replace("​", "").strip()
    s = re.sub(r'[ \t]+', ' ', s)
    return s


def is_section_header(block_lines):
    return any('■' in ln for ln in block_lines)


def is_decoration(block_lines):
    return all(set(ln.strip()) <= set('━ ') for ln in block_lines) and block_lines


def parse_block(block_lines, category):
    """한 블록에서 (subgroup, term, definition) 레코드 리스트 반환."""
    lines = [clean(ln) for ln in block_lines if clean(ln)]
    if not lines:
        return []

    # ※ 로 시작하는 편집 주석 블록은 제외
    if lines[0].startswith('※'):
        return []

    subgroup = ""
    # 첫 줄이 순수 라벨이면 하위그룹으로 분리
    if LABEL_RE.match(lines[0]):
        label = re.sub(r'^[\[<【]|[\]>】]$', '', lines[0]).strip()
        rest = lines[1:]
        # 라벨 뒤에 'term: def' 라인이 하나라도 있으면 subgroup 취급
        if any(is_entry(x) for x in rest):
            subgroup = label
            lines = rest
        else:
            # 법령 표제 등: 라벨=term, 나머지=definition
            return [(subgroup, label, ' '.join(rest))]

    if not lines:
        return []

    entry_idx = [i for i, ln in enumerate(lines) if is_entry(ln)]

    records = []
    if len(entry_idx) >= 2:
        # 다중 엔트리 블록: 각 entry_start 라인이 새 엔트리 시작
        bounds = entry_idx + [len(lines)]
        for k in range(len(entry_idx)):
            seg = lines[entry_idx[k]:bounds[k + 1]]
            m = is_entry(seg[0])
            term = clean(m.group(1))
            definition = ' '.join([m.group(2)] + seg[1:])
            records.append((subgroup, term, clean(definition)))
    elif len(entry_idx) == 1 and entry_idx[0] == 0:
        m = is_entry(lines[0])
        term = clean(m.group(1))
        definition = ' '.join([m.group(2)] + lines[1:])
        records.append((subgroup, term, clean(definition)))
    else:
        # entry_start 없음 -> 첫 줄을 term 후보로, 나머지를 정의로
        term = clean(re.sub(r'[:：].*$', '', lines[0]))
        definition = ' '.join(lines[1:]) if len(lines) > 1 else lines[0]
        records.append((subgroup, term, clean(definition)))
    return records


def main():
    with open(SRC, encoding='utf-8') as f:
        raw = f.read()

    # 제목부(첫 헤더 이전) 제거
    lines = raw.split('\n')

    # 블록 분할
    blocks, cur = [], []
    for ln in lines:
        if ln.strip() == '':
            if cur:
                blocks.append(cur)
                cur = []
        else:
            cur.append(ln)
    if cur:
        blocks.append(cur)

    category = "미분류"
    records = []  # (category, subgroup, term, definition)
    for b in blocks:
        if is_decoration(b):
            continue
        if is_section_header(b):
            for ln in b:
                if '■' in ln:
                    category = clean(ln.replace('■', ''))
            continue
        # 문서 제목 블록 스킵
        if b[0].startswith('보험용어 정리본'):
            continue
        for sub, term, defi in parse_block(b, category):
            if not term or not defi:
                continue
            records.append((category, sub, term, defi))

    # 동일 표제어·다른 정의 구분용 term_key
    from collections import defaultdict
    term_defs = defaultdict(set)
    for cat, sub, term, defi in records:
        term_defs[term].add(defi)

    seen = set()
    rows = []
    idx = 0
    for cat, sub, term, defi in records:
        # 완전 동일(term+definition) 중복 제거
        key = (term, defi)
        if key in seen:
            continue
        seen.add(key)
        idx += 1
        # 표제어가 여러 정의로 중복되면 카테고리로 구분
        if len(term_defs[term]) > 1:
            term_key = f"{term} ({cat})"
        else:
            term_key = term
        passage = f"{term}: {defi}"
        rows.append({
            "id": f"INS_{idx:04d}",
            "category": cat,
            "subgroup": sub,
            "term": term,
            "definition": defi,
            "passage": passage,
            "term_key": term_key,
            "char_len": len(passage),
        })

    with open(OUT, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=[
            "id", "category", "subgroup", "term", "definition",
            "passage", "term_key", "char_len"])
        w.writeheader()
        w.writerows(rows)

    print(f"총 레코드(passage): {len(rows)}")
    print(f"카테고리 수: {len(set(r['category'] for r in rows))}")
    print(f"평균 길이: {sum(r['char_len'] for r in rows) / len(rows):.0f}자")
    print(f"동일표제어·다른정의 건수: {sum(1 for t, d in term_defs.items() if len(d) > 1)}")
    print(f"출력: {OUT}")


if __name__ == "__main__":
    main()
