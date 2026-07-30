#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
약관 청킹 v5 — v4 + (A)JO 라인앵커링 (B)조 본문 표 추출→마크다운 별도청크 (C)<표N> 중첩표 인식
조/별표/조-내부표를 페이지 인식으로 통합 처리. 표는 마크다운 청크로 분리하고 산문에는 placeholder.
"""
import os, re, csv, json, hashlib, glob, sys, unicodedata, bisect
from collections import Counter
import fitz

def nfc(s): return unicodedata.normalize("NFC", s)
BASE = os.environ.get("POLICY_DIR", ".")

# 제목 안 괄호는 2중까지 받는다. 1중만 받으면 '제4조 (암 통합치료(전액본인부담(비급여포함) 치료) 의 정의)'
# 가 조로 인식되지 않아 직전 조가 통째로 삼키고, 그 조의 표까지 엉뚱한 조에 붙는다(실측 43개 PDF·86개 조).
JO   = re.compile(r'(?m)^\s*제\s*(\d+)\s*조\s*\n?\s*\(\s*'
                  r'((?:[^()]|\((?:[^()]|\([^()]*\))*\)){1,80}?)\s*\)')  # (A) 라인앵커+제목 내부괄호·줄바꿈 허용
GWAN = re.compile(r'(?m)^\s*제\s*(\d+)\s*관\s+([가-힣][가-힣0-9·\s]{1,18})')
# 특약명은 "…특별약관" 으로 끝나기도 하지만 "…특별약관1(중증 비급여 실손의료비)",
# "…특별약관(만12세이하)", "환율 특별약관Ⅱ" 처럼 번호·부제를 달고 나오는 문서가 많다.
# 꼬리형만 인식하면 이런 제목엔 경계가 안 생겨 직전 조(예: 준용규정)가 제목 줄을 본문에 삼키고
# 섹션도 이전 특약명으로 남는다(40개 PDF 실측 70종 누락).
SECL = re.compile(r'(?m)^\s*([^\n]{2,38}?(?:보통약관|특별약관|추가특별약관)'
                  r'(?:\s*[0-9IVXⅠ-Ⅳ]{1,3})?(?:\s*\([^()\n]{2,30}\))?)\s*$')
SECL_TAIL = re.compile(r'(?:보통약관|특별약관|추가특별약관)\s*$')   # 꼬리형(기존 동작 유지 대상)
# 섹션(특약명) 오인 방지: 표 셀에서 흘러나온 텍스트가 "…이 특별약관" 으로 끝나 SECL 에 걸린다.
# 진짜 특약명(담보명)에는 아래 지시어·표문구가 없으므로, 걸리면 섹션 후보에서 제외한다.
# ('%'는 정상 특약명에도 있으므로(예: (1년50%)) 신호에서 뺀다)
SEC_LEAK = re.compile(r'이 특별약관|보험가입금액|지급금액|해당 세부보장|가입후\s*\d.*진단')
# 번호·부제형 전용 가드. 이 형태는 줄바꿈으로 잘린 본문 문장도 걸린다
# ("회사는 이 추가특별약관에 따라 비급여 실손의료비 특별약관1(중증 비급여 실손의료비)").
# 제목엔 안 나오는 서술어·지시어가 있으면 제외한다.
SEC_PROSE = re.compile(r'회사는|합니다|불구하고|포함한|이로 인해|에 따라')
SEC_STRUCT_ST = re.compile(r'^\s*(제\s*\d+\s*[조관항]|[①-⑳]|\d{1,2}\s*[.)]|[가-하]\s*[.)])')
WRAP_CELL = 400    # 셀 하나에 이만큼 넘는 글이 들어있으면 산문 배치용 표틀 의심(격자 모양과 함께 판단)
TABLE_CAP = 20000  # 표 청크 텍스트 캡. 페이지 걸친 표를 행 단위로 병합하면 한 행이 4천자를
                   # 넘기도 해 5,000 에서는 잘렸다(실측 4건). 조 캡과 같은 값으로 맞춘다.
SPAN_MAX = 12000   # 페이지 걸친 표 통짜 유지의 상한(정제본문 norm 기준). 초과 = 조 경계 오확장으로 판단
# 별표 표기는 PDF 마다 [별표1]·【별표1】·<별표1> 에 더해 라벨형([별표-질병관련8],
# [별표-상해및질병관련6.1])까지 섞인다. 숫자형만 인식하면 경계가 안 생겨 직전 조가 부록 전체를
# 삼킨다(실측: 8개 PDF 에서 숫자형 54건 vs 라벨형 849건/198종을 놓쳐 조가 20,000자 캡에서 잘림).
# 번호는 문자열로 다룬다(라벨형은 정수가 아니다) — byeol_no 는 산술에 쓰지 않으므로 안전.
BYEO = re.compile(r'(?m)^\s*[\[【<＜]\s*별표\s*[-–—]?\s*'
                  r'(\d+(?:\.\d+)?|[가-힣A-Za-z][가-힣A-Za-z0-9.]{0,18})\s*[\]】>＞]\s*([^\n(【\[]{0,40})')
def byeol_tag(num):
    """[별표3] / [별표-질병관련8] — 숫자형이면 붙여 쓰고 라벨형이면 하이픈을 살린다."""
    return f"[별표{num}]" if str(num).replace('.','').isdigit() else f"[별표-{num}]"
TOC_DOTS = re.compile(r'[·.]{3,}')   # 목차 줄의 점선 리더("별표1 …지급기준·········· 25")
HANG = re.compile(r'[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]')
SUBT = re.compile(r'(?m)^\s*(\d{1,2}\.\s*[가-힣][^\n]{0,30})')
SUBT_KW = ('장해','부위','등급','급여','지급','신체','관절','골절','화상','질병','부상','신경','기능','수술','손가락','발가락','척추')
# 표 마커: <표1> 뿐 아니라 번호 없는 <표>·<부표> 도 쓰인다. 숫자만 인식하면 '부표'의
# 진짜 이름('보험금을 지급할 때의 적립이율')을 못 찾아 캡션이 조 제목으로 폴백된다.
TABMARK = re.compile(r'[<＜]\s*(부?표)\s*(\d*)\s*[>＞]')                  # (C) <표N>·<표>·<부표> 마커
# 인라인 조 참조("제5조(…)에서 정한…", "형법 제339조(강도강간)의 죄") 판별:
# 헤더 뒤 본문이 조사/연결어로 시작 → 조 정의가 아닌 참조 → 배제. (정상 조 본문은 ①/이/회사/계약자… 로 시작)
REF_START = re.compile(r'^\s*(에서|에게|에|의|을|를|과|와|및|이나|또는|참조|준용)\s')

def load_meta(p):
    return {nfc(r["savedFile"]): {"product_name":r["productName"],"product_code":r["productCode"],
            "category":r["productCategory"],"type":r["productType"]}
            for r in csv.DictReader(open(p,encoding="utf-8-sig"))}
def clause_type(t):
    if "지급하지 않" in t or "면책" in t: return "면책"
    if "지급사유" in t: return "지급사유"
    if "정의" in t: return "정의"
    if "지급" in t and "세부" in t: return "지급세부"
    if "목적" in t: return "목적"
    return "기타"
def norm(s): return re.sub(r'\s+','',s)
def at_line_start(text, pos):
    """그 위치가 줄 첫머리인가 = 진짜 조 제목. 문장 중간의 '…제4조(…) 제2항에도' 인용과 구분."""
    return text[text.rfind('\n',0,pos)+1:pos].strip()==''

# ── 텍스트 정제(줄바꿈 복원·노이즈 제거) — PyMuPDF get_text 원시출력 후처리 ──
_FOOT   = re.compile(r'^\s*\d+\s*/\s*\d+\s*$')          # "20 / 1462"
_PAGEP  = re.compile(r'^\s*p\.\s*\d+\s*$', re.I)         # "p.73"
_PAGENO = re.compile(r'^\s*\d{1,4}\s*$')                 # 단독 페이지번호
_URLLN  = re.compile(r'^\s*\S*\.(?:do|html?|jsp)\b', re.I)
# 이 패턴으로 시작하는 줄은 새 줄 유지(조/관/항/호/번호/기호/표·별표/불릿)
_STRUCT = re.compile(r'^\s*(제\s*\d+\s*[조관항]|[①-⑳]|\d{1,2}\s*[.)]|\(\s*\d{1,2}\s*\)|[가-하]\s*[.)]|[<【\[]|▶|◦|○|·|-\s|【)')
_ENDPAT = re.compile(r'(니다|습니다|다\.|요\.|음|함|것|호|목|[.:;!?)”』」】\]])\s*$')

def _noise(s):
    # 단독 숫자줄(_PAGENO)은 여기서 판단하지 않는다 — 앞뒤 문맥을 봐야 하므로 clean_body 에서 처리.
    return bool(_FOOT.match(s) or _PAGEP.match(s) or _URLLN.match(s))

def _drop_page_numbers(lines):
    """단독 숫자줄(페이지번호) 제거 — 단, 앞뒤가 한글 문장이면(문장 사이 값) 유지한다.
    보수적: 콘텐츠 손실 0. 페이지 경계·빈줄·구조줄에 인접한 단독 숫자만 페이지번호로 보고 지운다."""
    out=[]
    for i, s in enumerate(lines):
        if _PAGENO.match(s):
            prev = lines[i-1] if i > 0 else ''
            nxt  = lines[i+1] if i+1 < len(lines) else ''
            between_text = bool(re.search(r'[가-힣]$', prev) and re.match(r'[가-힣]', nxt))
            if not between_text:                  # 문장 사이가 아니면 페이지번호로 보고 제거
                continue
        out.append(s)
    return out

def clean_body(text, hard_starts=None):
    """페이지 푸터·페이지번호·빈 줄 제거 + 문단 재조립(단어 중간 줄바꿈 복원).
    조/항/호/표 시작 패턴 앞에서는 개행을 유지해 구조를 보존한다.

    hard_starts: 이 문자열과 정확히 같은 줄은 앞줄과 잇지 않는다(표 셀 경계 보존).
    표 셀은 종결부호로 끝나지 않아('…80%에 해당하는 금액') 재조립이 다음 행을 그대로
    이어붙여 행 경계가 사라진다(실측: '…80%에 해당하는 금액통원(외래제비용,…').
    표 clip 의 줄 목록을 넘기면 그 경계를 지킨다."""
    lines=[ln.strip() for ln in text.split('\n') if ln.strip() and not _noise(ln.strip())]
    lines=_drop_page_numbers(lines)
    res=[]
    for s in lines:
        if not res or _STRUCT.match(s) or _ENDPAT.search(res[-1]) or (hard_starts and s in hard_starts):
            res.append(s); continue
        prev=res[-1]                              # 미종결 줄 → 다음 줄 이어붙임
        sep=' ' if (prev[-1:].isascii() and prev[-1:].isalnum() and s[:1].isascii() and s[:1].isalnum()) else ''
        res[-1]=prev+sep+s
    return '\n'.join(res)

def unwrap_section(text, mstart, mend):
    """줄바꿈된 특약명 복원. 매칭줄(특별약관 꼬리)에서 위로 올라가 앞부분을 붙인다.
    번호 접두사(28-1-37.) 줄을 만나면 그게 제목 시작이므로 포함하고 멈춘다."""
    parts=[text[mstart:mend].strip()]
    end=text.rfind('\n',0,mstart)
    for _ in range(4):
        if end<=0: break
        st=text.rfind('\n',0,end)+1
        line=text[st:end].strip()
        if not line: break                        # 빈 줄 → 제목 이전
        if re.match(r'^\d+(?:-\d+)*\.',line):      # 번호 시작 = 제목 첫 줄
            parts.insert(0,line); break
        if _STRUCT.match(line): break              # 다른 구조 시작 → 제목 아님
        parts.insert(0,line); end=st-1
    return re.sub(r'\s+',' ',' '.join(parts)).strip()

# 표형 조의 행 머리("(1)", "(1) 상해급여" 처럼 줄 하나를 통째 차지하는 행키).
# 문장 속 참조("… (1)상해급여 제1항에 따라")는 줄 전체를 차지하지 않아 걸리지 않는다.
ROWKEY = re.compile(r'(?m)^\s*\(\s*\d{1,2}\s*\)\s*(?:[가-힣][가-힣0-9()·\s]{0,18})?\s*$')

def table_rows(body, min_rows=2, min_len=40):
    """페이지 걸친 '표형' 조 본문을 행 단위로 분할한다(STC: row = chunk, header 반복).

    반환 [(행키, 헤더, 행본문)…] 또는 None(표형이 아님 → 호출측에서 항 분할로 처리).
    헤더 = 첫 행키 앞부분(도입 산문 + 표 제목행)이며 모든 행 청크에 반복해 붙인다.
    행키가 2개 미만이면 표로 보지 않는다(①②③ 산문 조가 대부분이라 오분할을 막는다)."""
    ms=[m for m in ROWKEY.finditer(body)]
    if len(ms)<min_rows: return None
    head=body[:ms[0].start()].strip()
    out=[]
    for i,m in enumerate(ms):
        e=ms[i+1].start() if i+1<len(ms) else len(body)
        seg=body[m.start():e].strip()
        if len(norm(seg))<min_len: continue          # 행키만 있고 내용 없는 줄 skip
        out.append((re.sub(r'\s+',' ',m.group(0)).strip(), head, seg))
    return out if len(out)>=min_rows else None

def cell(c): return re.sub(r'\s*\n\s*',' / ',c).strip() if c else ""
def _flat_nested_head(rows):
    """평탄화된 중첩표의 '가짜 머리글' 첫 행인가 — 격자 모양으로 판정.

    바깥 표의 셀 하나에 안쪽 표 전체가 담기면 안쪽 행들이 그만큼 오른쪽으로 밀려
    선행 열이 전부 비게 된다. '행0 은 앞쪽 열이 채워졌는데 나머지 행 전부는 그 열이 비었고,
    반대로 뒤 행들이 값을 갖는 열에는 행0 이 비어 있는' 모양이 중첩 평탄화의 직접 증거다.

    텍스트 대조로 판정하면 안 된다 — 행0 은 PDF reading-order 라 열 방향으로 인터리브돼
    뒤 행들과 배열이 어긋난다(실측 일치율 0.56 으로 감지 실패).
    뒤 조건('데이터 열에 행0 이 비어 있음')은 병합셀 표를 오탐하지 않기 위한 것이다
    (예: '상해급여|입원|80%' / '  |통원|60%' 는 행0 이 데이터 열을 채우므로 제외)."""
    if len(rows)<3: return False
    ncol=max(len(r) for r in rows)
    if ncol<3: return False                                  # 최소 3열이라야 밀림이 성립
    lead=[i for i in range(ncol)
          if rows[0][i].strip() and all(not r[i].strip() for r in rows[1:])]
    if not lead: return False
    data=[i for i in range(ncol) if any(r[i].strip() for r in rows[1:])]
    if not data or any(rows[0][i].strip() for i in data): return False   # 병합셀 표 배제
    if not any(sum(1 for c in r if c.strip())>=2 for r in rows[1:]): return False  # 뒤 행이 실제 표
    # 크기 조건 — 중첩 평탄화면 안쪽 표 '전체'가 바깥 셀 하나에 텍스트로 들어가므로 행0 이 압도적으로 크다.
    # 이게 없으면 머리글과 데이터의 열 정렬이 어긋난 정상 표를 중첩으로 오인한다
    # (실측 p156: 행0='기 간|지 급 이 자' 3자가 1·3열, 데이터는 0·2열 → 격자 모양만으로는 구분 불가).
    head=re.sub(r'[\s|/]+','',''.join(rows[0]))
    rest=re.sub(r'[\s|/]+','',''.join(c for r in rows[1:] for c in r))
    return len(rest)>=60 and len(head)>=len(rest)*0.6

def table_md(rows):
    rows=[[cell(c) for c in r] for r in rows if any(x and x.strip() for x in r)]
    if not rows: return None
    ncol=max(len(r) for r in rows); rows=[r+['']*(ncol-len(r)) for r in rows]
    # 표 안의 표는 바깥 표의 셀 격자를 물려받아 '전부 빈 열'과 캡션만 있는 선두 행이 붙는다.
    # (실측: '| | 합니다.) ＜표1> 통원항목별 공제금액 | |' → 다음 행이 진짜 머리글 '항 목|공제금액')
    keep=[i for i in range(ncol) if any(r[i] for r in rows)]
    if keep and len(keep)<ncol:
        rows=[[r[i] for i in keep] for r in rows]; ncol=len(keep)
    label=""
    if _flat_nested_head(rows):                        # 중복 첫 행 제거 → 안쪽 표 머리글이 헤더가 되도록
        label=next((c for c in rows[0] if c.strip()), "").strip()[:30]
        rows=rows[1:]
        ncol=max(len(r) for r in rows); rows=[r+['']*(ncol-len(r)) for r in rows]
        keep=[i for i in range(ncol) if any(r[i] for r in rows)]   # 밀려 있던 빈 선행 열 재정리
        if keep and len(keep)<ncol:
            rows=[[r[i] for i in keep] for r in rows]; ncol=len(keep)
    while ncol>=2 and len(rows)>2 and sum(bool(c) for c in rows[0])<=1 and any(rows[1]):
        # 캡션 행 제거 → 머리글이 첫 행이 되도록. 버리기 전에 라벨로 남긴다 —
        # 중첩표의 바깥 셀에는 표 이름이 들어 있어(실측 '<예시안내> 동일한 뇌졸중의 …')
        # 그냥 버리면 표 청크가 무슨 표인지 알 수 없게 된다.
        if not label:
            label=next((c for c in rows[0] if c.strip()), "").strip()[:40]
        rows=rows[1:]
    if len(rows)<2: return None
    hdr=rows[0]; md=["| "+" | ".join(hdr)+" |","| "+" | ".join(["---"]*ncol)+" |"]
    for r in rows[1:]: md.append("| "+" | ".join(r)+" |")
    return "\n".join(md), len(rows)-1, hdr, rows, label
def md_rows(hdr, body):
    n=len(hdr); return "\n".join(["| "+" | ".join(hdr)+" |","| "+" | ".join(["---"]*n)+" |"]+["| "+" | ".join(r)+" |" for r in body])
def tok(rows, first=True, minlen=4):
    """표의 첫(또는 마지막) '찾을 만한' 셀 토큰. 본문에서 표 영역을 찾아 지우는 기준점.
    minlen 이 크면 짧은 머리글 셀('기 간' 3자)을 건너뛰어 제거 시작점이 뒤로 밀리고
    그 셀이 산문에 잔류한다 → 짧은 토큰도 따로 뽑아 둔다(build 에서 더 앞선 매치를 채택)."""
    seq=rows if first else rows[::-1]
    for r in seq:
        for c in (r if first else r[::-1]):
            c=(c or "").strip().split("\n")[0].strip()
            if len(c)>=minlen: return c
    return ""

def last_cell(rows):
    """표의 마지막 '내용 있는' 셀 전체. 표 끝 위치를 찾는 전용 토큰.

    tok(first=False) 은 셀의 첫 줄만 잘라 쓰기 때문에(split("\n")[0]) 매칭 대상이 부실해
    표 끝을 못 찾고 clip 길이 근사로 떨어진다 → 근사가 길면 앞서 넣은 placeholder 를 잘라먹고,
    짧으면 표 꼬리가 산문에 잔류한다(실측: '(의약분업 예외지역…)' 잔류).
    셀 전체를 쓰고 find_norm_span 으로 매칭하면 ' / ' 치환과 무관하게 끝을 특정할 수 있다."""
    for r in rows[::-1]:
        for c in r[::-1]:
            c=(c or "").strip()
            if len(re.sub(r'[\s/]+','',c))>=6: return c
    return ""

def tab_start(body, t, rel):
    """본문에서 표가 시작하는 위치.

    표의 '첫 셀'(first2)을 우선 앵커로 쓴다. 긴 토큰(first)만 쓰면 그게 두 번째 이후 셀이라
    앞 머리글 셀이 산문에 잔류하고("기 간"), 반대로 둘 중 '더 앞선 매치'를 쓰면 그 낱말이
    바로 앞 산문에도 나올 때 시작점이 앞으로 밀린다(실측: 표의 '공제금액'이
    "‘통원항목별 공제금액’을 뺀 금액" 산문에 먼저 등장 → 캡션 창이 따옴표 중간에서 잘림).
    첫 셀을 못 찾을 때만 긴 토큰으로 폴백한다."""
    for tk in (t.get("first2"), t.get("first")):
        if not tk: continue
        p=body.find(tk, max(0, rel-60))
        if p>=0: return p
        p,_=find_norm_span(body, tk, max(0, rel-60))   # ' / ' 치환 흡수(정확 일치 실패 시)
        if p>=0: return p
    return -1

# 표추출 대상 페이지 프리필터(비용 절감)
def tabby(t): return ("별표" in t) or TABMARK.search(t) or "공제금액" in t or "지급률" in t or "보상금액" in t or ("구분" in t and "금액" in t)

def extract(doc):
    parts=[]; offs=[]; ptx=[]; cur=0
    for pi in range(len(doc)):
        t=doc[pi].get_text(); parts.append(t); ptx.append(t); offs.append(cur); cur+=len(t)+1
    return "\n".join(parts), offs, ptx

def is_two_col(page):
    """이 페이지가 2단 조판인가 — 본문 블록의 좌우 분포로 판정.

    전폭 머리말·꼬리말이 있어도 흔들리지 않도록 '중앙을 가로지르는 블록'의 비율로 본다.
    전량 실측: 312개 중 2단 위주 92개(46,833p) · 혼재 63개 — 한 PDF 안에서도 페이지마다
    조판이 달라서 문서 단위가 아니라 페이지 단위로 판정해야 한다."""
    try:
        W=page.rect.width; mid=W/2
        bl=[b for b in page.get_text("blocks") if b[4].strip() and (b[3]-b[1])>12]
    except Exception:
        return False
    if len(bl)<4: return False
    L=sum(1 for b in bl if b[2]<=mid+12)
    R=sum(1 for b in bl if b[0]>=mid-12)
    S=sum(1 for b in bl if b[0]<mid-12 and b[2]>mid+12)
    return L>=2 and R>=2 and S<=len(bl)*0.25

def collect_tables(doc, offs, ptx, TOP=0.20, BOT=0.82, XTOL=8):
    """페이지별 격자 표 추출 → 페이지 경계로 끊긴 조각 병합 → 표 레코드.

    한 표가 페이지를 넘으면 PyMuPDF 는 페이지마다 별개의 표로 준다. 머리글만 남은 1행 조각은
    table_md 가 버려(2행 미만) 표 이름이 통째로 사라진다 — 표 안의 표('<표1> 통원항목별 공제금액')가
    특히 그렇다(머리글 '항 목|공제금액' 만 앞 페이지, 본문 2행은 다음 페이지).
    같은 x-범위·같은 열 수로 다음 페이지 상단에 이어지는 조각은 한 표로 합친다.
    """
    # 프리필터(tabby) 제거 — 모든 페이지를 씨앗으로 둔다.
    # 키워드 프리필터는 표가 있는 페이지의 38%를 차단했다(실측 267p: 표 보유 71p 중 27p 미추출).
    # '기 간|지 급 이 자' 부표, '보장종목|보상하는 내용', '용 어|정 의' 처럼 키워드에 안 걸리는
    # 핵심 표가 통째로 빠지고, 산문으로 남아 clean_body 재조립에 뭉개졌다.
    # find_tables 자체는 이 표들을 원본과 동일하게 뽑아낸다 — 문제는 호출되지 않은 것뿐이었다.
    seeds=set(range(len(ptx)))
    cand=sorted({p for pi in seeds for p in (pi-1,pi,pi+1) if 0<=p<len(ptx)})
    frags=[]
    for pi in cand:
        try: found=doc[pi].find_tables().tables
        except Exception: found=[]
        h=doc[pi].rect.height or 1
        w=doc[pi].rect.width or 1
        two=is_two_col(doc[pi]); mid=w/2
        for tb in found:
            # 행 텍스트와 함께 '셀 x범위'도 담는다. 페이지에 걸친 표는 페이지마다 열 수가 달라
            # (중첩표 흡수 여부) 인덱스로는 열을 맞출 수 없고 x좌표로 정렬해야 한다.
            ext=tb.extract(); rows=[]; rowsx=[]
            try: trows=list(tb.rows)
            except Exception: trows=[]
            for k,r in enumerate(ext):
                if not any(x and str(x).strip() for x in r): continue
                rows.append(r)
                cs=trows[k].cells if k<len(trows) else []
                rowsx.append([(c[0],c[2]) if c else (0.0,0.0) for c in cs])
            if not rows: continue
            try: clip=doc[pi].get_text(clip=tb.bbox)
            except Exception: clip=""
            b=tb.bbox
            # 단 번호. 2단 페이지에서만 0(왼쪽)/1(오른쪽)을 매기고, 그 외에는 -1(전폭)이라
            # 단일 단 문서는 기존 연결 규칙을 그대로 탄다.
            col=-1
            if two:
                if b[2]<=mid+XTOL: col=0
                elif b[0]>=mid-XTOL: col=1
            frags.append(dict(page=pi,bbox=tuple(b),h=h,rows=rows,rowsx=rowsx,clip=clip,col=col,
                              seed=pi in seeds,ncol=max(len(r) for r in rows)))
    # 읽기 순서로 정렬한다 — 2단은 왼쪽 단을 위에서 아래로 다 읽고 오른쪽 단으로 넘어간다.
    frags.sort(key=lambda f:(f['page'], max(f['col'],0), f['bbox'][1]))
    same_x=lambda a,b: abs(a['bbox'][0]-b['bbox'][0])<=XTOL and abs(a['bbox'][2]-b['bbox'][2])<=XTOL
    same_w=lambda a,b: abs((a['bbox'][2]-a['bbox'][0])-(b['bbox'][2]-b['bbox'][0]))<=XTOL*3
    used=[False]*len(frags); tabs=[]
    for i,f in enumerate(frags):
        if used[i]: continue
        used[i]=True; chain=[f]
        while True:
            a=chain[-1]
            # a 아래에 같은 폭의 다른 조각이 남아 있으면 a 는 그 페이지의 마지막이 아니다 → 이어붙이지 않음
            if any(not used[k] and g['page']==a['page'] and g['bbox'][1]>a['bbox'][1] and same_x(a,g)
                   for k,g in enumerate(frags)): break
            # ncol 일치를 요구하지 않는다. 바깥 표의 한 행이 여러 페이지에 걸치면 페이지마다
            # 중첩표 흡수 여부에 따라 열 수가 흔들려(실측: 보장종목 표가 2열↔5열 번갈아) 체인이 끊기고,
            # 조각들은 nrow=1·거대셀이라 is_layout_frame 에 걸려 전부 버려졌다.
            # 같은 x-범위 + 다음 페이지 상단이라는 조건만으로도 연속 표를 특정하기 충분하다.
            top=lambda g: g['bbox'][1]<=g['h']*TOP
            if a['col']>=0:
                # 2단 페이지: 읽기 순서가 '왼쪽 단 ↓ → 오른쪽 단 ↑ → 다음 페이지 왼쪽 단'이다.
                # 페이지 단위로만 이으면 왼쪽 단 하단에서 끊긴 표가 오른쪽 단 상단의 머리글 없는
                # 고아 조각으로 남는다(실측 p1063: '(전액본인부담(비급여포함)치료)|수술' 로 시작).
                if a['bbox'][3] < a['h']*BOT: break        # 단 하단까지 안 닿으면 그 표는 거기서 끝
                if a['col']==0:
                    nxt=next((k for k,g in enumerate(frags)
                              if not used[k] and g['page']==a['page'] and g['col']==1
                              and top(g) and same_w(a,g)), None)
                else:
                    nxt=next((k for k,g in enumerate(frags)
                              if not used[k] and g['page']==a['page']+1 and g['col']==0
                              and top(g) and same_w(a,g)), None)
            else:
                nxt=next((k for k,g in enumerate(frags)
                          if not used[k] and g['page']==a['page']+1
                          and same_x(a,g) and top(g)), None)
            if nxt is None: break
            used[nxt]=True; chain.append(frags[nxt])
        if not any(c['seed'] for c in chain): continue   # 이웃 페이지에서만 온 표는 버린다
        r=table_md(merge_chain_rows(chain))   # 열 x정렬 병합 + 선행 빈 열 이월
        if not r: continue
        md,nbody,hdr,rows,label=r
        key=tok(rows,True)
        # 표 위치(off). 첫 셀 문자열을 그 페이지 텍스트에서 찾는데, 셀 안 줄바꿈이 ' / ' 로
        # 치환돼 있어 정확 일치가 실패하는 일이 잦다. 그러면 idx=-1 → 페이지 맨 앞이 되고,
        # 표가 조 span 밖으로 떨어져 어느 조에도 배정되지 못한 채 폐기된다
        # (실측: '보장 / 종목' 머리글의 10페이지 병합표 등 54개 중 7개가 미배정).
        # → 정확 일치 실패 시 공백·'/' 무시 매칭으로 폴백한다.
        # 표 위치(off)는 bbox 로 뽑은 실제 텍스트(clip)의 첫 줄로 잡는다.
        # 첫 셀 문자열로 찾으면 짧고 흔한 머리글이 페이지 내 다른 곳(조 제목 등)에 먼저 걸린다
        # (실측: '보장 / 종목' 이 '제1조(보장종목)' 에 매칭돼 표가 415자 앞으로 밀리고,
        #  그 결과 조 span 밖으로 떨어져 어느 조에도 배정되지 못한 채 폐기됐다).
        # 표의 시작·끝을 '좌표(clip)' 로 확정한다. 첫 페이지 조각의 clip 시작 ~ 마지막 조각의 clip 끝.
        # 셀 문자열 매칭으로 경계를 추정하던 방식은 케이스마다 깨졌다(실측 6회 회귀:
        # 머리글 잔류 / 앞당김 / 구간 폭주 / 절반만 제거). clip 은 실제 표 영역의 텍스트라 추정이 아니다.
        pi=chain[0]['page']; pz=chain[-1]['page']
        s0,_e0=locate_clip(ptx[pi], chain[0].get('clip'))
        _sz,ez=locate_clip(ptx[pz], chain[-1].get('clip'))
        if s0<0 and key:                                   # 폴백: 첫 셀 문자열
            s0=ptx[pi].find(key)
            if s0<0: s0=find_norm_span(ptx[pi], key)[0]
        soff=offs[pi]+(s0 if s0>=0 else 0)
        eoff=(offs[pz]+ez) if ez>0 else -1
        tabs.append(dict(off=soff,eoff=eoff,md=md,nbody=nbody,hdr=hdr,rows=rows,
                         first=key,first2=tok(rows,True,minlen=2),last=tok(rows,False),last2=last_cell(rows),label=label,
                         clip="".join(c['clip'] for c in chain),npage=len(chain),
                         pages=(chain[0]['page']+1, chain[-1]['page']+1),
                         cellmax=max((len(c) for r in rows for c in r), default=0)))
    return sorted(tabs,key=lambda x:x['off'])

def sec_bounds(text):
    """섹션(특약명) 경계 목록.

    꼬리형('…특별약관')은 기존과 동일하게 그대로 채택한다.
    번호·부제형('…특별약관1(중증 …)')은 본문 문장이 줄바꿈으로 잘려 같은 모양이 되는 경우가 있어
    (1) 구조 표지로 시작하지 않고 (2) 서술어가 없고 (3) 400자 안에 제N조가 뒤따를 때만 채택한다.
    (3) 은 목차 줄(제목만 나열되고 조가 없음)을 걸러낸다.
    """
    out=[]
    for m in SECL.finditer(text):
        nm=unwrap_section(text,m.start(1),m.end(1))
        if SEC_LEAK.search(nm): continue
        if not SECL_TAIL.search(m.group(1)):                     # 번호·부제형만 추가 검증
            if SEC_STRUCT_ST.match(m.group(0)) or SEC_PROSE.search(nm): continue
            if not JO.search(text[m.end():m.end()+400]): continue
        out.append((m.start(),'sec',nm))
    return out

def jo_ok(text, pos, bstart, num, body):
    """이 JO 매칭이 진짜 조인가. 아니면 문장 속 인용·목차 줄·외부 법률 조문이다."""
    # '약관을 쉽게 이용할 수 있는 방법' 안내표의 색인 항목 배제.
    # 진짜 조가 아니라 참조 목록이라 본문 첫 줄이 유튜브 URL(뒤이어 p.NN)이고,
    # 그대로 두면 뒤따르는 안내문 전체를 본문으로 삼킨다(실측 13,543자).
    fl=next((s for s in (ln.strip() for ln in body.split('\n')) if s), '')
    if _URLLN.match(fl): return False
    n=len(norm(body))
    # 짧은 조: 줄 첫머리(진짜 조 제목)이고 본문 20자 이상이면 유지.
    # 목차 나열과 문장 속 인용은 계속 배제 → 준용규정·관할법원 등 단문 조 보존.
    # 길이는 반드시 '정제 후' 기준 — 목차 줄의 점선(····)·페이지번호가 raw 에선 20자를
    # 넘겨 통과해버린다(정제 후엔 "청약철회" 4자 따위만 남음).
    if n<120 and not (n>=20 and at_line_start(text,pos)
                      and len(norm(clean_body(body)))>=20): return False
    if REF_START.match(body): return False              # (A') 인라인 참조 배제
    if int(num)>70: return False                        # (A'') 외부 법률 조문(상법/민법/형법 등) 배제
    return True

def parse(text, md):
    # 조 경계는 2단계로 정한다.
    #   1단계: 인접 후보로 임시 본문을 만들어 진짜 조인지 판정
    #   2단계: 채택된 경계로만 본문을 확정
    # 예전엔 모든 JO 매칭을 경계로 깔고 나중에 걸렀다. 그러면 줄바꿈 때문에 줄 첫머리에 온
    # 인용("제5 조(보험가입금액 한도 등)에서 정한 …")이 청크로는 안 만들어져도 경계로는 남아
    # 앞 조 본문을 자르고, 잘린 뒤쪽은 어느 청크에도 안 들어가 사라졌다(실측 1개 PDF 본문의 12.5%).
    raw=[(m.start(), text.find(')',m.start())+1, m.group(1), re.sub(r'\s+',' ',m.group(2)).strip())
         for m in JO.finditer(text)]
    secs=sec_bounds(text)
    gws =[(m.start(),'gwan',m.group(1),re.split(r'제\s*\d',re.sub(r'\s+',' ',m.group(2)))[0].strip()) for m in GWAN.finditer(text)]
    # 목차의 별표 줄(점선 리더 + 페이지번호)은 경계에서 제외 — 본문 별표만 경계로 삼는다
    bys =[(m.start(),'by',m.group(1),t) for m in BYEO.finditer(text)
          for t in [re.sub(r'\s+',' ',m.group(2)).strip()] if not TOC_DOTS.search(t)]
    # 1단계 — 임시 경계(모든 조 후보 + 섹션/관/별표)로 후보별 본문을 만들어 판정
    other=[b[0] for b in secs+gws+bys]
    tmp=sorted([p for p,*_ in raw]+other)
    jos=[]
    for pos,bstart,num,title in raw:
        i=bisect.bisect_right(tmp,pos)
        nxt=tmp[i] if i<len(tmp) else len(text)
        if jo_ok(text,pos,bstart,num,text[bstart:nxt]):
            jos.append((pos,'jo',num,title))
    bounds=sorted(jos+secs+gws+bys,key=lambda x:x[0]); starts=[b[0] for b in bounds]
    active=[(p,r[0]) for p,k,*r in bounds if k=='sec' and JO.search(text[p:p+400])]
    def cur_sec(pos):
        s=md.get("product_name","")
        for ap,nm in active:
            if ap<=pos: s=nm
            elif ap>pos: break
        return s
    gpos=[(p,r[0],r[1]) for p,k,*r in bounds if k=='gwan']
    sec_starts=[ap for ap,_ in active]
    def cur_gwan(pos):
        # 관은 특약(섹션) 안에서만 유효하다. 섹션이 바뀌면 리셋해야 앞 특약의 '제N관 분쟁의 조정 등'이
        # 다음 특약 제1조에 따라붙지 않는다(관 없이 조만 나열하는 특약이 많아 8000자 창만으로는 못 막음).
        i=bisect.bisect_right(sec_starts,pos)-1
        floor=sec_starts[i] if i>=0 else -1
        g=None
        for gp,num,nm in gpos:
            if floor<=gp<=pos and pos-gp<8000: g=f"제{num}관 {nm}"
            elif gp>pos: break
        return g
    jos_out=[]; by_out=[]
    for i,(pos,kind,*rest) in enumerate(bounds):
        nxt=starts[i+1] if i+1<len(starts) else len(text)
        if kind=='jo':
            # 2단계 — 채택된 경계로만 본문 확정. 버려진 인용 경계는 앞 조 본문에 흡수된다.
            bstart=text.find(')',pos)+1; body=text[bstart:nxt]
            num,title=rest
            jos_out.append(dict(section=cur_sec(pos),gwan=cur_gwan(pos),jo_no=int(num),jo_title=title,
                                clause_type=clause_type(title),start=bstart,end=nxt,body=body))
        elif kind=='by':
            num,title=rest; by_out.append((pos,nxt,num,title,cur_sec(pos)))   # 라벨형 별표가 있어 문자열 유지
    return jos_out, by_out

def byeol_text_chunks(text, s, e, num, title, sec, body=None):
    """별표 1개의 산문 → 텍스트 청크(무테두리 큰 별표는 부위/항목 하위표로 분할).

    body 를 주면 그것을 쓴다 — 표가 섞인 별표에서 표 영역만 placeholder 로 치환한 산문.
    (표가 있으면 표 청크만 만들고 산문을 통째로 버리던 동작 때문에 별표1 장해분류표의
     총칙·정의부 같은 본문이 사라졌다. 실측: 별표 원문 27,288자 중 17,442자 소실.)"""
    out=[]; body=clean_body(text[s:e] if body is None else body)
    if len(norm(body))<60: return out
    if not title.strip():
        for ln in text[s:s+220].split("\n")[1:]:
            ln=ln.strip()
            if not ln: continue
            if len(ln)<=22 and not re.match(r'(회사|[①-⑳*·\-○◦]|제\s*\d|약관|보험)',ln): title=re.sub(r'\s+',' ',ln)
            break
    cap=f"{byeol_tag(num)} {title}".strip()
    subs=[m.start() for m in SUBT.finditer(body) if any(k in m.group(1) for k in SUBT_KW)]
    if len(subs)>=3 and len(norm(body))>800:
        for j,sp in enumerate(subs):
            ep=subs[j+1] if j+1<len(subs) else len(body)
            seg=body[sp:ep].strip()
            if len(norm(seg))<40: continue
            out.append(dict(kind="byeol",byeol_no=num,title=title,section=sec,sub=j+1,is_table=False,
                            cap=f"{cap} · {re.sub(chr(92)+'s+',' ',seg[:24])}",body=seg[:3000]))
    else:
        out.append(dict(kind="byeol",byeol_no=num,title=title,section=sec,sub=0,is_table=False,cap=cap,body=body[:4000]))
    return out

def find_caption(body, rel):
    """표 앞쪽 <표N>·<표>·<부표> 마커의 표 이름 추출(따옴표 속 이름 우선, 아니면 조사·기호 제거)"""
    pre=body[max(0,rel-150):rel]
    m=list(TABMARK.finditer(pre))
    if not m: return ""
    last=m[-1]; after=pre[last.end():]
    q=re.search(r"[‘’“”'\"]([^‘’“”'\"]{2,30})[‘’“”'\"]", after)
    if q: name=q.group(1).strip()
    else:
        after=re.sub(r"^[\s의에은는이가을를와과,·:]+","",after)          # 앞 조사/기호 제거
        name=re.sub(r'\s+',' ',after).strip()[:24]
    # 창이 따옴표 중간에서 끊기면 짝 없는 따옴표가 남는다 → 제거(캡션이 '‘통원항목별' 처럼 되는 것 방지)
    name=name.strip("‘’“”'\" ").strip()
    return f"<{last.group(1)}{last.group(2)}> {name}".strip()

def _norm_map(s):
    """공백·'/' 를 뺀 문자열과 각 문자의 원본 인덱스. 정규화 매칭 결과를 원본 위치로 되돌리는 용도."""
    out=[]; idx=[]
    for i,ch in enumerate(s):
        if ch.isspace() or ch=='/': continue
        out.append(ch); idx.append(i)
    return ''.join(out), idx

def find_norm_span(body, token, from_pos=0):
    """공백·'/' 를 무시하고 token 의 (시작, 끝) 원본 인덱스를 찾는다. 실패 시 (-1,-1).

    표 셀은 cell() 에서 줄바꿈이 ' / ' 로 치환돼 본문 원문과 글자가 어긋난다
    (실측: 표 앵커 탐색 실패 91건). 정확 일치가 실패했을 때의 폴백."""
    nb, idx = _norm_map(body)
    nt = re.sub(r'[\s/]+', '', token or '')
    if not nt: return (-1, -1)
    lo = bisect.bisect_left(idx, from_pos)
    p = nb.find(nt, lo)
    if p < 0: return (-1, -1)
    return (idx[p], idx[p+len(nt)-1]+1)

def merge_chain_rows(chain):
    """페이지에 걸친 표 조각들을 하나의 격자로 합친다(열은 x좌표로 정렬, 선행 빈 열은 이월).

    페이지마다 열 수가 다르다(실측: 같은 표가 p50=2열, p51=5열, p52=2열 — 중첩표 흡수 탓).
    인덱스로 맞추면 어긋나므로 첫 조각의 열 x범위를 기준으로 삼고, 각 조각의 셀을
    '겹침이 가장 큰 기준 열'에 넣는다(p51 의 (91,99)(99,178)(178,552) 는 모두 기준 열1 로 병합).

    이어지는 페이지는 행 머리(보장종목 등)가 비어 있는데, 실제로는 직전 행의 값이 이어지는
    것이다(실측 p51: 왼쪽 두 열이 비었지만 내용상 '(1) 상해급여' 의 연속).
    → 그 행에서 '첫 비어있지 않은 열' 앞의 빈 열만 직전 행에서 이월한다.
      (모든 빈 칸을 채우면 관계없는 값이 번지므로 선행 열로 한정한다.)"""
    # 기준 열 = 첫 조각에서 '실제 열이 가장 많은' 행. 길이가 아니라 유효 범위 개수로 센다.
    # 병합셀 행은 자리만 채운 (0,0) 더미를 달고 오는데(실측: 중첩표 머리행이
    # [(383,707),(0,0),(0,0),(0,0),(0,0)]), 길이로 고르면 이 행이 기준이 되고
    # 폭 383~707 짜리 열 하나가 아래 행의 모든 셀을 흡수해 표가 1열로 뭉개진다.
    # x 는 '조각 왼쪽 끝' 기준의 상대값으로 본다. 2단 조판에서 이어지는 조각은 다른 단에 있어
    # 절대 x 범위가 겹치지 않는다(실측 p1063: 왼쪽 단 51~362, 오른쪽 단 397~709). 절대값으로
    # 맞추면 오른쪽 단 셀이 전부 마지막 열로 뭉친다.
    ok=lambda cx,dx:[(a-dx,b-dx) for a,b in cx if b-a>1]
    ref=None; best=0
    for c in chain:
        dx=c['bbox'][0]
        for cx in c.get("rowsx") or []:
            v=ok(cx,dx)
            if len(v)>best: best=len(v); ref=v
        if ref: break
    if not ref:                                       # 좌표가 없으면 기존 방식(그대로 이어붙임)
        return [r for c in chain for r in c["rows"]]
    n=len(ref)
    out=[]; newfrag=[]; carryok=[]   # newfrag[i]: 그 행이 '이어지는 페이지 조각'의 첫 행인가
                                     # carryok[i]: 그 행이 '직전 페이지 행의 연속'일 수 있는가
    for fi,c in enumerate(chain):
        # 연속행 후보는 '이어지는 조각의 머리 없는 선행 행들'뿐이다. 조각 안에서 행키가 한 번
        # 나오면 그 뒤의 빈 선행 열은 페이지 연속이 아니라 그냥 병합셀(rowspan)이다.
        # 이걸 구분하지 않으면 분류표의 개별 행이 첫 행으로 다 빨려 들어간다
        # (실측: 수술분류표 '2.피부이식수술|1', '3.유방절단수술|3' … 15행이 1행으로 뭉치고
        #  수술종류 번호가 통째로 소실).
        carry=(fi>0)
        rowsx=c.get("rowsx") or []; dx=c['bbox'][0]
        for k,r in enumerate(c["rows"]):
            _nf=(fi>0 and k==0)
            cx=rowsx[k] if k<len(rowsx) else []
            if not cx or len(cx)!=len(r):             # 좌표가 어긋나면 그 행은 그대로
                out.append(list(r)+['']*(n-len(r)) if len(r)<n else list(r)[:n])
            else:
                buf=['']*n
                for txt,(a,b) in zip(r,cx):
                    txt=(txt or "").strip()
                    if not txt: continue
                    a-=dx; b-=dx                      # 단 기준 상대 x
                    best=0; bov=None
                    for i,(ra,rb) in enumerate(ref):  # 겹침 최대인 기준 열
                        ov=min(b,rb)-max(a,ra)
                        if bov is None or ov>bov: bov=ov; best=i
                    buf[best]=(buf[best]+"\n"+txt) if buf[best] else txt
                out.append(buf)
            newfrag.append(_nf); carryok.append(carry)
            if next((j for j,v in enumerate(out[-1]) if v.strip()), None)==0:
                carry=False                           # 행키가 나왔다 → 이후는 rowspan
    # 선행 빈 열 이월 + 이어지는 행은 직전 행에 합치기.
    # 원문상 이 표는 '(1) 상해급여', '(2) 질병급여' 두 행이고 페이지 분할은 인위적이다.
    # 이월만 하면 같은 행키가 여러 행으로 반복되므로, 이월된 행(=연속행)은 직전 행에 이어붙여
    # 원래의 행 구조를 복원한다.
    res=[]
    for i,row in enumerate(out):
        cont=False
        if res:
            first=next((k for k,v in enumerate(row) if v.strip()), None)
            if first is not None and first>0 and carryok[i] and \
               all(res[-1][k].strip() for k in range(first)):
                cont=True                              # 앞쪽 키 열이 비어 있는 연속행
            elif first is not None and newfrag[i] and \
                 any((not row[k].strip()) and res[-1][k].strip() for k in range(n)):
                # 페이지 경계에서 셀이 잘린 연속행 — 앞 열엔 내용이 있고 뒤 열이 비었다
                # (실측 p55→p56: '한국희귀…처방･조제' 가 앞 행 첫 셀의 뒷부분인데 별도 행이 됐다).
                cont=True
        if cont:
            prev=res[-1]
            for k in range(n):
                v=row[k].strip()
                if v and v!=prev[k]:
                    prev[k]=(prev[k]+"\n"+v) if prev[k] else v
        else:
            res.append(list(row))
    return res

def locate_clip(ptext, clip):
    """표 bbox 로 뽑은 clip 텍스트가 페이지 텍스트에서 차지하는 [시작, 끝) 구간. 실패 시 (-1,-1).

    표 경계를 셀 문자열 매칭으로 '추정'하면 매번 다른 케이스가 깨진다(격자 순서와 본문
    reading-order 가 어긋나서다 — 실측 6회 회귀). clip 은 표의 실제 좌표에서 뽑은 텍스트라
    추정이 아니라 사실이므로, 그 앞뒤 줄의 위치로 구간을 확정한다."""
    lines=[l.strip() for l in (clip or "").split('\n') if len(re.sub(r'\s+','',l))>=4]
    if not lines: return (-1,-1)
    s=-1
    for ln in lines[:5]:
        p=ptext.find(ln)
        if p<0: p=find_norm_span(ptext, ln)[0]
        if p>=0: s=p; break
    if s<0: return (-1,-1)
    e=-1
    for ln in reversed(lines[-5:]):
        p=ptext.rfind(ln)
        if p>=s: e=p+len(ln); break
        a,b=find_norm_span(ptext, ln, s)
        if a>=s: e=b; break
    return (s,e) if e>s else (-1,-1)

def table_span(body, t, base):
    """조 본문에서 표가 차지하는 [시작, 끝). 좌표(clip)로 확정된 전역 오프셋을 본문 좌표로 옮긴다.
    base = 조 본문의 전역 시작 오프셋. 좌표가 없으면 (-1,-1) → 호출측이 문자열 매칭으로 폴백."""
    so, eo = t.get("off",-1), t.get("eoff",-1)
    if so<0 or eo<=so: return (-1,-1)
    i, e = so-base, eo-base
    if i<0: i=0
    if e>len(body): e=len(body)
    return (i,e) if e>i else (-1,-1)

def table_span_end(body, t, i):
    """본문에서 표 영역이 끝나는 위치 — 표의 '모든 셀' 중 본문에서 가장 뒤에 매칭되는 지점.

    '마지막 셀' 하나에 의존하면 격자 순서와 본문 reading-order 가 달라 표 중간에서 끊긴다
    (실측: 질병급여 <표1> 의 격자상 마지막 셀이 '한국희귀…처방･조제' 인데 본문에선 표 중간이라
     뒤쪽 '(의약분업 예외지역…)', '1만원, 보장대상의료비의 20%…' 가 산문에 잔류).
    셀 전수를 훑으면 순서 차이에 영향받지 않는다. 끝이 과하게 잡히면 covered_by 가 걸러낸다.
    ' / ' 로 치환된 셀 내부 줄바꿈은 정규화 매칭으로 흡수(정규화 맵은 한 번만 만든다)."""
    rows=t.get("rows") or []
    # 탐색 창 — 표가 본문에서 차지할 만한 최대 길이. '마지막 매치'를 쓰되 이 창 안으로 한정한다.
    # 창이 없으면(본문 전체 rfind) 같은 표가 뒤에 반복 등장할 때 그쪽을 잡아 end 가 폭주하고
    # (실측: '구분|보상금액' 이 213자 대신 3,478자), covered_by 가 걸러 치환이 통째로 보류된다.
    bulk=sum(len(c or "") for r in rows for c in r)
    hi=min(len(body), i+max(bulk, len(t.get("clip") or ""))*2+200)
    nb, idx = _norm_map(body[:hi])
    lo = bisect.bisect_left(idx, i)
    end = -1
    for r in rows:
        for c in r:
            c=(c or "").strip()
            nt=re.sub(r'[\s/]+','',c)
            if len(nt)<6: continue                  # 너무 짧은 셀은 오매칭 위험
            # 같은 셀이 표 안에서 반복되면 본문에도 여러 번 나온다(실측: '한국희귀…처방･조제' 가
            # 일반 의료기관 행과 상급종합병원 행에 각각 등장). 첫 매치를 쓰면 표 끝이 앞당겨져
            # 뒤쪽 조각이 산문에 잔류하므로 '창 안에서의 마지막 매치'를 쓴다.
            p=body.rfind(c, i, hi)
            if p>=i: end=max(end, p+len(c)); continue
            q=nb.rfind(nt)
            if q>=lo: end=max(end, idx[q+len(nt)-1]+1)
    if end>i: return end
    clip=t.get("clip") or ""                        # 마지막 수단: clip 길이 근사(부정확)
    return min(len(body), i+len(clip)) if clip else -1

def covered_by(seg, md, thr=0.9):
    """본문에서 지우려는 구간(seg)의 내용이 표 청크(md)에 담겨 있는가.

    페이지 걸친 표는 격자 추출이 불완전해 일부 조각이 버려진다. 검증 없이 본문을 지우면
    그 조각이 어디에도 남지 않는다(실측: 59p 표 조각이 table_md 에서 폐기됨).
    그래서 '표 청크가 그 구간을 실제로 담고 있을 때만' 치환한다."""
    s=re.sub(r'[\s|/]+','',seg); m=re.sub(r'[\s|/\-]+','',md)
    if len(s)<20 or not m: return False
    wins=[s[i:i+12] for i in range(0, len(s)-12, 6)]
    if not wins: return False
    return sum(1 for w in wins if w in m)/len(wins) >= thr

def resolve_table_refs(my_tabs):
    """같은 조 안의 표끼리 중첩 참조를 잇는다(표→표).

    셀 안에 '<표1>'·'<부표>' 마커가 있으면 그 태그를 캡션으로 가진 형제 표를 가리키게 한다.
    (실측: '구분|보상금액' 표의 통원 셀이 "＜표1>의 '통원항목별 공제금액'을 뺀 금액" 이라고만 하고
     실제 금액(1만원/2만원)은 별도 표 청크에 있어, 그 표만 검색되면 금액에 도달할 수 없었다.
     조를 경유하면 형제 8개를 훑어야 해 어느 것이 <표1>인지 알 수 없었다.)

    body 는 건드리지 않는다 — dedup 해시가 body 라서 바꾸면 링크 id 가 어긋난다.
    사람이 읽을 참조 문구는 run() 에서 text 에만 덧붙인다.

    한 조 안에 같은 태그(<표1>)가 여럿일 수 있다(실측: '통원항목별 공제금액'과
    '공제금액 및 보장한도'가 둘 다 <표1>). 태그만으로 고르면 오연결되므로,
    참조 문맥의 이름("＜표1>의 '통원항목별 공제금액'")까지 대조해 특정한다.
    이름까지 같아 못 고르면(실측: '<표1> 통원항목별 공제금액' 이 상해급여용·질병급여용 2개)
    페이지가 가장 가까운 표를 고른다. 그래도 못 고르면 연결하지 않는다 - 오연결보다 미연결이 낫다."""
    bytag={}
    for tid,rec in my_tabs:
        cap=(rec.get("cap") or "").strip()
        m=TABMARK.match(cap)
        if m: bytag.setdefault(f"{m.group(1)}{m.group(2)}", []).append((tid, cap[m.end():].strip(), rec.get("_pages")))
    if not bytag: return
    for tid,rec in my_tabs:
        body=rec.get("body") or ""; seen=[]
        for m in TABMARK.finditer(body):
            cands=[c for c in bytag.get(f"{m.group(1)}{m.group(2)}", []) if c[0]!=tid]
            if not cands: continue
            if len(cands)==1:
                tgt=cands[0][0]
            else:                                       # 동명 태그 다수 → 참조 문맥의 이름으로 특정
                after=body[m.end():m.end()+70]
                q=re.search(r"[‘’“”'\"]([^‘’“”'\"]{2,30})[‘’“”'\"]", after)
                nm=norm(q.group(1)) if q else norm(re.sub(r'^[의에은는이가을를와과,·:\s]+','',after)[:16])
                hit=[c for c in cands if nm and len(nm)>=4 and (nm[:10] in norm(c[1]) or norm(c[1])[:10] in nm)]
                if not hit: continue
                if len(hit)>1:                          # 이름까지 같으면 페이지 최근접으로 특정
                    me=rec.get("_pages")
                    if not me: continue
                    def dist(c):
                        pg=c[2]
                        if not pg: return 10**6
                        return 0 if pg[0]<=me[0]<=pg[1] else min(abs(pg[0]-me[0]), abs(pg[1]-me[1]))
                    hit=sorted(hit, key=dist)
                    if dist(hit[0])>=10**6: continue
                tgt=hit[0][0]
            if tgt not in seen: seen.append(tgt)
        if seen: rec["_refs"]=seen

def is_layout_frame(t):
    """데이터 표가 아니라 산문을 담기 위한 '배치용 표틀'인가(표 안의 표의 바깥틀 등).

    셀 길이(cellmax)만으로 판단하면 '보장종목|보상하는 사항'처럼 셀에 긴 산문이 들어가는
    진짜 데이터 표까지 버린다(실측 71개 중 20개 = 28%). 격자 모양을 먼저 본다 —
    2열 × 2행 이상이면 셀이 아무리 길어도 데이터 표로 인정하고, 1열이거나 단일 행일 때만
    긴 셀을 레이아웃 틀로 본다."""
    ncol=len(t.get("hdr") or [])
    nrow=len(t.get("rows") or [])
    if ncol>=2 and nrow>=2: return False
    return t.get("cellmax",0)>WRAP_CELL

def placeholder(capname):
    """산문에 남길 표 자리 표시. capname 이 이미 '[표] …' 폴백이면 겹따옴 방지."""
    ph=capname[4:].strip() if capname.startswith("[표] ") else capname
    return f"[표: {ph}]"

def build(text, md, jos, by_spans, tables, long_thr=800, offs=None):
    """조/별표 span에 표 배정 → 조 산문(표 제거+placeholder) / 표 청크 / 별표 텍스트 청크"""
    def pages_of(a, b):
        """전역 오프셋 구간 → PDF 페이지 범위(1-기준). offs 없으면 None."""
        if not offs: return None
        return (bisect.bisect_right(offs,a), max(bisect.bisect_right(offs,a), bisect.bisect_right(offs,max(a,b-1))))
    # span 리스트: (start,end,type,ref)
    spans=[(j["start"],j["end"],"jo",j) for j in jos] + [(s,e,"by",(num,title,sec)) for (s,e,num,title,sec) in by_spans]
    OWN_SLACK=400      # 표 시작 추정 오차 허용치(조 제목 줄에 걸려 앞당겨지는 정도)
    def owner(off):
        best=None
        for st,en,ty,ref in spans:
            if st<=off<en:
                if best is None or st>best[0]: best=(st,en,ty,ref)
        if best is not None: return best
        # 어느 span 에도 안 들어가면 '조금 뒤에서 시작하는 가장 가까운 span' 에 붙인다.
        # 표 off 는 clip 첫 줄을 페이지에서 찾아 잡는데, 그 문자열이 조 제목 줄에 먼저 걸리면
        # 실제 표 위치보다 조금 앞선다(실측 27자). 그 27자 때문에 10페이지짜리 병합표가
        # 어느 조에도 배정되지 못하고 통째로 폐기됐다.
        for st,en,ty,ref in spans:
            if 0 < st-off <= OWN_SLACK:
                if best is None or st<best[0]: best=(st,en,ty,ref)
        return best
    from collections import defaultdict
    jo_tabs={id(j):[] for j in jos}; by_tabs=defaultdict(list)
    for t in tables:
        o=owner(t["off"])
        if not o: continue
        st,en,ty,ref=o
        if ty=="jo": jo_tabs[id(ref)].append(t)
        else: by_tabs[(st,en)].append(t)
    # 조 산문: 배정된 표를 body에서 제거(뒤에서부터) + placeholder, 표는 별도청크
    # + 조↔표 ID 링크: 표에 parent_jo_id, 조에 table_ids 를 단다.
    #   placeholder 텍스트(임베딩 대상)는 그대로 둬서 조 chunk_id 는 변하지 않는다(하위 호환).
    jo_raw=[]; tab_raw=[]
    for j in jos:
        if j.get("_span_table"):                        # 페이지 걸친 표 → 항 분할은 끔
            # 격자로 뽑힌 표는 마크다운 표 청크로 발행하고, 본문에서는 '안전할 때만' 치환한다.
            # 페이지 걸친 표는 격자 추출이 불완전해(조각 폐기) 무조건 지우면 내용이 사라진다.
            # → covered_by 로 '그 구간이 표 청크에 담겨 있음'을 확인한 경우에만 placeholder 로 바꾸고,
            #   확인 안 되면 본문에 그대로 남긴다(중복이 생겨도 손실 0을 우선).
            # 과대 span 판정은 '치환 전' 본문 크기로 한다(치환으로 작아져 통과하면 안 된다).
            cb0=clean_body(j["body"])          # 치환 전 정제본 — 행 분할(STC)의 기준
            if len(norm(cb0))<=SPAN_MAX:
                # 페이지 걸친 표 조는 본문을 '전혀 건드리지 않는다'. 표는 별도 청크로만 발행한다.
                #
                # 예전엔 여기서도 표 영역을 placeholder 로 치환했는데, 다중 페이지 표는 선형 텍스트에서
                # 연속 구간이 아니라(페이지마다 다른 내용과 뒤섞임) 어떤 방식으로도 경계를 못 맞췄다.
                # 문자열 매칭·좌표(clip) 모두 시도했고 케이스마다 다르게 깨졌다(실측 7회 회귀:
                # 머리글 잔류 → 앞당김 → 구간 폭주 → 절반만 제거 → placeholder 절단 …).
                # 절반만 지워진 본문은 원문 그대로 두는 것보다 오히려 읽기 어렵다.
                # → 본문은 원문 유지, 표는 마크다운 청크로 추가 발행(중복이지만 예측 가능하고 손실 0).
                sbody=j["body"]; my_tabs=[]
                for t in sorted(jo_tabs[id(j)],key=lambda x:x["off"]):
                    if is_layout_frame(t): continue      # 산문 한 덩어리를 담은 레이아웃 표(표 안의 표의 바깥틀)
                    rel=t["off"]-j["start"]
                    i=tab_start(sbody, t, rel)
                    capname=find_caption(sbody, i if i>=0 else max(0,rel)) \
                            or f"[표] 제{j['jo_no']}조({j['jo_title']})"
                    if t.get("label"): capname=f"{capname} · {t['label']}"   # 중첩 평탄화로 떼어낸 행 라벨
                    tid="t"+hashlib.md5(norm(t["md"]).encode()).hexdigest()[:12]
                    rec=dict(kind="table",jo_no=j["jo_no"],jo_title=j["jo_title"],section=j["section"],
                             gwan=j["gwan"],cap=capname,body=t["md"],_pages=t.get("pages"))
                    my_tabs.append((tid,rec)); tab_raw.append(rec)
                j["_tab_swapped"]=0
                # 표 셀 경계 보존: 배정된 표들의 clip 줄을 '잇지 않을 줄'로 넘긴다.
                # (본문을 원문 그대로 두는 span 조에서 표 행이 붙어버리는 것을 막는다.)
                hs={ln.strip() for t in jo_tabs[id(j)]
                    for ln in (t.get("clip") or "").split("\n")
                    if len(re.sub(r'\s+','',ln))>=2}   # '통원'·'입원' 같은 2자 셀 라벨 포함
                cb=clean_body(sbody, hard_starts=hs)
                j["body"]=cb
                # 행 단위 분할(STC). 행키 '(N) 라벨' 이 2개 이상 = 표형 → 행마다 헤더를 반복해
                # 별도 청크로 발행하고 항 분할은 끈다(① 는 표 셀 안에 있어 쪼개면 행 라벨을 잃는다).
                # 행키가 없으면 ①②③ 산문 조이므로 _no_hang 을 세우지 않아 기존 항 분할이 그대로 돈다.
                # 행 분할은 '치환 전' 본문(cb0)을 기준으로 한다.
                # 치환본을 쓰면 행키가 표 제거 구간에 휩쓸려 사라진다
                # (실측: '(2) 질병급여' 가 제거구간 끝에 걸려 사라지고 행키가 1개로 줄어
                #  table_rows 의 '2개 이상' 조건을 못 넘겨 [표행] 청크가 통째로 사라졌다).
                rws=table_rows(cb0)
                if rws:
                    j["_no_hang"]=True
                    for key,head,seg in rws:
                        rb=(head+"\n"+seg).strip() if head else seg
                        tid="t"+hashlib.md5(norm(rb).encode()).hexdigest()[:12]
                        # 이 행이 실제로 있는 페이지 범위. 조 전체 범위를 쓰면 (1)상해급여·(2)질병급여가
                        # 똑같이 p49~58 이 되어, 표→표 참조의 '페이지 최근접' 판정이 무의미해진다.
                        # seg 는 정제본(cb0) 조각이라 원본 body 에서 앞뒤 토막으로 위치를 되찾는다.
                        rs,_=find_norm_span(j["body"], seg[:60])
                        _,re_=find_norm_span(j["body"], seg[-60:], max(0,rs)) if rs>=0 else (-1,-1)
                        rpg=pages_of(j["start"]+rs, j["start"]+re_) if (rs>=0 and re_>rs) \
                            else pages_of(j["start"], j["end"])
                        rec=dict(kind="table",jo_no=j["jo_no"],jo_title=j["jo_title"],section=j["section"],
                                 gwan=j["gwan"],cap=f"[표행] {key}",body=rb,_pages=rpg)
                        my_tabs.append((tid,rec)); tab_raw.append(rec)
                resolve_table_refs(my_tabs)            # 표→표(중첩 <표N>) 참조
                jid="j"+hashlib.md5(norm(cb).encode()).hexdigest()[:12]
                for tid,rec in my_tabs: rec["_parent_jo"]=jid
                j["_table_ids"]=[tid for tid,_ in my_tabs]
                j["_pages"]=pages_of(j["start"], j["end"])
                jo_raw.append(j); continue
            # 과대 span: 조 경계가 잘못 확장돼 별표·부록까지 삼킨 경우(예: '<별표 N>' 이 BYEO 에
            # 안 걸려 경계가 안 생김 → 제58조(준용규정)가 28,931자). 기존 표 추출 경로로 폴백.
            j["_span_table"]=False
        body=j["body"]; assigned=sorted(jo_tabs[id(j)],key=lambda x:x["off"],reverse=True)
        my_tabs=[]; limit=len(body)                    # 이미 치환한 구간을 침범하지 않도록(placeholder 절단 방지)
        for t in assigned:
            rel=t["off"]-j["start"]
            i=tab_start(body, t, rel); e_co=-1
            cap=find_caption(body, i if i>=0 else max(0,rel))
            capname=cap or f"[표] 제{j['jo_no']}조({j['jo_title']})"
            if t.get("label"): capname=f"{capname} · {t['label']}"   # 중첩 평탄화로 떼어낸 행 라벨
            # 레벨 접두사(t)를 붙여 전역 고유 id. 같은 내용이 별표(b)로도 나와도 id가 겹치지 않는다.
            tid="t"+hashlib.md5(norm(t["md"]).encode()).hexdigest()[:12]
            if i>=0:
                # span 조와 같은 안전 규칙: 지우려는 구간이 표 청크에 담겨 있을 때만 치환한다.
                # 예전엔 무조건 지워서, 격자가 본문과 어긋나는 표(다이어그램·박스형)에서 산문이
                # 표 청크에도 없이 사라졌다(실측 8개 상품: 삭제 구간의 37.3%가 커버리지 미달).
                end=e_co if e_co>i else table_span_end(body, t, i)
                if i<end<=limit and covered_by(body[i:end], t["md"]):   # 겹치면 건너뜀(자르지 않음)
                    body=body[:i]+f"\n{placeholder(capname)}\n"+body[end:]; limit=i
            rec=dict(kind="table",jo_no=j["jo_no"],jo_title=j["jo_title"],section=j["section"],
                     gwan=j["gwan"],cap=capname,body=t["md"],_pages=t.get("pages"))
            my_tabs.append((tid,rec)); tab_raw.append(rec)
        j["body"]=clean_body(body)                 # 표 제거 후 본문 정제(줄바꿈 복원·노이즈 제거)
        # 이 조의 최종 id(레벨 접두사 j). run 의 해시와 동일 규칙 → dedup 후에도 일치.
        resolve_table_refs(my_tabs)                    # 표→표(중첩 <표N>) 참조
        jid="j"+hashlib.md5(norm(j["body"]).encode()).hexdigest()[:12]
        for tid,rec in my_tabs:
            rec["_parent_jo"]=jid                      # 표→조 링크 후보(run 에서 생존 확인 후 확정)
        j["_table_ids"]=[tid for tid,_ in my_tabs]     # 조→표 링크 후보
        j["_pages"]=pages_of(j["start"], j["end"])
        jo_raw.append(j)
    # 별표 span별: 표는 마크다운 청크로, 나머지 산문은 표 자리를 placeholder 로 바꿔 텍스트 청크로.
    # (조 처리와 같은 방식. 예전엔 표가 하나라도 있으면 표 청크만 만들고 산문을 버려서
    #  별표1 장해분류표의 총칙·정의부가 통째로 사라졌다 — 209p '추간판탈출증 신경 장해' 등.)
    by_raw=[]
    for (s,e,num,title,sec) in by_spans:
        th=by_tabs.get((s,e),[])
        if th:
            cap=f"{byeol_tag(num)} {title}".strip()
            for t in th:
                by_raw.append(dict(kind="byeol",byeol_no=num,title=title,section=sec,sub=0,is_table=True,
                                   cap=cap,body=t["md"],_pages=t.get("pages") or pages_of(s,e)))
            bb=text[s:e]                                   # 표 영역 제거는 뒤에서부터(앞 오프셋 보존)
            limit=len(bb)                              # 이미 치환한 구간 침범 금지
            for t in sorted(th,key=lambda x:x["off"],reverse=True):
                rel=t["off"]-s
                i=tab_start(bb, t, rel); e_co=-1
                if i<0: continue
                # 조와 같은 안전 규칙 — 표 청크가 그 구간을 담고 있을 때만 치환한다.
                # (별표는 격자와 본문이 어긋나는 경우가 특히 많아 무조건 지우면 산문이 사라진다.)
                end=e_co if e_co>i else table_span_end(bb, t, i)
                if i<end<=limit and covered_by(bb[i:end], t["md"]):     # 겹치면 건너뜀(자르지 않음)
                    bb=bb[:i]+f"\n{placeholder(cap)}\n"+bb[end:]; limit=i
            for _b in byeol_text_chunks(text, s, e, num, title, sec, body=bb): _b["_pages"]=pages_of(s,e); by_raw.append(_b)
        else:
            for _b in byeol_text_chunks(text, s, e, num, title, sec): _b["_pages"]=pages_of(s,e); by_raw.append(_b)
    return jo_raw, tab_raw, by_raw

def mark_spanning_tables(doc, jos, offs, ptx, tables, BOT=0.88, TOP=0.16):
    """페이지 경계가 표 내부를 지나는 조(= 여러 페이지에 걸친 표)를 표시.
    열 이름과 무관한 구조 트리거: page p 표가 하단(y1≥BOT)까지 닿고 page p+1 표가
    상단(y0≤TOP)에서 시작하면 표가 경계를 넘는 것으로 본다. 이런 조는 build 에서
    격자 표 추출을 끄고 본문 전체를 온전한 1청크로 둔다(항 분할도 생략)."""
    page_of=lambda off: bisect.bisect_right(offs,off)-1
    table_pages={page_of(t["off"]) for t in tables}      # 표가 실제 추출된 페이지
    cache={}
    def geo(pi):                                          # (bbox 리스트, 페이지높이) — tabby 무시하고 직접 검출
        if pi in cache: return cache[pi]
        try: tbs=doc[pi].find_tables().tables
        except Exception: tbs=[]
        cache[pi]=([tb.bbox for tb in tbs], doc[pi].rect.height or 1); return cache[pi]
    for j in jos:
        j["_span_table"]=False
        p0,p1=page_of(j["start"]), page_of(j["end"]-1)
        if p1<=p0 or not any(p in table_pages for p in range(p0,p1+1)): continue
        for p in range(p0,p1):
            bb_a,ha=geo(p); bb_b,hb=geo(p+1)
            if not bb_a or not bb_b: continue
            if max(x[3] for x in bb_a)>=ha*BOT and min(x[1] for x in bb_b)<=hb*TOP:
                j["_span_table"]=True; break

def process_one(args):
    path, md = args
    try:
        doc=fitz.open(path); text,offs,ptx=extract(doc)
        jos,by_spans=parse(text, md)
        tables=collect_tables(doc, offs, ptx)
        mark_spanning_tables(doc, jos, offs, ptx, tables)   # 페이지 걸친 표 조 표시
        jo_raw,tab_raw,by_raw=build(text, md, jos, by_spans, tables, offs=offs)
        return path, jo_raw, tab_raw, by_raw, None
    except Exception as ex:
        import traceback; return path,[],[],[],traceback.format_exc()[-300:]

def make_header(products, md, sec, gwan, jo_no, jo_title):
    if len(products)>1:
        prod="표준약관"; sec=sec.replace(md.get('product_name',''),'').strip() or sec
    else: prod=f"{md.get('product_name','')} · {md.get('category','')}{md.get('type','')}"
    path=" > ".join(x for x in [sec,gwan,f"제{jo_no}조({jo_title})"] if x)
    return f"[{prod}] {path}"
def split_hang(body):
    pos=[m.start() for m in HANG.finditer(body)]; segs=[]
    for i,p in enumerate(pos):
        e=pos[i+1] if i+1<len(pos) else len(body); seg=body[p:e].strip()
        if len(norm(seg))>=40: segs.append(seg)
    return segs

def _addpage(c, md, pages):
    """상품별 페이지 매핑 누적. 값은 '등장 구간의 리스트' [[시작,끝], …] 이다.

    같은 조·표라도 상품(PDF)마다 페이지가 다르므로 대표 하나만 남기면 다른 상품에서
    출처 인용이 틀린다. 나아가 '한 상품 안에서도' 같은 조문이 특약마다 반복되므로
    첫 등장만 담으면 나머지 위치를 가리킬 수 없다 — 실측 1,622p 약관에서 청크가
    가리키지 못하는 페이지가 376p(23.2%)였고, p1132 의 '다빈치로봇 수술의 정의'는
    p1043 사본이 대표가 되어 페이지 기록이 남지 않았다."""
    if not pages: return
    key=md.get("product_name") or md.get("product_code") or ""
    pm=c.setdefault("_pmap", {})
    rng=[int(pages[0]), int(pages[1])]
    lst=pm.setdefault(key, [])
    if rng not in lst: lst.append(rng)

def run(sample=None, long_thr=800, workers=1):
    meta=load_meta(os.path.join(BASE,"samsungfire_current_policy_list.csv"))
    pdfs=sorted(glob.glob(os.path.join(BASE,"*.pdf")))
    if sample: pdfs=pdfs[:sample]
    tasks=[(p, meta.get(nfc(os.path.basename(p)),{})) for p in pdfs]
    jo_u={}; tb_u={}; by_u={}; jd=td=bd=0
    def consume(path,jr,tr,br,err):
        nonlocal jd,td,bd
        fn=nfc(os.path.basename(path)); md=meta.get(fn,{})
        if err: print("  ERR",fn[:30],err[-80:],flush=True); return
        for c in jr:
            h=hashlib.md5(norm(c["body"]).encode()).hexdigest()
            if h in jo_u:                              # 같은 조라도 PDF마다 표 추출이 달라 → table_ids 누적
                jo_u[h]["products"].append(md.get("product_name",""))
                _addpage(jo_u[h], md, c.get("_pages"))   # 같은 조라도 상품마다 페이지가 다르다
                for t in c.get("_table_ids", []):
                    if t not in jo_u[h]["_table_ids"]: jo_u[h]["_table_ids"].append(t)
                jd+=1; continue
            c["products"]=[md.get("product_name","")]; c["_md"]=md; c["id"]="j"+h[:12]
            c["_table_ids"]=list(c.get("_table_ids", [])); c["_pmap"]={}
            _addpage(c, md, c.get("_pages")); jo_u[h]=c
        for c in tr:
            h=hashlib.md5(norm(c["body"]).encode()).hexdigest()
            if h in tb_u:                              # 같은 표가 다른 조에도 → 부모 조를 누적(상품처럼)
                tb_u[h]["products"].append(md.get("product_name",""))
                _addpage(tb_u[h], md, c.get("_pages"))
                if c.get("_parent_jo"): tb_u[h]["_parents"].add(c["_parent_jo"])
                for r in c.get("_refs",()): tb_u[h]["_refs"].add(r)      # 표→표 참조도 누적
                td+=1; continue
            c["products"]=[md.get("product_name","")]; c["_md"]=md; c["id"]="t"+h[:12]
            c["_parents"]=set(filter(None, [c.get("_parent_jo")]))
            c["_refs"]=set(c.get("_refs",())); c["_pmap"]={}
            _addpage(c, md, c.get("_pages")); tb_u[h]=c
        for c in br:
            h=hashlib.md5(norm(c["body"]).encode()).hexdigest()
            if h in by_u:
                by_u[h]["products"].append(md.get("product_name",""))
                _addpage(by_u[h], md, c.get("_pages")); bd+=1; continue
            c["products"]=[md.get("product_name","")]; c["_md"]=md; c["id"]="b"+h[:12]
            c["_pmap"]={}; _addpage(c, md, c.get("_pages")); by_u[h]=c
        print(f"  [{len(jo_u)}u] {fn[:30]:32s} 조 {len(jr):4d}·조표 {len(tr):3d}·별표 {len(br):3d}",flush=True)
    if workers and workers>1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            # imap(순서 보장) — imap_unordered 를 쓰면 중복 조의 dedup 대표가 완료 순서에 따라
            # 매 실행 달라지고, 대표가 가진 _no_hang(페이지 걸친 표) 플래그에 따라 항 분할까지
            # 뒤바뀐다(실측: 같은 코드 2회 실행에 hang 3,852 vs 3,859). 워커 수와 무관하게
            # 파일명 정렬 순서로 소비해 결과를 결정적으로 만든다.
            for r in pool.imap(process_one, tasks): consume(*r)
    else:
        for t in tasks: consume(*process_one(t))
    uniq=lambda ps: list(dict.fromkeys(ps))    # 중복 상품명 제거(순서 보존)
    # dedup 후 살아남은 최종 id 집합 → 링크를 이 집합에 대해 확정(끊긴 링크·불일치 방지)
    jo_ids={c["id"] for c in jo_u.values()}
    tab_ids={c["id"] for c in tb_u.values()}
    capof={c["id"]: c.get("cap","") for c in tb_u.values()}   # 참조 문구용 id→캡션
    parents=[]; children=[]
    for c in jo_u.values():
        pu=uniq(c["products"])
        hdr=make_header(pu,c["_md"],c["section"],c["gwan"],c["jo_no"],c["jo_title"])
        base=dict(section=c["section"],gwan=c["gwan"],jo_no=c["jo_no"],jo_title=c["jo_title"],clause_type=c["clause_type"],
                  products=pu,n_products=len(pu),shared=len(pu)>1,context=hdr,
                  page_by_product=c.get("_pmap") or None)
        base.update({k:c["_md"].get(k) for k in ("product_name","category","type")})
        table_ids=[t for t in dict.fromkeys(c.get("_table_ids",[])) if t in tab_ids]   # 조→표(생존한 것만)
        span=bool(c.get("_span_table"))
        # 조 본문 캡. 예전엔 일반 조 6,000자였는데, 인용 경계 흡수로 본문이 길어지면서
        # 문장 중간에서 조용히 잘리는 조가 생겼다(실측 2건). 페이지 걸친 표 조와 같은 값으로 맞춘다.
        # 세밀한 검색은 항(hang) 자식 청크가 담당하므로 부모는 온전함을 우선한다.
        cap=20000
        parents.append({**base,"level":"jo","chunk_id":c["id"],"table_ids":table_ids,"span_table":span,
                        "text":f"{hdr}\n{c['body'].strip()}"[:cap]})
        if len(c["body"])>long_thr and not c.get("_no_hang"):   # 페이지 걸친 표 조는 항 분할 생략(온전한 1청크 유지)
            for k,seg in enumerate(split_hang(c["body"]),1):
                # 항도 부모 조의 table_ids 를 물려받는다 — 항 단위로 검색됐을 때
                # '[표: …]' placeholder 만 보이고 실제 표로 갈 경로가 끊기던 문제.
                children.append({**base,"level":"hang","chunk_id":f"{c['id']}_h{k}","parent_id":c["id"],
                                 "table_ids":table_ids,"text":f"{hdr}\n{seg}"[:2000]})
    tabs=[]
    for c in tb_u.values():
        pu=uniq(c["products"])
        prod="표준약관" if len(pu)>1 else c["_md"].get("product_name","")
        hdr=f"[{prod}] {c['section']} > 제{c['jo_no']}조({c['jo_title']}) · {c['cap']}"
        parent_jo_ids=sorted(p for p in c.get("_parents",()) if p in jo_ids)   # 표→조(여러 조 가능)
        # 표→표(중첩 <표N>). (A) 기계용 링크 ref_table_ids + (B) 사람/LLM 용 참조 문구.
        # 문구는 text 에만 붙인다 — dedup 해시는 body 라서 body 를 바꾸면 링크 id 가 어긋난다.
        ref_ids=[r for r in sorted(c.get("_refs",())) if r in tab_ids and r!=c["id"]]
        names=[capof[r] for r in ref_ids if capof.get(r)]
        note=f"\n\n[→ 참조: {', '.join(names)}]" if names else ""
        tabs.append(dict(level="table",is_table=True,jo_no=c["jo_no"],section=c["section"],cap=c["cap"],
                         page_by_product=c.get("_pmap") or None,
                         parent_jo_ids=parent_jo_ids,ref_table_ids=ref_ids,
                         products=pu,n_products=len(pu),shared=len(pu)>1,context=hdr,chunk_id=c["id"],
                         text=f"{hdr}\n{c['body']}{note}"[:TABLE_CAP]))
    byeols=[]
    for c in by_u.values():
        pu=uniq(c["products"])
        prod="표준약관" if len(pu)>1 else c["_md"].get("product_name","")
        hdr=f"[{prod}] {c['section']} > {c['cap']}"
        byeols.append(dict(level="byeol",is_table=c["is_table"],byeol_no=c["byeol_no"],section=c["section"],
                           page_by_product=c.get("_pmap") or None,
                           products=pu,n_products=len(pu),shared=len(pu)>1,context=hdr,chunk_id=c["id"],
                           # 별표도 조 표와 같은 캡을 쓴다. 5,000 에서는 페이지 걸친 분류표가 잘려
                           # 뒤쪽 행이 통째로 사라졌다(실측: 급여 MRI 분류표의 '뇌진탕(S 06.0)' 행이
                           # 6,420번째 위치라 소실 — 원문 어디에도 남지 않는다).
                           text=f"{hdr}\n{c['body']}"[:TABLE_CAP]))
    print(f"\n=== v5 ===")
    print(f"조 {len(parents)} + 항 {len(children)} + 조표 {len(tabs)} + 별표 {len(byeols)}(표 {sum(x['is_table'] for x in byeols)})")
    print(f"dedup 제거: 조 {jd} · 조표 {td} · 별표 {bd}")
    return parents, children, tabs, byeols

def main():
    global BASE
    import argparse
    ap=argparse.ArgumentParser(description="보험약관 청킹 v5 (조/항/조표/별표)")
    ap.add_argument("--pdf-dir", default=BASE); ap.add_argument("--out", default="chunks.jsonl")
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--long-thr", type=int, default=800)
    ap.add_argument("--workers", type=int, default=1)
    a=ap.parse_args(); BASE=a.pdf_dir
    P,C,Tb,By=run(sample=a.limit, long_thr=a.long_thr, workers=a.workers)
    with open(a.out,"w",encoding="utf-8") as f:
        for x in P+C+Tb+By: f.write(json.dumps(x,ensure_ascii=False)+"\n")
    print(f"\n✅ 총 {len(P)+len(C)+len(Tb)+len(By)} 청크 → {a.out}",flush=True)

if __name__=="__main__": main()
