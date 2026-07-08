"""
japanese/japanese_pipeline.py — ¿¡ 커맨드 마킹 파이프라인.

모델 어휘에서 제외된 한자를 전처리/후처리로 보완한다:
  - 전처리  preprocess():  JA 입력의 한자 → 가나 (MeCab 읽기 사용)
  - 후처리  postprocess(): 모델 출력의 ¿가나¡:문맥 → 한자 복원
                           (HOMOPHONE_DICT 기반, 동음이의어는 문맥 커맨드로 해소)

폴백 정책 (마킹 실패 시 가나 그대로 출력 — 히라가나 문장도 유효한 일본어 표기):
  마크 누락       → 가나 그대로
  문맥 추출 실패  → 해당 읽기의 최빈 한자
  사전 미등록     → 가나 그대로

MeCab(fugashi) 미설치 환경에서는 NoopProcessor로 자동 폴백.
설치: pip install fugashi unidic-lite
"""

import re
import sys
from pathlib import Path
from typing import Optional

try:
    import fugashi
    import unicodedata
    MECAB_AVAILABLE = True
except ImportError:
    MECAB_AVAILABLE = False


# ──────────────────────────────────────────
# 상수
# ──────────────────────────────────────────

# ¿가나¡:문맥 마크 파서 — 문맥부(:이하)는 선택적 (없으면 최빈 한자 폴백 경로)
MARK_PATTERN = re.compile(r'¿([^¡]+)¡(?::([A-Za-z0-9_]+))?')

HOMOPHONE_DICT: dict[tuple[str, str], str] = {

  # 단어 추가
    ("おじぎ", "bow"):           "お辞儀",
    ("ハグ", "hug"):             "ハグ",
    ("キス", "kiss"):            "キス",
    ("てをふる", "wave"):        "手を振る",
    ("うなずく", "nod"):         "頷く",
    ("くびをふる", "shake head"): "首を振る",
    ("あくびをする", "yawn"):    "あくびをする",
    ("せきをする", "cough"):     "咳をする",
    ("くしゃみをする", "sneeze"): "くしゃみをする",
    ("いきをする", "breathe"):   "息をする",
    ("ふるえる", "tremble"):     "震える",
    ("ひつよー", "necessary"): "必要",
    ("ひつよー", "need"):      "必要",
}


# ──────────────────────────────────────────
# MeCab 기반 프로세서 (기본 경로)
# ──────────────────────────────────────────

class MeCabProcessor:
    def __init__(self):
        if not MECAB_AVAILABLE:
            raise ImportError("fugashi / unidic-lite 미설치.\npip install fugashi unidic-lite")
        self.tagger = fugashi.Tagger()

    def preprocess(self, text: str) -> str:
        result = []
        for word in self.tagger(text):
            reading = self._get_reading(word)
            result.append(reading)
        return "".join(result)

    def _get_reading(self, word) -> str:
        try:
            feature = word.feature
            if hasattr(feature, 'kana') and feature.kana:
                return self._kata_to_hira(feature.kana)
            parts = str(word.feature).split(',')
            if len(parts) > 6 and parts[6] not in ('*', ''):
                return self._kata_to_hira(parts[6])
        except Exception:
            pass
        return word.surface

    @staticmethod
    def _kata_to_hira(kata: str) -> str:
        return "".join(
            chr(ord(c) - 0x60) if 'ァ' <= c <= 'ン' else c
            for c in kata
        )

    def postprocess(self, marked_text: str) -> str:
        def replace_mark(m: re.Match) -> str:
            kana    = m.group(1).strip()
            context = m.group(2).strip().lower() if m.group(2) else ""
            return self._resolve_kanji(kana, context)
        return MARK_PATTERN.sub(replace_mark, marked_text)

    def _resolve_kanji(self, kana: str, context: str) -> str:
        # 1) (읽기, 문맥) 완전 일치
        key = (kana, context)
        if key in HOMOPHONE_DICT:
            return HOMOPHONE_DICT[key]
        # 2) 문맥 부분 매칭 (양방향 포함 검사)
        for (dict_kana, dict_ctx), kanji in HOMOPHONE_DICT.items():
            if dict_kana == kana and (dict_ctx in context or context in dict_ctx):
                return kanji
        # 3) 문맥 없음 → 해당 읽기의 첫(최빈) 항목으로 폴백
        if not context:
            for (dict_kana, _), kanji in HOMOPHONE_DICT.items():
                if dict_kana == kana:
                    return kanji
        # 4) 사전 미등록 → 가나 그대로 출력 (안전 폴백)
        return kana


# ──────────────────────────────────────────
# Noop 폴백 프로세서 (MeCab 미설치 환경)
# ──────────────────────────────────────────

class NoopProcessor:
    def preprocess(self, text: str) -> str:
        return text

    def postprocess(self, marked_text: str) -> str:
        def strip_mark(m: re.Match) -> str:
            return m.group(1)
        return MARK_PATTERN.sub(strip_mark, marked_text)


# ──────────────────────────────────────────
# 팩토리 — 환경에 맞는 프로세서 반환
# ──────────────────────────────────────────

def get_japanese_processor():
    if MECAB_AVAILABLE:
        try:
            proc = MeCabProcessor()
            print("✅ MeCab 프로세서 로드")
            return proc
        except Exception as e:
            print(f"⚠️  MeCab 초기화 실패: {e} → Noop 폴백")
    else:
        print("⚠️  fugashi 미설치 → Noop 폴백 (pip install fugashi unidic-lite)")
    return NoopProcessor()


# ──────────────────────────────────────────
# 학습 데이터 생성 유틸 — Stage 2 마킹 데이터를 사전 생성할 때 사용
# ──────────────────────────────────────────

def build_marked_target(ja_text: str, processor) -> str:
    if not MECAB_AVAILABLE or isinstance(processor, NoopProcessor):
        return ja_text

    result = []
    for word in processor.tagger(ja_text):
        surface = word.surface
        reading = processor._get_reading(word)
        if _contains_kanji(surface):
            context = _estimate_context(surface, word)
            result.append(f"¿{reading}¡:{context}")
        else:
            result.append(reading)
    return "".join(result)


def _contains_kanji(text: str) -> bool:
    return any('\u4e00' <= c <= '\u9fff' for c in text)


def _estimate_context(surface: str, word) -> str:
    try:
        parts = str(word.feature).split(',')
        pos = parts[0] if parts else "unknown"
        pos_map = {"名詞": "noun", "動詞": "verb", "形容詞": "adj"}
        for jp_pos, en_tag in pos_map.items():
            if jp_pos in pos:
                return en_tag
    except Exception:
        pass
    return "word"


# ──────────────────────────────────────────
# 테스트
# ──────────────────────────────────────────

def test_pipeline():
    proc = get_japanese_processor()

    print("\n=== 후처리 테스트 (마킹 → 한자) ===")
    test_cases = [
        "きのう ¿かみ¡:hair をきった",
        "¿かみ¡:paper をやぶった",
        "¿かみ¡:god におねがいした",
        "¿かみ¡:pair のうえに",         # 존재하지 않는 문맥 → 부분매칭/폴백 경로 확인
        "¿はし¡:bridge をわたった",
        "¿ひと¡:person がいる",
        "¿じかん¡:time がない",
        "¿くに¡:country をまもる",
        "¿きのー¡:yesterday のこと",
        "¿みずうみ¡:lake のほとり",     # 사전 미등록 읽기 → 가나 그대로 폴백 확인
    ]

    for text in test_cases:
        result = proc.postprocess(text)
        print(f"  입력: {text}")
        print(f"  출력: {result}\n")


if __name__ == "__main__":
    test_pipeline()
