"""
tokenizer/tokenizer.py — SentencePiece BPE 토크나이저.

5개 언어(ko/en/es/ru/ja)를 16K 공유 어휘 하나로 처리한다.
일본어 파트는 한자를 제외한 가나 전용 코퍼스로 학습되며,
¿¡ 마킹 문자는 user_defined_symbols로 등록해 단일 토큰을 보장한다.

실행:
  python tokenizer/tokenizer.py --train   # 학습
  python tokenizer/tokenizer.py --test    # 인코딩/디코딩 확인
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    TOKENIZER_MODEL, TOKENIZER_VOCAB, DATA_DIR,
    SPECIAL_TOKENS, LANG_TOKENS, LANG_CODES,
    PAD_ID, UNK_ID, BOS_ID, EOS_ID,
    tok_cfg,
)


# ──────────────────────────────────────────
# Tokenizer 학습
# ──────────────────────────────────────────

def train_tokenizer(corpus_path: Path = None):
    """
    SentencePiece BPE 모델 학습.

    코퍼스(spm_corpus.txt)는 5개 언어 문장을 섞은 단일 파일이며,
    일본어 문장은 한자→가나 변환을 거친 상태여야 한다.
    """
    import sentencepiece as spm

    if corpus_path is None:
        corpus_path = DATA_DIR / "spm_corpus.txt"

    if not corpus_path.exists():
        raise FileNotFoundError(
            f"{corpus_path} 없음. 먼저 data/prepare.py 실행 필요."
        )

    # ¿¡ 마커와 언어 태그(<ko>, <en>, ...)를 user_defined_symbols로 등록
    # → BPE가 주변 문자와 병합하지 못하게 하여 항상 단일 토큰으로 유지
    user_symbols = "¿,¡," + ",".join(SPECIAL_TOKENS[4:])

    print(f"Tokenizer 학습 시작...")
    print(f"  코퍼스: {corpus_path}")
    print(f"  vocab_size: {tok_cfg.vocab_size}")

    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(TOKENIZER_MODEL.with_suffix("")),
        vocab_size=tok_cfg.vocab_size,
        model_type=tok_cfg.model_type,
        character_coverage=tok_cfg.character_coverage,
        input_sentence_size=tok_cfg.input_sentence_size,
        shuffle_input_sentence=True,
        # 특수 토큰 ID를 config와 동일하게 고정 (pad=0, unk=1, bos=2, eos=3)
        pad_id=PAD_ID,
        unk_id=UNK_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        user_defined_symbols=user_symbols,
        # OOV 문자는 byte 단위로 분해 (UNK 최소화)
        byte_fallback=True,
        # 주의: _cf(case folding) 포함 규칙 — 라틴 문자가 전부 소문자로 정규화됨.
        # 배포된 tokenizer는 이 설정으로 학습되었으며, 대소문자 보존이 필요하면
        # "nmt_nfkc"로 바꿔 재학습해야 한다.
        normalization_rule_name="nmt_nfkc_cf",
        add_dummy_prefix=True,
        remove_extra_whitespaces=True,
    )
    print(f"✅ Tokenizer 학습 완료: {TOKENIZER_MODEL}")


# ──────────────────────────────────────────
# Tokenizer 래퍼
# ──────────────────────────────────────────

class NMTTokenizer:
    """
    SentencePiece 래퍼 — 언어 태그 부착과 특수 토큰 처리를 담당.

    사용:
        tok = NMTTokenizer()
        ids  = tok.encode("안녕하세요", src_lang="ko", tgt_lang="en")
        text = tok.decode(ids)
        batch = tok.encode_batch(["hello", "world"], src_lang="en", tgt_lang="ko")
    """

    def __init__(self, model_path: Path = None):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor()
        path = model_path or TOKENIZER_MODEL
        if not path.exists():
            raise FileNotFoundError(
                f"Tokenizer 모델 없음: {path}\n"
                "python tokenizer/tokenizer.py --train 실행 필요"
            )
        self.sp.load(str(path))
        self._build_lang_token_ids()

    def _build_lang_token_ids(self):
        """언어 태그 토큰 → ID 매핑을 미리 캐싱."""
        self.lang_token_ids = {}
        for lang, token in LANG_TOKENS.items():
            tid = self.sp.piece_to_id(token)
            self.lang_token_ids[lang] = tid

    # ── 인코딩 / 디코딩 ─────────────────────

    def encode(
        self,
        text: str,
        src_lang: str = None,
        tgt_lang: str = None,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        """
        텍스트 → 토큰 ID 시퀀스.
        최종 형식: [<src_lang>] [<tgt_lang>] [BOS] tok1 ... tokN [EOS]
        (언어 태그는 소스 인코딩 시에만 전달하면 된다)
        """
        ids = self.sp.encode(text, out_type=int)

        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]

        # 태그를 역순으로 prepend하여 [src][tgt][BOS]... 순서를 만든다
        if tgt_lang and tgt_lang in self.lang_token_ids:
            ids = [self.lang_token_ids[tgt_lang]] + ids
        if src_lang and src_lang in self.lang_token_ids:
            ids = [self.lang_token_ids[src_lang]] + ids

        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """토큰 ID 시퀀스 → 텍스트. 기본적으로 특수 토큰은 제거."""
        special_ids = {PAD_ID, UNK_ID, BOS_ID, EOS_ID}
        special_ids.update(self.lang_token_ids.values())

        if skip_special:
            ids = [i for i in ids if i not in special_ids]

        return self.sp.decode(ids)

    def tokenize(self, text: str) -> list[str]:
        """텍스트 → 토큰 문자열 (분절 확인/디버깅용)."""
        return self.sp.encode(text, out_type=str)

    # ── 배치 처리 ───────────────────────────

    def encode_batch(
        self,
        texts: list[str],
        src_lang: str = None,
        tgt_lang: str = None,
        max_len: int = 512,
        pad: bool = True,
    ) -> dict:
        """
        텍스트 리스트 → 우측 패딩된 배치 텐서.
        반환: {"input_ids": (B, T), "attention_mask": (B, T)}
        """
        import torch
        encoded = [
            self.encode(t, src_lang=src_lang, tgt_lang=tgt_lang)[:max_len]
            for t in texts
        ]
        if pad:
            max_seq = max(len(e) for e in encoded)
            attention_mask = []
            padded = []
            for e in encoded:
                pad_len = max_seq - len(e)
                padded.append(e + [PAD_ID] * pad_len)
                attention_mask.append([1] * len(e) + [0] * pad_len)
            return {
                "input_ids":      torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            }
        return {"input_ids": [torch.tensor(e, dtype=torch.long) for e in encoded]}

    def decode_batch(self, batch_ids: list[list[int]]) -> list[str]:
        return [self.decode(ids) for ids in batch_ids]

    # ── 속성 ────────────────────────────────

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def __len__(self):
        return self.vocab_size


# ──────────────────────────────────────────
# 테스트
# ──────────────────────────────────────────

def test_tokenizer():
    tok = NMTTokenizer()
    print(f"vocab_size: {tok.vocab_size}")

    test_cases = [
        ("안녕하세요, 반갑습니다!", "ko", "en"),
        ("Hello, how are you?", "en", "ko"),
        ("¿Cómo estás?", "es", "en"),
        ("Привет, как дела?", "ru", "en"),
        ("こんにちは、元気ですか？", "ja", "en"),
    ]

    for text, src, tgt in test_cases:
        ids = tok.encode(text, src_lang=src, tgt_lang=tgt)
        decoded = tok.decode(ids)
        tokens = tok.tokenize(text)
        print(f"\n원문 [{src}→{tgt}]: {text}")
        print(f"  토큰: {tokens[:8]}{'...' if len(tokens) > 8 else ''}")
        print(f"  IDs ({len(ids)}개): {ids[:8]}...")
        print(f"  복원: {decoded}")

    # 배치 인코딩 확인
    batch = tok.encode_batch(
        ["Hello world", "안녕하세요"],
        src_lang="en", tgt_lang="ko"
    )
    print(f"\n배치 shape: {batch['input_ids'].shape}")
    print("✅ Tokenizer 테스트 완료!")


# ──────────────────────────────────────────
# CLI
# ──────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--test",  action="store_true")
    parser.add_argument("--corpus", type=str, default=None)
    args = parser.parse_args()

    if args.train:
        corpus = Path(args.corpus) if args.corpus else None
        train_tokenizer(corpus)

    if args.test:
        test_tokenizer()

    if not args.train and not args.test:
        parser.print_help()


if __name__ == "__main__":
    main()
