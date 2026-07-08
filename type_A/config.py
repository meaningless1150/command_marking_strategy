
"""
config.py — 프로젝트 전역 설정.

경로, 특수 토큰, 하이퍼파라미터를 한곳에서 정의한다.
모든 모듈은 이 파일만 import하며, 설정 변경은 여기서만 이루어진다.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

# ──────────────────────────────────────────
# 지원 언어 (EN 허브 피벗 구조)
# ──────────────────────────────────────────
LANGUAGES = {
    "ko": "한국어",
    "en": "English",
    "es": "Español",
    "ru": "Русский",
    "ja": "日本語",
}

LANG_CODES = list(LANGUAGES.keys())   # ['ko','en','es','ru','ja']

# 특수 토큰 — SentencePiece 학습 시 아래 ID로 고정됨
PAD_TOKEN   = "<pad>"
UNK_TOKEN   = "<unk>"
BOS_TOKEN   = "<bos>"
EOS_TOKEN   = "<eos>"
LANG_TOKENS = {lang: f"<{lang}>" for lang in LANG_CODES}
# 예: {'ko': '<ko>', 'en': '<en>', ...} — 소스 시퀀스 앞에 붙여 번역 방향을 지정

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN] + list(LANG_TOKENS.values())

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3


# ──────────────────────────────────────────
# 경로 — 전부 리포지토리 루트 기준 상대 경로
# ──────────────────────────────────────────
ROOT_DIR       = Path(__file__).parent
DATA_DIR       = ROOT_DIR / "data"
TOKENIZER_DIR  = ROOT_DIR / "tokenizer"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
LOG_DIR        = ROOT_DIR / "logs"

# import 시점에 필요한 디렉토리를 만들어 둔다 (없으면 생성, 있으면 무시)
for d in [DATA_DIR, TOKENIZER_DIR, CHECKPOINT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

TOKENIZER_MODEL = TOKENIZER_DIR / "spm.model"
TOKENIZER_VOCAB = TOKENIZER_DIR / "spm.vocab"


# ──────────────────────────────────────────
# Tokenizer 설정
# ──────────────────────────────────────────
@dataclass
class TokenizerConfig:
    vocab_size: int   = 16_000          # 5개 언어 공유 어휘. 한자 제외 전략으로 이 예산 안에서 운용
    model_type: str   = "bpe"           # bpe | unigram | char | word
    character_coverage: float = 0.9999  # CJK 포함 다국어 코퍼스 기준
    input_sentence_size: int = 5_000_000  # 코퍼스에서 샘플링할 최대 문장 수
    pad_id: int = PAD_ID
    unk_id: int = UNK_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID


# ──────────────────────────────────────────
# 모델 설정 (실측 11,457,536 파라미터)
# ──────────────────────────────────────────
@dataclass
class ModelConfig:
    vocab_size: int       = 16_000   # TokenizerConfig.vocab_size와 반드시 일치
    d_model: int          = 256      # 임베딩 / hidden 차원
    n_heads: int          = 8        # attention 헤드 수 (d_k = 256/8 = 32)
    n_encoder_layers: int = 4
    n_decoder_layers: int = 4
    d_ff: int             = 1024     # FFN 내부 차원 (d_model × 4)
    dropout: float        = 0.1
    max_seq_len: int      = 512      # positional encoding 테이블 크기 상한
    label_smoothing: float = 0.1
    share_embeddings: bool = True    # src/tgt 임베딩 + 출력 프로젝션 3중 공유 (weight tying)


# ──────────────────────────────────────────
# 학습 설정
# ──────────────────────────────────────────
@dataclass
class TrainConfig:
    # 기본
    batch_size: int          = 8	        # GPU 메모리에 맞춰 조정
    max_epochs: int          = 30
    warmup_steps: int        = 32_000     # Noam 스케줄 warmup 구간
    max_grad_norm: float     = 1.0       # gradient clipping 임계값

    # Adam 계수 ("Attention Is All You Need" 설정)
    beta1: float             = 0.9
    beta2: float             = 0.98
    eps: float               = 1e-9

    # 데이터
    max_seq_len: int         = 256       # 학습 시 시퀀스 절단 길이
    num_workers: int         = 0

    # 저장 / 로깅 주기 (단위: step)
    save_every_steps: int    = 10_000
    eval_every_steps: int    = 2_000
    log_every_steps: int     = 100

    # 혼합 정밀도 — CUDA에서만 활성화됨
    fp16: bool               = True

    # 조기 종료: val loss가 patience 에폭 연속 미개선이면 중단
    patience: int            = 5


# ──────────────────────────────────────────
# 추론 설정
# ──────────────────────────────────────────
@dataclass
class InferenceConfig:
    beam_size: int           = 4
    max_output_len: int      = 512
    length_penalty: float    = 0.6       # GNMT 방식 α — 짧은 출력 편향 보정
    repetition_penalty: float = 1.3      # 소형 모델의 토큰 반복 억제
    temperature: float       = 1.0


# ──────────────────────────────────────────
# 전역 인스턴스 — 다른 모듈에서 바로 import해서 사용
# ──────────────────────────────────────────
tok_cfg   = TokenizerConfig()
model_cfg = ModelConfig()
train_cfg = TrainConfig()
infer_cfg = InferenceConfig()
