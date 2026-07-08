"""
model/transformer.py — Encoder-Decoder Transformer (from scratch).

"Attention Is All You Need" (Vaswani et al., 2017) 구조를 기반으로
아래를 적용한 경량(11.5M) 구현:
  - Pre-LayerNorm (소형 모델에서 학습 안정성 우수)
  - GELU FFN
  - 임베딩/출력 프로젝션 weight tying
  - Label Smoothing Loss
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import ModelConfig, model_cfg, PAD_ID


# ══════════════════════════════════════════════════════
# Positional Encoding
# ══════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    """
    사인/코사인 고정 위치 인코딩.
      PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
      PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    학습 파라미터 없이 임베딩에 더해진다.
    """
    def __init__(self, d_model: int, max_seq_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # (max_seq_len, d_model) 테이블을 한 번만 계산해 buffer로 보관
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(max_seq_len).unsqueeze(1).float()        # (T, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )                                                                  # (d_model/2,)
        pe[:, 0::2] = torch.sin(position * div_term)   # 짝수 인덱스 차원
        pe[:, 1::2] = torch.cos(position * div_term)   # 홀수 인덱스 차원
        pe = pe.unsqueeze(0)                             # (1, T, d_model)
        self.register_buffer("pe", pe)                  # state_dict에 포함, gradient 없음

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d_model) — 앞 T 위치만 잘라서 더한다."""
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# ══════════════════════════════════════════════════════
# Multi-Head Attention
# ══════════════════════════════════════════════════════

class MultiHeadAttention(nn.Module):
    """
    Scaled dot-product attention의 멀티헤드 버전.
    Encoder self-attn / Decoder self-attn / cross-attn이
    모두 이 클래스 하나를 재사용한다 (mask만 다름).
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model  = d_model
        self.n_heads  = n_heads
        self.d_k      = d_model // n_heads    # 헤드당 차원

        # Q/K/V/출력 프로젝션 — bias 없는 선형층
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.scale   = math.sqrt(self.d_k)

    def forward(
        self,
        query: torch.Tensor,          # (B, T_q, d_model)
        key:   torch.Tensor,          # (B, T_k, d_model)
        value: torch.Tensor,          # (B, T_k, d_model)
        mask:  Optional[torch.Tensor] = None,  # (B, 1, T_q, T_k) 또는 (B, 1, 1, T_k)
    ) -> torch.Tensor:

        B = query.size(0)

        # 선형 프로젝션
        Q = self.W_q(query)   # (B, T_q, d_model)
        K = self.W_k(key)     # (B, T_k, d_model)
        V = self.W_v(value)   # (B, T_k, d_model)

        # 헤드 분할: (B, T, d_model) → (B, n_heads, T, d_k)
        Q = Q.view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(B, -1, self.n_heads, self.d_k).transpose(1, 2)

        # attention score: QK^T / sqrt(d_k) → (B, n_heads, T_q, T_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # mask가 0인 위치는 softmax에서 확률 0이 되도록 -inf 채움
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 가중합 후 헤드 병합: (B, n_heads, T_q, d_k) → (B, T_q, d_model)
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(B, -1, self.d_model)

        return self.W_o(context)


# ══════════════════════════════════════════════════════
# Position-wise Feed-Forward
# ══════════════════════════════════════════════════════

class FeedForward(nn.Module):
    """d_model → d_ff → d_model, 활성화는 GELU."""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ══════════════════════════════════════════════════════
# Encoder Layer
# ══════════════════════════════════════════════════════

class EncoderLayer(nn.Module):
    """
    Pre-LN 구조:
      x = x + MHA(LN(x))
      x = x + FFN(LN(x))
    residual 경로에 정규화가 끼지 않아 gradient 흐름이 안정적이다.
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn       = FeedForward(d_model, d_ff, dropout)
        self.norm1     = nn.LayerNorm(d_model)
        self.norm2     = nn.LayerNorm(d_model)
        self.dropout   = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None):
        # self-attention 서브레이어 (Q=K=V)
        x = x + self.dropout(self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), src_mask))
        # FFN 서브레이어
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


# ══════════════════════════════════════════════════════
# Decoder Layer
# ══════════════════════════════════════════════════════

class DecoderLayer(nn.Module):
    """
    Pre-LN Decoder:
      x = x + MaskedMHA(LN(x))          # causal self-attention
      x = x + CrossMHA(LN(x), enc_out)  # encoder 출력 참조
      x = x + FFN(LN(x))
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn  = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn        = FeedForward(d_model, d_ff, dropout)
        self.norm1      = nn.LayerNorm(d_model)
        self.norm2      = nn.LayerNorm(d_model)
        self.norm3      = nn.LayerNorm(d_model)
        self.dropout    = nn.Dropout(dropout)

    def forward(
        self,
        x:        torch.Tensor,
        enc_out:  torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,   # causal + PAD 결합 마스크
        src_mask: Optional[torch.Tensor] = None,   # 소스 PAD 마스크
    ) -> torch.Tensor:
        n1 = self.norm1(x)
        x = x + self.dropout(self.self_attn(n1, n1, n1, tgt_mask))

        # cross-attention: Q는 디코더, K/V는 인코더 출력
        n2 = self.norm2(x)
        x = x + self.dropout(self.cross_attn(n2, enc_out, enc_out, src_mask))

        x = x + self.dropout(self.ffn(self.norm3(x)))
        return x


# ══════════════════════════════════════════════════════
# Encoder / Decoder 스택
# ══════════════════════════════════════════════════════

class Encoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_encoder_layers)
        ])
        # Pre-LN 구조에서는 스택 최종 출력에 LayerNorm 한 번 더 필요
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, x: torch.Tensor, src_mask=None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


class Decoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_decoder_layers)
        ])
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, x, enc_out, tgt_mask=None, src_mask=None):
        for layer in self.layers:
            x = layer(x, enc_out, tgt_mask, src_mask)
        return self.norm(x)


# ══════════════════════════════════════════════════════
# 마스크 유틸
# ══════════════════════════════════════════════════════

def make_pad_mask(seq: torch.Tensor, pad_id: int = PAD_ID) -> torch.Tensor:
    """
    PAD 위치 = 0(차단), 나머지 = 1.
    반환: (B, 1, 1, T) — attention score (B, H, T_q, T_k)에 브로드캐스팅.
    """
    return (seq != pad_id).unsqueeze(1).unsqueeze(2)   # (B, 1, 1, T)


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    하삼각(lower-triangular) 마스크 — 위치 t가 t+1 이후를 못 보게 한다.
    반환: (1, 1, T, T)
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
    return mask.unsqueeze(0).unsqueeze(0)   # (1, 1, T, T)


# ══════════════════════════════════════════════════════
# 전체 Transformer
# ══════════════════════════════════════════════════════

class Transformer(nn.Module):
    """
    Encoder-Decoder 번역 모델.

    기본 설정(vocab 16K, d_model 256, 4+4 layers, d_ff 1024,
    share_embeddings=True) 기준 실측 11,457,536 파라미터.
    weight tying으로 임베딩 1벌만 유지 — 소형 모델에서 파라미터의
    상당 비중이 임베딩이므로 절감 효과가 크다.
    """

    def __init__(self, cfg: ModelConfig = model_cfg):
        super().__init__()
        self.cfg = cfg

        # 임베딩 — share_embeddings=True면 src/tgt가 같은 텐서를 참조
        self.src_embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD_ID)
        if cfg.share_embeddings:
            self.tgt_embed = self.src_embed
        else:
            self.tgt_embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD_ID)

        self.pos_enc = PositionalEncoding(cfg.d_model, cfg.max_seq_len, cfg.dropout)

        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)

        # 출력 프로젝션 — weight tying 시 임베딩 가중치를 그대로 사용
        self.output_proj = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.share_embeddings:
            self.output_proj.weight = self.src_embed.weight

        self._init_weights()

    def _init_weights(self):
        """2차원 이상 파라미터에 Xavier uniform 초기화."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src: torch.Tensor, src_mask=None) -> torch.Tensor:
        """소스 인코딩. 임베딩에 sqrt(d_model) 스케일링 적용 (원 논문)."""
        x = self.pos_enc(self.src_embed(src) * math.sqrt(self.cfg.d_model))
        return self.encoder(x, src_mask)

    def decode(self, tgt: torch.Tensor, enc_out: torch.Tensor,
               tgt_mask=None, src_mask=None) -> torch.Tensor:
        """타겟 디코딩 — 학습(teacher forcing)과 추론(autoregressive) 공용."""
        x = self.pos_enc(self.tgt_embed(tgt) * math.sqrt(self.cfg.d_model))
        return self.decoder(x, enc_out, tgt_mask, src_mask)

    def forward(
        self,
        src: torch.Tensor,   # (B, T_src)
        tgt: torch.Tensor,   # (B, T_tgt) — <bos> tok1 ... tokN (EOS 제외)
    ) -> torch.Tensor:       # (B, T_tgt, vocab_size)
        """학습용 teacher-forcing forward."""
        src_mask = make_pad_mask(src)
        tgt_pad_mask   = make_pad_mask(tgt)
        tgt_causal_mask = make_causal_mask(tgt.size(1), tgt.device)
        tgt_mask = tgt_pad_mask & tgt_causal_mask   # PAD 차단 ∧ 미래 차단

        enc_out = self.encode(src, src_mask)
        dec_out = self.decode(tgt, enc_out, tgt_mask, src_mask)
        return self.output_proj(dec_out)             # (B, T_tgt, vocab_size)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════
# Label Smoothing Loss
# ══════════════════════════════════════════════════════

class LabelSmoothingLoss(nn.Module):
    """
    Label smoothing이 적용된 KL-divergence loss.
    정답 토큰에 1-ε, 나머지에 ε/(V-2)를 분배한다
    (V-2: 정답과 PAD를 확률 분배 대상에서 제외).
    """
    def __init__(self, vocab_size: int, smoothing: float = 0.1, ignore_index: int = PAD_ID):
        super().__init__()
        self.smoothing    = smoothing
        self.vocab_size   = vocab_size
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        logits: (B*T, vocab_size)
        target: (B*T,)
        """
        B_T = logits.size(0)
        # 스무딩된 타겟 분포 생성 (gradient 불필요)
        with torch.no_grad():
            smooth_target = torch.full(
                (B_T, self.vocab_size),
                self.smoothing / (self.vocab_size - 2),
                device=logits.device,
            )
            smooth_target.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
            smooth_target[:, self.ignore_index] = 0.0     # PAD 토큰에는 확률 배정 안 함

        # PAD 위치의 loss는 평균에서 제외
        mask = (target != self.ignore_index)
        loss = F.kl_div(
            F.log_softmax(logits, dim=-1),
            smooth_target,
            reduction="none",
        ).sum(dim=-1)

        return loss[mask].mean()


# ══════════════════════════════════════════════════════
# 스모크 테스트
# ══════════════════════════════════════════════════════

def test_model():
    cfg = ModelConfig(vocab_size=1000, d_model=128, n_heads=4,
                      n_encoder_layers=2, n_decoder_layers=2, d_ff=256)
    model = Transformer(cfg)
    print(f"파라미터 수: {model.count_parameters():,}")

    B, T_src, T_tgt = 2, 10, 8
    src = torch.randint(4, 1000, (B, T_src))
    tgt = torch.randint(4, 1000, (B, T_tgt))

    logits = model(src, tgt)
    print(f"입력  src: {src.shape}")
    print(f"입력  tgt: {tgt.shape}")
    print(f"출력 logits: {logits.shape}")   # (2, 8, 1000)

    # loss 계산 확인
    criterion = LabelSmoothingLoss(cfg.vocab_size)
    target = torch.randint(4, 1000, (B * T_tgt,))
    loss = criterion(logits.view(-1, cfg.vocab_size), target)
    print(f"Loss: {loss.item():.4f}")
    print("✅ 모델 테스트 통과!")


if __name__ == "__main__":
    test_model()
