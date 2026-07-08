"""
inference/beam_search.py — 추론 엔진.

Beam search(기본) / greedy search(고속) 디코딩과
고수준 Translator 인터페이스를 제공한다.
JA 타겟일 때는 디코딩 후 ¿¡ 마킹 후처리(한자 복원)까지 자동 수행.

사용:
  from inference.beam_search import Translator
  t = Translator("checkpoints/best_stage2.pt")
  print(t.translate("I cut my hair yesterday", src_lang="en", tgt_lang="ja"))
"""

import sys
import math
import torch
import torch.nn.functional as F
from pathlib import Path
from dataclasses import dataclass
from typing import List

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    PAD_ID, BOS_ID, EOS_ID, LANG_TOKENS, LANG_CODES,
    infer_cfg, InferenceConfig,
)
from model.transformer import Transformer, make_pad_mask, make_causal_mask
from tokenizer.tokenizer import NMTTokenizer
from japanese.japanese_pipeline import get_japanese_processor


# ══════════════════════════════════════════════════════
# Beam Search
# ══════════════════════════════════════════════════════

@dataclass
class Beam:
    """탐색 중인 하나의 가설(부분 시퀀스)."""
    ids:    List[int]
    score:  float        # 누적 log-prob
    done:   bool = False

    def length_penalty(self, alpha: float = 0.6) -> float:
        """GNMT 길이 패널티: ((5 + len) / 6)^alpha"""
        return ((5 + len(self.ids)) / 6) ** alpha

    def normalized_score(self, alpha: float = 0.6) -> float:
        """길이 보정된 점수 — 짧은 가설이 부당하게 유리해지는 것을 막는다."""
        return self.score / self.length_penalty(alpha)


def beam_search(
    model: Transformer,
    src: torch.Tensor,          # (1, T_src) — 단일 문장만 지원
    tokenizer: NMTTokenizer,
    beam_size: int = 4,
    max_output_len: int = 512,
    length_penalty: float = 0.6,
    repetition_penalty: float = 1.3,
    temperature: float = 1.0,
) -> List[int]:
    """
    단일 문장 beam search 디코딩.
    반환: 최고 normalized score 가설의 토큰 ID 시퀀스.
    """
    device = src.device
    model.eval()

    with torch.no_grad():
        # 소스는 한 번만 인코딩
        src_mask = make_pad_mask(src)
        enc_out  = model.encode(src, src_mask)          # (1, T_src, d_model)

        # 인코더 출력을 빔 수만큼 확장 (expand — 메모리 복사 없음)
        enc_out  = enc_out.expand(beam_size, -1, -1)    # (beam, T_src, d_model)
        src_mask = src_mask.expand(beam_size, -1, -1, -1)

        # 모든 빔은 BOS에서 시작
        beams = [Beam(ids=[BOS_ID], score=0.0) for _ in range(beam_size)]
        completed: List[Beam] = []

        for step in range(max_output_len):
            active = [b for b in beams if not b.done]
            if not active:
                break

            # 활성 빔들을 하나의 배치로 묶어 디코더 1회 호출
            tgt_len = max(len(b.ids) for b in active)
            tgt = torch.full((len(active), tgt_len), PAD_ID, dtype=torch.long, device=device)
            for i, b in enumerate(active):
                t = torch.tensor(b.ids, dtype=torch.long, device=device)
                tgt[i, : len(b.ids)] = t

            tgt_mask = make_causal_mask(tgt_len, device)
            dec_out  = model.decode(
                tgt,
                enc_out[:len(active)],
                tgt_mask,
                src_mask[:len(active)],
            )
            # 다음 토큰 예측이므로 마지막 위치의 로짓만 필요
            logits = model.output_proj(dec_out[:, -1, :])   # (active, vocab)

            if temperature != 1.0:
                logits = logits / temperature

            log_probs = F.log_softmax(logits, dim=-1)   # (active, vocab)

            # repetition penalty — log-prob이 음수이므로 방향에 따라 곱/나눗셈 분기
            # (이미 등장한 토큰의 확률을 낮추는 CTRL 방식)
            if repetition_penalty != 1.0:
                for i, b in enumerate(active):
                    for token_id in set(b.ids):
                        if log_probs[i, token_id] < 0:
                            log_probs[i, token_id] *= repetition_penalty
                        else:
                            log_probs[i, token_id] /= repetition_penalty

            # 각 빔에서 top-k 확장 → 후보 풀 생성
            new_beams: List[Beam] = []
            for i, b in enumerate(active):
                top_log_probs, top_ids = log_probs[i].topk(beam_size)
                for lp, tid in zip(top_log_probs.tolist(), top_ids.tolist()):
                    new_beam = Beam(
                        ids=b.ids + [tid],
                        score=b.score + lp,
                    )
                    # EOS 도달 또는 길이 상한이면 완료 처리
                    if tid == EOS_ID or len(new_beam.ids) >= max_output_len:
                        new_beam.done = True
                        completed.append(new_beam)
                    else:
                        new_beams.append(new_beam)

            # 후보 풀에서 normalized score 상위 beam_size개만 유지
            new_beams.sort(key=lambda b: b.normalized_score(length_penalty), reverse=True)
            beams = new_beams[: beam_size]

            if not beams:
                break

        # 미완료 빔도 후보에 포함해 최종 선택
        completed += beams
        if not completed:
            return []

        best = max(completed, key=lambda b: b.normalized_score(length_penalty))
        return best.ids


# ══════════════════════════════════════════════════════
# Greedy Search
# ══════════════════════════════════════════════════════

def greedy_search(
    model: Transformer,
    src: torch.Tensor,
    max_output_len: int = 512,
) -> List[int]:
    """argmax 디코딩 — beam 대비 빠르지만 품질은 낮음. 배치 번역용."""
    device = src.device
    model.eval()

    with torch.no_grad():
        src_mask = make_pad_mask(src)
        enc_out  = model.encode(src, src_mask)

        output = [BOS_ID]
        for _ in range(max_output_len):
            tgt = torch.tensor([output], dtype=torch.long, device=device)
            tgt_mask = make_causal_mask(len(output), device)
            dec_out  = model.decode(tgt, enc_out, tgt_mask, src_mask)
            next_id  = model.output_proj(dec_out[:, -1, :]).argmax(dim=-1).item()
            output.append(next_id)
            if next_id == EOS_ID:
                break

    return output


# ══════════════════════════════════════════════════════
# Translator — 고수준 인터페이스
# ══════════════════════════════════════════════════════

class Translator:
    """
    체크포인트 로드 + 토크나이저 + JA 후처리를 묶은 번역 인터페이스.

    사용:
        t = Translator("checkpoints/best.pt")
        result  = t.translate("Hello world", src_lang="en", tgt_lang="ko")
        results = t.translate_batch(["Hello", "World"], src_lang="en", tgt_lang="ko")
    """

    def __init__(self, checkpoint_path: str = None, device: str = "auto"):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.tokenizer = NMTTokenizer()
        self.ja_proc = get_japanese_processor()

        if checkpoint_path:
            self._load(Path(checkpoint_path))
        else:
            # 경로 미지정 시 checkpoints/에서 이름순 마지막 파일 사용
            ckpts = sorted(Path("checkpoints").glob("*.pt"))
            if not ckpts:
                raise FileNotFoundError("체크포인트가 없습니다. 먼저 학습을 실행하세요.")
            self._load(ckpts[-1])

        self.model.eval()
        print(f"✅ 번역기 로드 완료 ({self.device})")

    def _load(self, path: Path):
        from training.train import load_checkpoint
        self.model, _ = load_checkpoint(path, self.device)

    def translate(
        self,
        text: str,
        src_lang: str = "en",
        tgt_lang: str = "ko",
        use_beam: bool = True,
        cfg: InferenceConfig = None,
    ) -> str:
        cfg = cfg or infer_cfg
        src_ids = self.tokenizer.encode(text, src_lang=src_lang, tgt_lang=tgt_lang)
        src = torch.tensor([src_ids], dtype=torch.long, device=self.device)

        if use_beam:
            out_ids = beam_search(
                self.model, src, self.tokenizer,
                beam_size=cfg.beam_size,
                max_output_len=cfg.max_output_len,
                length_penalty=cfg.length_penalty,
                repetition_penalty=cfg.repetition_penalty,
                temperature=cfg.temperature,
            )
        else:
            out_ids = greedy_search(self.model, src, cfg.max_output_len)

        raw = self.tokenizer.decode(out_ids)
        # JA 타겟: ¿가나¡:문맥 마킹 → 한자 복원 후처리
        if tgt_lang == "ja":
            raw = self.ja_proc.postprocess(raw)
        return raw

    def translate_batch(
        self,
        texts: List[str],
        src_lang: str = "en",
        tgt_lang: str = "ko",
    ) -> List[str]:
        """다건 번역 — 속도를 위해 greedy 사용."""
        results = []
        for text in texts:
            results.append(self.translate(text, src_lang, tgt_lang, use_beam=False))
        return results

    def interactive(self):
        """터미널 대화형 번역 루프."""
        print("\n=== 대화형 번역 모드 ===")
        print(f"지원 언어: {', '.join(LANG_CODES)}")
        print("종료: 'quit'\n")

        while True:
            src_lang = input("소스 언어 (예: en): ").strip()
            if src_lang == "quit":
                break
            tgt_lang = input("타겟 언어 (예: ko): ").strip()
            text     = input("번역할 텍스트: ").strip()
            if not text:
                continue

            result = self.translate(text, src_lang, tgt_lang)
            print(f"번역 결과: {result}\n")


# ══════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--src_lang",   type=str, default="en")
    parser.add_argument("--tgt_lang",   type=str, default="ko")
    parser.add_argument("--text",       type=str, default=None)
    parser.add_argument("--interactive",action="store_true")
    args = parser.parse_args()

    t = Translator(args.checkpoint)

    if args.interactive:
        t.interactive()
    elif args.text:
        result = t.translate(args.text, args.src_lang, args.tgt_lang)
        print(f"[{args.src_lang}] {args.text}")
        print(f"[{args.tgt_lang}] {result}")
    else:
        # 인자 없이 실행 시 데모 문장 번역
        examples = [
            ("Hello, nice to meet you.", "en", "ko"),
            ("안녕하세요, 반갑습니다.", "ko", "en"),
            ("¿Cómo estás hoy?", "es", "en"),
        ]
        for text, src, tgt in examples:
            result = t.translate(text, src, tgt)
            print(f"[{src}→{tgt}] {text}  →  {result}")
