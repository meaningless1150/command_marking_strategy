"""
training/train.py — 2단계 학습 파이프라인.

  Stage 1: 순수 번역 학습 (마킹 없는 가나 타겟)
  Stage 2: ¿¡ 마킹 fine-tuning — 사전 생성된 마킹 데이터 사용.
           마킹은 데이터 생성 시점에 적용되며(japanese/japanese_pipeline.py의
           build_marked_target), 학습 중 on-the-fly 변환은 하지 않는다.
           catastrophic forgetting 방지를 위해 순수 번역 샘플을 혼합한다.

데이터 파일 규약:
  두 스테이지 모두 data/en-ja.train.tsv를 읽는다. Stage 2 시작 전에
  파일 내용을 마킹 데이터로 교체하는 방식 (파일명 동일, 내용 교체).
  보강용 순수 번역 데이터는 en-ja.train_hi.tsv에서 1.5M 샘플링.

resume 동작:
  --resume은 모델 가중치와 스케줄러 step만 복원한다. optimizer(Adam
  moment) 상태는 체크포인트에 저장되지만 의도적으로 복원하지 않음 —
  매 resume은 fresh optimizer로 시작하며, 공개된 학습 결과도 이 방식.

구성 요소:
  - TranslationDataset: TSV를 offset 인덱싱으로 스트리밍 (RAM 절약)
  - NoamScheduler: warmup 후 step^-0.5 감쇠
  - Trainer: fp16(AMP), gradient clipping, 체크포인트 관리, 조기 종료

실행:
  python training/train.py --sample                                  # 소형 파이프라인 검증
  python training/train.py --epochs 15                               # Stage 1
  python training/train.py --stage2 --resume checkpoints/epoch_011.pt --epochs 5   # Stage 2
"""

import sys
import math
import time
import json
import argparse
import itertools
import random
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config import (
    DATA_DIR, CHECKPOINT_DIR, LOG_DIR,
    PAD_ID, BOS_ID, EOS_ID, LANG_CODES,
    model_cfg, train_cfg,
    ModelConfig, TrainConfig,
)
from model.transformer import Transformer, LabelSmoothingLoss
from tokenizer.tokenizer import NMTTokenizer
from japanese.japanese_pipeline import get_japanese_processor


class TranslationDataset(Dataset):
    """
    TSV(소스<TAB>타겟) 스트리밍 데이터셋.
    초기화 시 유효 라인의 바이트 offset만 수집하고,
    __getitem__에서 seek로 해당 라인만 읽는다 — 수백만 문장도 RAM 부담 없음.
    """
    def __init__(
        self,
        tsv_path: Path,
        tokenizer: NMTTokenizer,
        src_lang: str,
        tgt_lang: str,
        max_len: int = 512,
        stage2: bool = False,
        ja_processor=None,
        max_samples: int = None,
    ):
        self.tokenizer   = tokenizer
        self.src_lang    = src_lang
        self.tgt_lang    = tgt_lang
        self.max_len     = max_len
        self.stage2      = stage2
        self.ja_proc     = ja_processor
        self.tsv_path    = tsv_path

        # 유효한(탭 1개, 양쪽 비지 않음) 라인의 시작 offset 인덱싱
        self.offsets = []
        with open(tsv_path, "rb") as f:
            offset = 0
            for line in f:
                decoded = line.decode("utf-8", errors="ignore").rstrip("\n")
                parts = decoded.split("\t")
                if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                    self.offsets.append(offset)
                offset += len(line)
        # max_samples 지정 시 고정 시드로 서브샘플링 (재현성)
        if max_samples and len(self.offsets) > max_samples:
            random.seed(42)
            self.offsets = random.sample(self.offsets, max_samples)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, idx):
        with open(self.tsv_path, "rb") as f:
            f.seek(self.offsets[idx])
            line = f.readline().decode("utf-8", errors="ignore").rstrip("\n")
        parts = line.split("\t")
        src_text, tgt_text = parts[0].strip(), parts[1].strip()

        # 소스는 언어 태그 포함 인코딩, 타겟은 태그 없이 인코딩
        src_ids = self.tokenizer.encode(
            src_text, src_lang=self.src_lang, tgt_lang=self.tgt_lang
        )[:self.max_len]

        # teacher forcing용 shift: 입력은 EOS 제외, 라벨은 BOS 제외
        tgt_full = self.tokenizer.encode(tgt_text)[:self.max_len + 1]
        tgt_in   = tgt_full[:-1]
        tgt_lb   = tgt_full[1:]

        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_in,  dtype=torch.long),
            torch.tensor(tgt_lb,  dtype=torch.long),
        )


def collate_fn(batch):
    """가변 길이 시퀀스를 배치 내 최대 길이로 우측 PAD."""
    src_list, tin_list, tlb_list = zip(*batch)

    def pad(seqs):
        max_l = max(s.size(0) for s in seqs)
        out   = torch.full((len(seqs), max_l), PAD_ID, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, :s.size(0)] = s
        return out

    return pad(src_list), pad(tin_list), pad(tlb_list)


def build_datasets(
    tokenizer: NMTTokenizer,
    data_dir: Path,
    split: str = "train",
    max_len: int = 512,
    stage2: bool = False,
    ja_processor=None,
) -> Dataset:
    """
    data_dir에 존재하는 모든 {src}-{tgt}.{split}.tsv를 모아 ConcatDataset 구성.
    Stage 2에서는 en-ja.train_hi.tsv(순수 번역)를 1.5M 샘플링해 추가한다
    — 마킹 데이터만으로 fine-tuning하면 번역 능력이 붕괴하는 것을 방지.
    """
    datasets = []
    for src, tgt in itertools.permutations(LANG_CODES, 2):
        path = data_dir / f"{src}-{tgt}.{split}.tsv"
        if path.exists():
            ds = TranslationDataset(
                path, tokenizer, src, tgt, max_len,
                stage2=stage2,
                ja_processor=ja_processor if tgt == "ja" else None,
            )
            if len(ds) > 0:
                datasets.append(ds)
                mark_flag = " [¿¡마킹]" if stage2 and tgt == "ja" else ""
                print(f"  ✅ {src}→{tgt} [{split}]{mark_flag}: {len(ds):,}문장")

    if not datasets:
        raise FileNotFoundError(
            f"{data_dir}에 {split} TSV 없음.\n"
            "먼저 실행: python prepare.py"
        )

    # Stage 2 전용: 순수 번역 보강 데이터
    if stage2 and split == "train":
        filtered_path = data_dir / "en-ja.train_hi.tsv"
        if filtered_path.exists():
            ds_filtered = TranslationDataset(
                filtered_path, tokenizer, "en", "ja", max_len,
                stage2=False, ja_processor=None, max_samples=1_500_000,
            )
            datasets.append(ds_filtered)
            print(f"  ✅ en→ja [train] [순수번역 보강]: {len(ds_filtered):,}문장 (샘플링)")
        else:
            print(f"  ⚠️  en-ja.train_hi.tsv 없음 — 보강 데이터 스킵")

    combined = ConcatDataset(datasets)
    print(f"  → 총 {split}: {len(combined):,}문장 ({len(datasets)}쌍)")
    return combined


class NoamScheduler:
    """
    lr = d_model^-0.5 · min(step^-0.5, step · warmup^-1.5)
    warmup 동안 선형 증가, 이후 step^-0.5로 감쇠.
    """
    def __init__(self, optimizer, d_model: int, warmup_steps: int):
        self.optimizer    = optimizer
        self.d_model      = d_model
        self.warmup_steps = warmup_steps
        self._step        = 0
        self._lr          = 0.0

    def step(self):
        self._step += 1
        s, w = self._step, self.warmup_steps
        self._lr = self.d_model ** (-0.5) * min(s ** (-0.5), s * w ** (-1.5))
        for pg in self.optimizer.param_groups:
            pg["lr"] = self._lr
        return self._lr


class Trainer:
    def __init__(
        self,
        model: Transformer,
        tokenizer: NMTTokenizer,
        train_ds: Dataset,
        valid_ds: Optional[Dataset],
        cfg: TrainConfig,
        stage2: bool = False,
        resume_step: int = 0,
        ckpt_epoch: int = 0,
    ):
        self.model     = model
        self.tokenizer = tokenizer
        self.train_ds  = train_ds
        self.valid_ds  = valid_ds
        self.cfg       = cfg
        self.stage2    = stage2
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"디바이스: {self.device}")

        self.model.to(self.device)
        # AMP는 fp16 설정 + CUDA일 때만
        self.scaler = torch.amp.GradScaler("cuda") if cfg.fp16 and self.device.type == "cuda" else None

        # lr 초기값은 무의미 — 첫 scheduler.step()에서 덮어써짐
        self.optimizer = torch.optim.Adam(
            model.parameters(), betas=(cfg.beta1, cfg.beta2), eps=cfg.eps, lr=1e-3
        )
        self.scheduler = NoamScheduler(self.optimizer, model.cfg.d_model, cfg.warmup_steps)
        self.criterion = LabelSmoothingLoss(model.cfg.vocab_size, model.cfg.label_smoothing)

        self.train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True,
            collate_fn=collate_fn, num_workers=cfg.num_workers,
            pin_memory=(self.device.type == "cuda"),
        )
        self.global_step = resume_step
        self.best_loss   = float("inf")
        self.no_improve  = 0
        # resume 시 스케줄러 위치를 체크포인트 step으로 복원해 lr 연속성 유지
        # (주의: optimizer moment 상태는 복원하지 않음 — 새 Adam으로 재시작)
        if resume_step > 0:
            self.scheduler._step = resume_step
            self.scheduler.step()
        self.start_epoch = ckpt_epoch + 1 if resume_step > 0 else 1

    def train(self):
        stage_label = "2단계(마킹)" if self.stage2 else "1단계(번역)"
        print(f"\n{'='*55}")
        print(f"학습 시작 [{stage_label}] | 파라미터: {self.model.count_parameters():,}")
        print(f"{'='*55}\n")

        for epoch in range(self.start_epoch, self.cfg.max_epochs + 1):
            self.current_epoch = epoch
            loss = self._train_epoch(epoch)
            print(f"\n[Epoch {epoch}] avg loss: {loss:.4f}")

            if self.valid_ds:
                val_loss = self._validate()
                print(f"[Epoch {epoch}] val loss: {val_loss:.4f}")
                # best 체크포인트는 스테이지별로 분리 저장
                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    fname = "best_stage2.pt" if self.stage2 else "best.pt"
                    self._save(fname)
                    self.no_improve = 0
                else:
                    self.no_improve += 1

            self._save(f"epoch_{epoch:03d}.pt")

            if self.no_improve >= self.cfg.patience:
                print(f"조기 종료: {self.cfg.patience}회 연속 개선 없음")
                break

        print(f"\n✅ 학습 완료! 최저 val loss: {self.best_loss:.4f}")

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total, t0 = 0.0, time.time()

        for i, (src, tgt_in, tgt_lb) in enumerate(self.train_loader):
            src, tgt_in, tgt_lb = (
                src.to(self.device), tgt_in.to(self.device), tgt_lb.to(self.device)
            )
            self.optimizer.zero_grad()

            if self.scaler:
                # fp16 경로: autocast forward → scaled backward → unscale 후 clip
                with torch.amp.autocast("cuda"):
                    logits = self.model(src, tgt_in)
                    loss   = self.criterion(logits.view(-1, self.model.cfg.vocab_size), tgt_lb.view(-1))
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # fp32 경로 (CPU 또는 fp16 비활성화 시)
                logits = self.model(src, tgt_in)
                loss   = self.criterion(logits.view(-1, self.model.cfg.vocab_size), tgt_lb.view(-1))
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

            lr = self.scheduler.step()
            self.global_step += 1
            total += loss.item()

            if self.global_step % self.cfg.log_every_steps == 0:
                elapsed = time.time() - t0
                tps = (i + 1) * self.cfg.batch_size * src.size(1) / elapsed
                print(f"  step {self.global_step:6d} | loss {loss.item():.4f} | lr {lr:.2e} | {tps:.0f} tok/s")

            # 에폭 경계와 무관한 주기적 스냅샷 (대형 에폭 대비)
            if self.global_step % self.cfg.save_every_steps == 0:
                self._save(f"step_{self.global_step}.pt")

        return total / len(self.train_loader)

    def _validate(self) -> float:
        self.model.eval()
        total, n = 0.0, 0
        loader = DataLoader(self.valid_ds, batch_size=self.cfg.batch_size,
                            collate_fn=collate_fn, num_workers=0)
        with torch.no_grad():
            for src, tgt_in, tgt_lb in loader:
                src, tgt_in, tgt_lb = src.to(self.device), tgt_in.to(self.device), tgt_lb.to(self.device)
                logits = self.model(src, tgt_in)
                loss   = self.criterion(logits.view(-1, self.model.cfg.vocab_size), tgt_lb.view(-1))
                total += loss.item()
                n += 1
        return total / max(n, 1)

    def _save(self, filename: str):
        path = CHECKPOINT_DIR / filename
        torch.save({
            "step":      self.global_step,
            "model":     self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "best_loss": self.best_loss,
            "model_cfg": self.model.cfg.__dict__,   # 로드 시 구조 재구성용
            "stage2":    self.stage2,
            "epoch":     getattr(self, "current_epoch", 0),
        }, path)
        print(f"  💾 저장: checkpoints/{filename}")


def load_checkpoint(path: Path, device):
    """체크포인트에서 모델 복원. 저장된 model_cfg로 구조를 재구성한다."""
    ckpt  = torch.load(path, map_location=device, weights_only=False)
    cfg   = ModelConfig(**ckpt["model_cfg"])
    model = Transformer(cfg)
    model.load_state_dict(ckpt["model"])
    return model.to(device), ckpt


# 파이프라인 검증용 미니 병렬 코퍼스 (5개 언어 × 8문장, 의미 정렬됨)
SAMPLE = {
    "ko": ["안녕하세요.", "오늘 날씨가 좋습니다.", "번역 모델을 학습합니다.",
           "인공지능은 강력합니다.", "잘 부탁드립니다.", "감사합니다.",
           "좋은 하루 되세요.", "한국어를 배우고 있어요."],
    "en": ["Hello.", "The weather is nice today.", "Training a translation model.",
           "Artificial intelligence is powerful.", "Nice to meet you.", "Thank you.",
           "Have a nice day.", "I am learning Korean."],
    "es": ["Hola.", "El tiempo está bien hoy.", "Entrenando un modelo de traducción.",
           "La inteligencia artificial es poderosa.", "Encantado de conocerte.", "Gracias.",
           "Que tengas un buen día.", "Estoy aprendiendo coreano."],
    "ru": ["Привет.", "Сегодня хорошая погода.", "Обучение модели перевода.",
           "Искусственный интеллект мощный.", "Приятно познакомиться.", "Спасибо.",
           "Хорошего дня.", "Я изучаю корейский язык."],
    "ja": ["こんにちは。", "今日は天気がいいです。", "翻訳モデルを学習します。",
           "人工知能は強力です。", "よろしくお願いします。", "ありがとうございます。",
           "良い一日を。", "韓国語を学んでいます。"],
}

def create_sample_data(n_repeat: int = 100):
    """SAMPLE로 20개 언어쌍의 train/valid TSV와 SPM 코퍼스를 생성 (--sample 모드)."""
    random.seed(42)
    for src, tgt in itertools.permutations(LANG_CODES, 2):
        train_out = DATA_DIR / f"{src}-{tgt}.train.tsv"
        valid_out = DATA_DIR / f"{src}-{tgt}.valid.tsv"
        if train_out.exists():
            continue
        pairs = list(zip(SAMPLE[src], SAMPLE[tgt])) * n_repeat
        random.shuffle(pairs)
        n_valid = max(1, len(pairs) // 10)   # 10%를 valid로 분리
        with open(train_out, "w", encoding="utf-8") as f:
            for s, t in pairs[n_valid:]:
                f.write(f"{s}\t{t}\n")
        with open(valid_out, "w", encoding="utf-8") as f:
            for s, t in pairs[:n_valid]:
                f.write(f"{s}\t{t}\n")

    spm_out = DATA_DIR / "spm_corpus.txt"
    if not spm_out.exists():
        with open(spm_out, "w", encoding="utf-8") as f:
            for lang, sents in SAMPLE.items():
                for s in sents * 300:
                    f.write(s + "\n")
    print(f"  샘플 TSV 생성 완료 (20쌍)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample",     action="store_true")
    parser.add_argument("--epochs",     type=int, default=train_cfg.max_epochs)
    parser.add_argument("--batch_size", type=int, default=train_cfg.batch_size)
    parser.add_argument("--resume",     type=str, default=None)
    parser.add_argument("--stage2",     action="store_true")
    args = parser.parse_args()

    if args.sample:
        print("=== 샘플 데이터 생성 ===")
        create_sample_data()
        print("\n=== Tokenizer 학습 ===")
        from tokenizer import train_tokenizer
        if not (Path("tokenizer") / "spm.model").exists():
            train_tokenizer(DATA_DIR / "spm_corpus.txt")

    tokenizer = NMTTokenizer()
    ja_proc = get_japanese_processor()

    if args.resume:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, ckpt = load_checkpoint(Path(args.resume), device)
        print(f"재개: step {ckpt['step']}")
        resume_step = ckpt["step"]
        ckpt_epoch  = ckpt["epoch"] if "epoch" in ckpt else 0
    else:
        model = Transformer(ModelConfig(vocab_size=tokenizer.vocab_size))
        resume_step = 0
        ckpt_epoch  = 0

    print("\n=== 데이터 로딩 ===")
    train_ds = build_datasets(
        tokenizer, DATA_DIR, "train",
        stage2=args.stage2, ja_processor=ja_proc,
    )
    try:
        valid_ds = build_datasets(
            tokenizer, DATA_DIR, "valid",
            stage2=args.stage2, ja_processor=ja_proc,
        )
    except FileNotFoundError:
        valid_ds = None
        print("  valid 데이터 없음")

    # resume 시 --epochs는 "추가 학습할 에폭 수"로 해석
    max_epochs = (ckpt_epoch + args.epochs) if args.resume else args.epochs
    cfg = TrainConfig(max_epochs=max_epochs, batch_size=args.batch_size)

    Trainer(
        model, tokenizer, train_ds, valid_ds, cfg,
        stage2=args.stage2,
        resume_step=resume_step,
        ckpt_epoch=ckpt_epoch,
    ).train()


if __name__ == "__main__":
    main()
