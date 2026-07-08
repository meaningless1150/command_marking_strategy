# Lightweight EN→JA Neural Machine Translation — ¿¡ Command Marking Strategy

| Item | Detail |
|------|--------|
| Model size | 11.5M parameters |
| Target | Small-scale NMT models with limited vocabulary budget |
| Architecture | EN hub pivot (designed for multilingual extension) |

---

## Why This Strategy

Small-scale NMT models have a hard vocabulary budget. In an EN hub pivot architecture where Japanese is a target language, this budget problem is compounded by Japanese's three writing systems (hiragana / katakana / kanji). Including kanji splits the Japanese token allocation three ways.

Major world languages such as EN / ZH / ES / FR / RU / KO / JA each have distinct scripts, but none of them — except Japanese — require three simultaneous writing systems within a single sentence. Japanese is unique in that hiragana, katakana, and kanji coexist in normal text, meaning all three must be represented in the vocabulary simultaneously.

```
Small model vocab + Japanese 3-script system
         ↓
Most kanji fall back to byte tokens
         ↓
Japanese vector distortion
         ↓
EN hub alignment breaks down
         ↓
Degraded translation quality
```

**Solution:** Remove kanji from the vocabulary entirely. Concentrate Japanese tokens on hiragana/katakana to eliminate vector distortion and stabilize the EN hub embedding space.

---

## The ¿¡ Marking Strategy

Without kanji in the vocabulary, the model outputs kana only. The ¿¡ marking strategy compensates for this.

- The model inserts `¿kana¡:EN_word` markers where kanji should appear
- Post-processing (rule-based dictionary) converts marked kana back to kanji

### Why ¿¡

| Language | ¿ used | ¡ used | `¿...¡:` adjacent pattern |
|----------|--------|--------|---------------------------|
| Spanish | ✅ | ✅ | ❌ |
| English | ❌ | ❌ | ❌ |
| Chinese | ❌ | ❌ | ❌ |
| French | ❌ | ❌ | ❌ |
| Russian | ❌ | ❌ | ❌ |
| Korean | ❌ | ❌ | ❌ |
| Japanese | ❌ | ❌ | ❌ |

In Spanish, ¿ and ¡ can co-occur in one sentence (e.g. `¡¿En serio?!`), but only as opening punctuation of `¿...?` / `¡...!` pairs. **The specific adjacency pattern `¿text¡:` never appears in natural text in any of the above languages**, making it unambiguous as a marker. Reuses existing Spanish tokens — no vocabulary additions, no parsing conflicts.

### Tokenizer Treatment

`¿`, `¡`, `▁¿`, `▁¡` are registered as `user_defined_symbols` in the SentencePiece tokenizer, guaranteeing each is always a single token. This prevents BPE from merging the markers with surrounding kana, which would make marker positions non-deterministic. The tokenizer training corpus uses kana-only Japanese (kanji excluded).

---

## Pipeline

```
Input
         ↓
[Pre-processing] MeCab — JA input only
  kanji → kana conversion
         ↓
Main model (11.5M)
  - No kanji in vocabulary
  - Kana-only output (hiragana + katakana)
  - Katakana (loanwords etc.) passes through as-is, no marking
  - ¿¡ marking at kanji positions
  - EN context command attached
         ↓
Output example: "¿きのう¡:yesterday、¿かみ¡:hair をきった"
         ↓
[Post-processing] Rule dictionary — JA output only
  ¿kana¡:context → kanji restoration
         ↓
Final output: "昨日、髪をきった"
```

**Marking exclusion policy:** Words that are more naturally written in hiragana in modern Japanese — particles, auxiliary verbs, and common words typically written in kana (e.g. きった above) — are NOT marked and are output as plain kana. Marking targets only positions where kanji is the natural orthography.

### Role Separation

| Component | Role | Method |
|-----------|------|--------|
| Pre-processing (MeCab) | JA input kanji → kana | Rule-based |
| Main model | Translation + kanji position marking + EN context | Learned |
| Post-processing (dictionary) | kana → kanji restoration | Rule-based |

Katakana is retained in the vocabulary and handled entirely by the main model: loanwords and other katakana words are output directly with no marking, and pass through post-processing untouched. Only kanji positions are marked.

---

## Homophone Disambiguation

```
Format: ¿hiragana¡:EN_word
Example: ¿かみ¡:hair   → 髪
         ¿かみ¡:paper  → 紙
         ¿かみ¡:god    → 神
```

Context language is fixed to EN.

**Fallback policy:**
```
Missing mark   → output kana as-is
No context     → most frequent kanji fallback
Dict miss      → output kana as-is
```

Since the marking is a learned output (not rule-generated), well-formedness is not guaranteed. **No context** occurs when the model emits a mark but the post-processor cannot extract a valid context word (missing `:`, empty context, non-word token after the colon) → fall back to the most frequent kanji for that reading. **Dict miss** means a valid context was extracted but the (reading, context) pair has no dictionary entry → output kana as-is.

---

## Model Configuration

```python
vocab_size:       16,000
d_model:          256
n_heads:          8
n_encoder_layers: 4
n_decoder_layers: 4
d_ff:             1024
dropout:          0.1
max_seq_len:      256
parameters:       11,457,536
share_embeddings: True
warmup_steps:     32,000
```

---

## Training Data

The training loop always reads `data/en-ja.train.tsv`; the file **contents** are swapped between stages (Stage 1 data is replaced with the marked dataset before running Stage 2).

| Stage | File | Pairs | Description |
|-------|------|-------|-------------|
| Stage 1 | en-ja.train.tsv | 5,676,908 | Pure kana, no marking |
| Stage 2 | en-ja.train.tsv (contents replaced) | 4,623,736 | Kana + ¿¡ marking + EN context |
| Stage 2 supplement | en-ja.train_hi.tsv | 1,500,000 (sampled) | Pure-kana pairs auto-mixed in during Stage 2 to prevent catastrophic forgetting |
| Valid | en-ja.valid.tsv | 19,439 | Evaluation |

Stage 2 data format:
```
74.3%  marked:    ¿かみ¡:hair をきった
25.7%  pure kana: きのうかみをきった
```

---

## Commands

> **Note:** Training data and the trained tokenizer/checkpoints are not included in this repository. The commands below document the workflow used during development.

### Training

```bash
# Stage 1: pure translation
py training/train.py --epochs 15

# Stage 2: marking fine-tuning
py training/train.py --stage2 --resume checkpoints/epoch_011.pt --epochs 5
```

> **Resume behavior:** `--resume` restores model weights and the LR scheduler position only. Optimizer (Adam moment) state is saved in checkpoints but intentionally **not** restored — each resume starts with a fresh optimizer. The reported Stage 2 results were trained this way.

### Inference

```bash
# Translate
py -m inference.beam_search --checkpoint checkpoints/best_stage2.pt --text "I cut my hair yesterday" --src_lang en --tgt_lang ja
```

---

## File Structure

```
type_A/
├── training/
│   └── train.py
├── inference/
│   └── beam_search.py
├── model/
│   └── transformer.py
├── tokenizer/
│   ├── tokenizer.py
│   ├── spm.model   # not included (see Note above)
│   └── spm.vocab   # not included (see Note above)
├── japanese/
│   └── japanese_pipeline.py
├── data/
│   └── prepare.py
└── config.py
```