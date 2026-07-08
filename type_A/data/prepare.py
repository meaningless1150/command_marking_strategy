"""
data/prepare.py — 병렬 코퍼스 정제.

다운로드된 TSV(소스<TAB>타겟)를 제자리에서 정제한다:
  - 유니코드 NFC 정규화, 제어문자 제거
  - 극단적으로 짧거나 긴 문장 제거
  - 소스/타겟 길이 비율이 비정상인 쌍 제거 (오정렬 의심)
  - URL 위주 문장 제거

실행:
  python data/prepare.py           # 전체 TSV 정제
  python data/prepare.py --status  # 데이터 현황만 출력
"""

import re
import sys
import argparse
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_DIR, LANG_CODES


# ──────────────────────────────────────────────
# 필터 함수
# ──────────────────────────────────────────────

def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    # 제어문자 제거 — 탭/줄바꿈은 TSV 구조에 필요하므로 보존
    text = "".join(c for c in text if unicodedata.category(c) != "Cc" or c in "\t\n")
    return text.strip()

def is_valid(src: str, tgt: str) -> bool:
    sw, tw = src.split(), tgt.split()
    # 단어 수 하한/상한
    if len(sw) < 2 or len(tw) < 2:
        return False
    if len(sw) > 200 or len(tw) > 200:
        return False
    # 길이 비율 — 한쪽이 9배 이상 길면 번역 쌍이 아닐 가능성이 높음
    ratio = max(len(sw), len(tw)) / max(min(len(sw), len(tw)), 1)
    if ratio > 9.0:
        return False
    # URL이 3개 이상이면 스팸/크롤링 잔재로 판단
    if len(re.findall(r'https?://\S+', src)) > 2:
        return False
    return True


# ──────────────────────────────────────────────
# 전체 TSV 정제 (파일을 덮어씀)
# ──────────────────────────────────────────────

def clean_all():
    tsv_files = sorted(DATA_DIR.glob("*.train.tsv"))
    if not tsv_files:
        print("❌ TSV 파일 없음. 먼저 실행: python download_dataset.py")
        return

    print(f"=== {len(tsv_files)}개 TSV 정제 시작 ===\n")
    total_kept = 0
    total_dropped = 0

    for tsv in tsv_files:
        lines = tsv.read_text(encoding="utf-8").splitlines()
        cleaned, dropped = [], 0

        for line in lines:
            parts = line.split("\t")
            if len(parts) != 2:
                dropped += 1
                continue
            s = normalize(parts[0])
            t = normalize(parts[1])
            if is_valid(s, t):
                cleaned.append(f"{s}\t{t}")
            else:
                dropped += 1

        tsv.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
        total_kept += len(cleaned)
        total_dropped += dropped
        print(f"  ✅ {tsv.name}: {len(cleaned):,} 유지 / {dropped:,} 제거")

    print(f"\n총계: {total_kept:,} 유지 / {total_dropped:,} 제거")
    print("✅ 정제 완료!")


# ──────────────────────────────────────────────
# 데이터 현황
# ──────────────────────────────────────────────

def show_status():
    import itertools
    print("\n=== 데이터 현황 ===")
    all_pairs = list(itertools.permutations(LANG_CODES, 2))
    total = 0
    for src, tgt in all_pairs:
        for split in ["train", "valid", "test"]:
            p = DATA_DIR / f"{src}-{tgt}.{split}.tsv"
            if p.exists():
                n = sum(1 for _ in open(p, encoding="utf-8"))
                total += n
                print(f"  {src}→{tgt} [{split}]: {n:,}")
    print(f"\n합계: {total:,}문장")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    if args.status:
        show_status()
    else:
        clean_all()
        print("\n다음 단계: python tokenizer/tokenizer.py --train")


if __name__ == "__main__":
    main()
