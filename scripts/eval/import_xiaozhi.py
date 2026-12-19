"""导入小智 server 持久化语音到 Astra 评测数据集。

数据流: xiaozhi-server data/dataset/utterances/*.wav + index.jsonl
        → Astra recordings/real/*.wav + 同名 .txt (ASR 文本作草稿标注)
        → make eval-dataset 重建 manifest 后即可评测

草稿标注规则: ref_text 来源于小智 ASR 的自动识别, 首行加 "[draft] " 前缀;
人工校对后删掉前缀, 才算正式 ref (draft 样本 CER 只作参考)。

用法 (repo 根目录):
    .venv/bin/python scripts/eval/import_xiaozhi.py \
        [--src /Volumes/nfs/src/xiaozhi-esp32-server/main/xiaozhi-server/data/dataset] \
        [--min-duration 0.5] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import shutil
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = REPO_ROOT / "recordings" / "real"
DEFAULT_SRC = Path(
    "/Volumes/nfs/src/xiaozhi-esp32-server/main/xiaozhi-server/data/dataset"
)
DRAFT_PREFIX = "[draft] "


def wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as handle:
            return handle.getnframes() / float(handle.getframerate())
    except Exception:
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--min-duration", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    index = args.src / "index.jsonl"
    if not index.exists():
        print(f"未找到小智数据集 index: {index}")
        raise SystemExit(1)

    imported = skipped_short = skipped_dup = skipped_no_wav = 0
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    for line in index.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        src_wav = Path(entry["wav"])
        if not src_wav.is_absolute():
            # index.jsonl 的 wav 路径相对 xiaozhi-server 仓库根 (save_dir 以项目根为基准);
            # src=<repo>/data/dataset → repo 根 = src.parents[1]
            src_wav = args.src.parents[1] / src_wav
        if not src_wav.exists():
            skipped_no_wav += 1
            continue
        duration = float(entry.get("duration_s") or wav_duration(src_wav))
        if duration < args.min_duration:
            skipped_short += 1
            continue
        stem = f"xz-{entry['id']}"
        dst_wav = REAL_DIR / f"{stem}.wav"
        if dst_wav.exists():
            skipped_dup += 1
            continue
        if not args.dry_run:
            shutil.copy2(src_wav, dst_wav)
            text = str(entry.get("asr_text") or "").strip()
            if text:
                (REAL_DIR / f"{stem}.txt").write_text(
                    DRAFT_PREFIX + text + "\n", encoding="utf-8"
                )
        imported += 1

    print(
        f"导入完成: imported={imported} dup={skipped_dup} "
        f"too_short={skipped_short} no_wav={skipped_no_wav} → {REAL_DIR}"
    )
    if imported and not args.dry_run:
        print("下一步: cd /Volumes/nfs/src/Astra && make eval-dataset")


if __name__ == "__main__":
    main()
