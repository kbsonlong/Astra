"""构建评测数据集 manifest。

- recordings/real/ 下的真实音频: 由用户采集导入, ref_text 写在同名 .txt
- recordings/synthetic/ 下的干扰音频: 本脚本用 numpy 合成 (白噪声/静音/突发噪声),
  仅用于打通流程与空转率冒烟, 不计入正式 CER 基线
- 输出 recordings/manifest.jsonl: {id, path, ref_text, scenario, split}

用法:
    .venv/bin/python scripts/eval/build_dataset.py [--synthetic-seconds 3]
"""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RECORDINGS = REPO_ROOT / "recordings"
REAL_DIR = RECORDINGS / "real"
SYN_DIR = RECORDINGS / "synthetic"
MANIFEST = RECORDINGS / "manifest.jsonl"
SAMPLE_RATE = 16000

SCENARIOS: dict[str, str] = {
    "silence": "静音",
    "white_noise": "稳态白噪声",
    "burst_noise": "突发噪声 (前半静音后半噪声)",
}


def synth_audio(kind: str, seconds: float, rng: np.random.Generator) -> np.ndarray:
    n = int(SAMPLE_RATE * seconds)
    if kind == "silence":
        return np.zeros(n, dtype=np.float32)
    if kind == "white_noise":
        return (rng.standard_normal(n) * 0.05).astype(np.float32)
    if kind == "burst_noise":
        audio = np.zeros(n, dtype=np.float32)
        audio[n // 2 :] = rng.standard_normal(n - n // 2) * 0.08
        return audio
    raise ValueError(f"unknown scenario: {kind}")


def write_wav(path: Path, audio: np.ndarray) -> None:
    pcm = np.clip(audio, -1.0, 1.0)
    frames = (pcm * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(frames)


def build_synthetic(seconds: float, rng: np.random.Generator) -> list[dict[str, object]]:
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    for kind, label in SCENARIOS.items():
        path = SYN_DIR / f"{kind}.wav"
        write_wav(path, synth_audio(kind, seconds, rng))
        entries.append(
            {
                "id": f"synthetic-{kind}",
                "path": str(path.relative_to(REPO_ROOT)),
                "ref_text": "",
                "scenario": label,
                "split": "synthetic",
            }
        )
    return entries


def collect_real() -> list[dict[str, object]]:
    """扫描 recordings/real/*.wav, ref_text 来自同名 .txt; 无 ref 只测延迟。

    draft 标注 (import_xiaozhi.py 生成) 剥掉前缀计入 ref, scenario 标 real-draft;
    CER 对 draft 样本只作参考, 人工校对后由 import 侧去除前缀来源。
    """
    entries: list[dict[str, object]] = []
    if not REAL_DIR.exists():
        return entries
    for wav in sorted(REAL_DIR.glob("*.wav")):
        ref = wav.with_suffix(".txt")
        text = ref.read_text(encoding="utf-8").strip() if ref.exists() else ""
        scenario = "real"
        if text.startswith("[draft] "):
            text = text[len("[draft] "):]
            scenario = "real-draft"
        entries.append(
            {
                "id": f"real-{wav.stem}",
                "path": str(wav.relative_to(REPO_ROOT)),
                "ref_text": text,
                "scenario": scenario,
                "split": "real",
            }
        )
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-seconds", type=float, default=3.0)
    args = parser.parse_args()

    entries = collect_real() + build_synthetic(args.synthetic_seconds, np.random.default_rng(42))
    with MANIFEST.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"manifest written: {MANIFEST} ({len(entries)} entries, "
          f"real={sum(1 for e in entries if e['split'] == 'real')})")


if __name__ == "__main__":
    main()
