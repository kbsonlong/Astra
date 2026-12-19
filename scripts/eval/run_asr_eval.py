"""一键基线评测: 读取 manifest, 跑 Astra ASR, 输出 CER/延迟报告。

用法 (repo 根目录):
    .venv/bin/python scripts/eval/run_asr_eval.py \
        [--manifest recordings/manifest.jsonl] [--limit N] [--out docs/eval-baseline.json]

注意: MLX 推理须单线程跑 (MLX GPU stream thread-local), 本脚本不并发。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import EvalReport, SampleResult, load_manifest  # noqa: E402


def wav_duration(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as handle:
            return handle.getnframes() / float(handle.getframerate())
    except Exception:
        return None


async def run(limit: int | None, manifest_path: Path, out_json: Path | None) -> int:
    from app.models.asr_client import MlxAudioAsrClient

    samples = load_manifest(manifest_path)
    if limit:
        samples = samples[:limit]

    client = MlxAudioAsrClient(model="mlx-community/Qwen3-ASR-0.6B-4bit")
    available, reason = client.is_available()
    if not available:
        print(f"ASR 不可用: {reason}", file=sys.stderr)
        return 2

    # 预热: 首次推理含模型加载/编译 (可达数十秒), 丢弃以免污染延迟分位数
    if samples:
        warm_path = REPO_ROOT / str(samples[0]["path"])
        if warm_path.exists():
            await client.transcribe(warm_path.read_bytes(), filename=warm_path.name)
            print("[warmup] 首次模型加载已完成, 计时样本不含 warmup")

    report = EvalReport()
    for sample in samples:
        path = REPO_ROOT / str(sample["path"])
        if not path.exists():
            print(f"[skip] 缺文件: {path}")
            continue
        audio = path.read_bytes()
        started = time.perf_counter()
        hyp = await client.transcribe(audio, filename=path.name)
        latency = time.perf_counter() - started
        result = SampleResult(
            sample_id=str(sample["id"]),
            path=str(sample["path"]),
            scenario=str(sample["scenario"]),
            split=str(sample["split"]),
            ref_text=str(sample["ref_text"]),
            hyp_text=hyp,
            latency_s=latency,
            audio_duration_s=wav_duration(path),
        )
        report.results.append(result)
        cer_shown = f"{result.cer:.4f}" if result.cer is not None else "n/a"
        print(f"[done] {result.sample_id} cer={cer_shown} latency={latency:.2f}s hyp={hyp[:40]}")

    meta = {
        "asr_model": client.model,
        "manifest": str(manifest_path),
        "scale": "smoke" if len(report.results) < 50 else "baseline",
    }
    markdown = report.to_markdown(meta)
    print("\n" + markdown)
    if out_json:
        out_json.write_text(
            json.dumps({"meta": meta, "summary": report.summary(), "markdown": markdown},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"saved: {out_json}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=RECORDINGS_MANIFEST)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run(args.limit, args.manifest, args.out)))


RECORDINGS_MANIFEST = REPO_ROOT / "recordings" / "manifest.jsonl"

if __name__ == "__main__":
    main()
