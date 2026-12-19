"""Eval 基线指标: CER / 延迟分位数 / 报告汇总。

Phase 0 基线 (ai-skill-upgrade-plan-2027):
- ASR CER: 字符错误率, 中文按字、英文按词归一化后做 Levenshtein 距离
- 端到端延迟: 每条样本 transcribe 墙钟时间, 输出 P50/P95/P99
- 合成干扰样本只算 "空转率" (expected_empty 时 ASR 是否输出了文本), 不入正式基线
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path


def normalize_text(text: str) -> str:
    """归一化供 CER 比较: 去标点/空白, 英文小写, 全角转半角。"""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    # 去除所有非表意字符、字母、数字 (即标点与空白)
    return "".join(ch for ch in text if _keep(ch))


def _keep(ch: str) -> bool:
    if ch.isspace():
        return False
    category = unicodedata.category(ch)
    if category.startswith("P") or category.startswith("S"):
        return False
    return True


def levenshtein(a: str, b: str) -> int:
    """O(min(len) 空间的一维 DP 编辑距离。"""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
            )
        previous = current
    return previous[-1]


def cer(ref: str, hyp: str) -> float | None:
    """字符错误率 = edit_distance / len(ref)。ref 为空时返回 None (跳过该样本)。"""
    ref_n = normalize_text(ref)
    if not ref_n:
        return None
    return levenshtein(ref_n, normalize_text(hyp)) / len(ref_n)


def percentile(values: list[float], q: float) -> float | None:
    """线性插值分位数; 空列表返回 None。q 取 0-100。"""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q / 100.0
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    frac = pos - low
    return ordered[low] * (1 - frac) + ordered[high] * frac


@dataclass
class SampleResult:
    sample_id: str
    path: str
    scenario: str
    split: str  # real | synthetic
    ref_text: str
    hyp_text: str
    latency_s: float
    audio_duration_s: float | None = None

    @property
    def cer(self) -> float | None:
        return cer(self.ref_text, self.hyp_text)

    @property
    def rtf(self) -> float | None:
        """real-time factor: 延迟 / 音频时长, 越小越快。"""
        if not self.audio_duration_s:
            return None
        return self.latency_s / self.audio_duration_s


@dataclass
class EvalReport:
    results: list[SampleResult] = field(default_factory=list)

    def summary(self) -> dict[str, object]:
        real = [r for r in self.results if r.split == "real"]
        synthetic = [r for r in self.results if r.split == "synthetic"]
        cer_scores = [c for r in real if (c := r.cer) is not None]
        latencies = [r.latency_s for r in self.results]
        empty_misses = sum(1 for r in synthetic if r.hyp_text.strip())
        return {
            "total": len(self.results),
            "real_scored": len(cer_scores),
            "cer_mean": _mean(cer_scores),
            "cer_median": percentile(cer_scores, 50),
            "cer_p95": percentile(cer_scores, 95),
            "latency_p50": percentile(latencies, 50),
            "latency_p95": percentile(latencies, 95),
            "latency_p99": percentile(latencies, 99),
            "rtf_mean": _mean([r.rtf for r in self.results if r.rtf is not None]),
            "synthetic_total": len(synthetic),
            "synthetic_nonsense_rate": (empty_misses / len(synthetic)) if synthetic else None,
        }

    def to_markdown(self, meta: dict[str, object]) -> str:
        s = self.summary()
        lines = [
            "# Astra ASR 基线报告",
            "",
            f"- 元信息: `{json.dumps(meta, ensure_ascii=False)}`",
            f"- 样本数: {s['total']} (real={len([r for r in self.results if r.split == 'real'])}, "
            f"synthetic={s['synthetic_total']})",
            "",
            "## 指标",
            "",
            f"- ASR CER mean: {_fmt(s['cer_mean'])}",
            f"- ASR CER median / P95: {_fmt(s['cer_median'])} / {_fmt(s['cer_p95'])}",
            f"- 端到端延迟 P50 / P95 / P99: {_fmt(s['latency_p50'])}s / {_fmt(s['latency_p95'])}s / {_fmt(s['latency_p99'])}s",
            f"- RTF mean: {_fmt(s['rtf_mean'])}",
            f"- 合成干扰空转率: {_fmt(s['synthetic_nonsense_rate'])}",
            "",
            "## 逐样本明细 (CER > 0.3 的排前)",
            "",
            "| id | scenario | split | CER | latency_s | hyp |",
            "|---|---|---|---|---|---|",
        ]
        worst = sorted(self.results, key=lambda r: (-(r.cer or 0.0), r.latency_s))
        for r in worst[:50]:
            lines.append(
                f"| {r.sample_id} | {r.scenario} | {r.split} | "
                f"{_fmt(r.cer)} | {r.latency_s:.2f} | {_cell(r.hyp_text)} |"
            )
        return "\n".join(lines) + "\n"


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _fmt(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _cell(text: str, limit: int = 60) -> str:
    cleaned = re.sub(r"\|", "/", text.strip())
    return cleaned[:limit] + ("…" if len(cleaned) > limit else "")


def load_manifest(path: Path) -> list[dict[str, object]]:
    """manifest.jsonl: 每行 {id, path, ref_text, scenario, split}。"""
    samples: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            samples.append(json.loads(line))
    return samples
