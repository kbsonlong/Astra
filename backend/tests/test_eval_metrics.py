"""eval 基线指标单元测试 (CER / 分位数 / manifest 解析)。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "eval"))

from metrics import (  # noqa: E402
    EvalReport,
    SampleResult,
    cer,
    levenshtein,
    load_manifest,
    normalize_text,
    percentile,
)


def test_normalize_strips_punctuation_and_case() -> None:
    assert normalize_text("你好，World！ 123") == "你好world123"
    assert normalize_text("　全角 空格。") == "全角空格"


def test_cer_exact_and_empty_ref() -> None:
    assert cer("你好世界", "你好世界") == 0.0
    # 标点差异不扣分
    assert cer("你好，世界。", "你好世界") == 0.0
    # ref 为空 → 跳过
    assert cer("", "任意输出") is None


def test_cer_substitution_one_char() -> None:
    # 1 字错 / 4 字 = 0.25
    assert cer("你好世界", "你好世军") == 0.25


def test_levenshtein_basic() -> None:
    assert levenshtein("", "abc") == 3
    assert levenshtein("kitten", "sitting") == 3


def test_percentile_interpolation() -> None:
    assert percentile([], 95) is None
    assert percentile([1.0], 95) == 1.0
    assert percentile([0.0, 10.0], 50) == 5.0
    assert percentile(list(range(101)), 95) == 95.0


def test_report_summary_splits_real_and_synthetic() -> None:
    report = EvalReport(
        results=[
            SampleResult("r1", "a.wav", "real", "real", "你好", "你好", 1.0, 2.0),
            SampleResult("r2", "b.wav", "real", "real", "你好", "你好吗", 2.0, 2.0),
            SampleResult("s1", "c.wav", "静音", "synthetic", "", "呃", 0.5, 3.0),
        ]
    )
    summary = report.summary()
    assert summary["total"] == 3
    assert summary["real_scored"] == 2
    assert summary["cer_mean"] == 0.25  # (0 + 1/3) / 2
    assert summary["synthetic_nonsense_rate"] == 1.0
    assert summary["latency_p50"] == 1.0


def test_load_manifest_skips_comments_and_blanks(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "# comment\n\n"
        + json.dumps({"id": "a", "path": "x.wav", "ref_text": "", "scenario": "s", "split": "real"},
                     ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    samples = load_manifest(manifest)
    assert len(samples) == 1 and samples[0]["id"] == "a"
