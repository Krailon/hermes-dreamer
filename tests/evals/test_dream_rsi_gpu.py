"""Validate CUDA benchmark reporting and opt into full-size hardware tests."""

import json
import math
import os
import subprocess

import pytest

from evals.dream_rsi.gpu import benchmark
from evals.dream_rsi.gpu.__main__ import main


_GPU_PYTHON = os.environ.get("HERMES_TEST_DREAM_RSI_GPU_PYTHON")


def test_score_and_speedup_come_from_the_mean_latency():
    report = benchmark.summarize([True] * 5, [2.0, 4.0] * 50, [1.0, 2.0] * 50)

    assert report["status"] == "measured"
    assert report["reference"] == {"trials": 100, "mean_latency_ms": 3.0, "score": 1.0 / 3.0}
    assert report["candidate"] == {"trials": 100, "mean_latency_ms": 1.5, "score": 1.0 / 1.5}
    assert report["speedup"] == 2.0


def test_wrong_output_is_zero_even_when_the_reference_was_timed():
    report = benchmark.summarize([True, False, True, True, True], [2.0] * 100, [])

    assert report["status"] == "incorrect"
    assert report["correctness"] == {"passed": 4, "trials": 5}
    assert report["reference"]["score"] == 0.5
    assert report["candidate"]["score"] == 0.0
    assert report["candidate"]["mean_latency_ms"] is None and report["speedup"] is None


@pytest.mark.parametrize("samples", [[1.0] * 99, [0.0] * 100, [math.nan] * 100, [math.inf] * 100])
def test_bad_timing_stays_unavailable(samples):
    report = benchmark.summarize([True] * 5, [2.0] * 100, samples)

    assert report["status"] == "unavailable"
    assert report["candidate"]["score"] is None and report["speedup"] is None


def test_cli_writes_unavailable_report_and_refuses_to_replace_it(tmp_path, monkeypatch, capsys):
    def no_cuda(*_args):
        raise RuntimeError("CUDA device is unavailable")

    monkeypatch.setattr(benchmark, "_measure", no_cuda)
    output = tmp_path / "report.json"
    args = ["--output", str(output), "--task", "convmax"]

    assert main(args) == 1
    original = output.read_bytes()
    report = json.loads(original)
    assert report["status"] == "inconclusive"
    assert list(report["results"]) == ["convmax"]
    assert report["results"]["convmax"]["candidate"]["score"] is None
    assert "CUDA device is unavailable" in capsys.readouterr().err
    assert main(args) == 1
    assert output.read_bytes() == original


@pytest.mark.platforms("linux")
@pytest.mark.skipif(not _GPU_PYTHON, reason="set HERMES_TEST_DREAM_RSI_GPU_PYTHON to opt into CUDA")
@pytest.mark.parametrize(("task", "shape"), [
    ("layernorm", [16, 64, 256, 256]),
    ("convmax", [4, 32, 32, 128, 128]),
])
def test_full_size_kernelbench_workload_on_cuda(tmp_path, task, shape):
    output = tmp_path / "report.json"
    completed = subprocess.run(
        [_GPU_PYTHON, "-m", "evals.dream_rsi.gpu", "--task", task, "--output", str(output)],
        capture_output=True, text=True, encoding="utf-8", timeout=180, check=False,
        env={**os.environ, "CUDA_CACHE_DISABLE": "1"},
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "completed"
    device = report["device"]
    assert tuple(device["compute_capability"]) >= (7, 5)
    assert device["nvrtc_target"] == "compute_" + "".join(map(str, device["compute_capability"]))
    result = report["results"][task]
    assert result["input_shapes"] == [shape]
    assert result["correctness"] == {"passed": 5, "trials": 5}
    for arm in ("reference", "candidate"):
        assert result[arm]["trials"] == 100
        latency = result[arm]["mean_latency_ms"]
        assert math.isfinite(latency) and latency > 0.0
        assert result[arm]["score"] == pytest.approx(1.0 / latency)
