"""Check and time both FP32 forwards with the KernelBench measurement protocol."""

from collections.abc import Sequence
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

from .cuda import CudaCompiler
from .workloads import CANDIDATES, KERNELBENCH_REVISION, TASK_IDS, reference_for


CORRECTNESS_TRIALS = 5
TIMING_TRIALS = 100
WARMUPS = 5
SEED = 42
TOLERANCE = 1e-4


def _timing(samples: Sequence[float]) -> dict:
    available = len(samples) == TIMING_TRIALS and all(isfinite(ms) and ms > 0 for ms in samples)
    latency = mean(samples) if available else None
    return {"trials": len(samples), "mean_latency_ms": latency, "score": 1 / latency if latency else None}


def summarize(checks: Sequence[bool], reference_samples: Sequence[float], candidate_samples: Sequence[float]) -> dict:
    reference = _timing(reference_samples)
    candidate = _timing(candidate_samples)
    status, speedup = "unavailable", None
    if not all(checks):
        status = "incorrect"
        candidate["score"] = 0.0
    elif len(checks) != CORRECTNESS_TRIALS:
        candidate["score"] = None
    elif reference["score"] is not None and candidate["score"] is not None:
        status = "measured"
        speedup = reference["mean_latency_ms"] / candidate["mean_latency_ms"]
    return {"status": status, "correctness": {"passed": sum(checks), "trials": len(checks)},
            "reference": reference, "candidate": candidate, "speedup": speedup}


def _make_inputs(torch, fixture, device, seed):
    torch.manual_seed(seed)
    return tuple(x.to(device=device, dtype=torch.float32) for x in fixture.get_inputs())


def _time(torch, device, arms) -> dict[str, list[float]]:
    for _ in range(WARMUPS):
        for _, forward in arms:
            forward()
    torch.cuda.synchronize(device)
    events = {name: [] for name, _ in arms}
    for trial in range(TIMING_TRIALS):
        # Alternate order to share the effects of GPU clock and temperature drift.
        ordered = arms if trial % 2 == 0 else reversed(arms)
        for name, forward in ordered:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            forward()
            end.record()
            events[name].append((start, end))
    torch.cuda.synchronize(device)
    return {name: [start.elapsed_time(end) for start, end in pairs] for name, pairs in events.items()}


def _run_task(torch, task: str, compiler: CudaCompiler, module, device) -> dict:
    checks = []
    timings = {}
    detail = {"task": TASK_IDS[task]}
    try:
        fixture = reference_for(task)
        torch.manual_seed(SEED)
        reference = fixture.Model(*fixture.get_init_inputs()).to(device=device, dtype=torch.float32).eval()
        candidate = CANDIDATES[task](torch, compiler, module, reference)
        for seed in range(SEED, SEED + CORRECTNESS_TRIALS):
            inputs = _make_inputs(torch, fixture, device, seed)
            detail["input_shapes"] = [list(x.shape) for x in inputs]
            expected = reference(*inputs)
            observed = candidate(*inputs)
            checks.append(expected.shape == observed.shape and expected.dtype == observed.dtype
                          and torch.allclose(observed, expected, atol=TOLERANCE, rtol=TOLERANCE))
            del inputs, expected, observed
        inputs = _make_inputs(torch, fixture, device, SEED + CORRECTNESS_TRIALS)
        arms = [("reference", lambda: reference(*inputs))]
        if all(checks):
            arms.append(("candidate", lambda: candidate(*inputs)))
        timings = _time(torch, device, arms)
    except RuntimeError as error:
        detail["error"] = str(error)
    return {**detail, **summarize(checks, timings.get("reference", []), timings.get("candidate", []))}


def _measure(tasks: tuple[str, ...], index: int, report: dict) -> None:
    import torch

    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use the benchmark's CUDA PyTorch environment and check the NVIDIA driver.")
    if index < 0 or index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index {index} is unavailable.")
    with torch.cuda.device(index), torch.inference_mode():
        device = torch.device("cuda", index)
        capability = torch.cuda.get_device_capability(device)
        if capability < (7, 5):
            raise RuntimeError(f"The CUDA benchmark requires compute capability 7.5 or newer, found {capability}.")
        # Initialize PyTorch's primary context before loading the NVRTC module.
        torch.empty(1, device=device)
        torch.backends.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        report["device"] = {"index": index, "name": torch.cuda.get_device_name(device),
                            "compute_capability": list(capability),
                            "total_memory_bytes": torch.cuda.get_device_properties(device).total_memory}
        report["software"].update(pytorch=str(torch.__version__), cuda_runtime=torch.version.cuda,
                                  cudnn=torch.backends.cudnn.version())
        compiler = CudaCompiler(capability)
        report["software"].update(nvrtc=compiler.nvrtc_version, cuda_driver_api=compiler.driver_api)
        report["device"]["nvrtc_target"] = compiler.architecture
        with compiler.load(Path(__file__).with_name("kernels.cu").read_bytes()) as module:
            for task in tasks:
                report["results"][task] = _run_task(torch, task, compiler, module, device)


def run(tasks: tuple[str, ...], index: int) -> dict:
    report = {"kind": "dream-rsi-kernelbench-cuda", "version": 1, "kernelbench_revision": KERNELBENCH_REVISION,
              "protocol": {"precision": "fp32", "seed": SEED, "atol": TOLERANCE, "rtol": TOLERANCE,
                           "correctness_trials": CORRECTNESS_TRIALS, "timing_trials": TIMING_TRIALS,
                           "warmups": WARMUPS, "timing_method": "cuda_event"},
              "device": None, "software": {"python": sys.version.split()[0]}, "results": {}}
    try:
        _measure(tasks, index, report)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        report["error"] = str(error)
    for task in tasks:
        if task not in report["results"]:
            report["results"][task] = {"task": TASK_IDS[task], **summarize([], [], [])}
    report["status"] = ("completed" if "error" not in report
                        and all(result["status"] == "measured" for result in report["results"].values())
                        else "inconclusive")
    return report
