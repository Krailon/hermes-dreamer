"""Candidate and scoring entry points copied into disposable benchmark containers."""

from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import pickle
import sys
from types import ModuleType, SimpleNamespace


MAX_RESULT_BYTES = 256 * 1024
RESULT_PREFIX = "HERMES_DREAM_RSI_RESULT "


def _load(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load the benchmark module {name}.")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _math_candidate(task: str) -> dict:
    import numpy as np

    result = _load("program").run_code()
    if isinstance(result, (tuple, list)):
        solution = result[0]
        extras = result[1:]
    else:
        solution, extras = result, ()
    reported = float(extras[0]) if extras and np.isscalar(extras[0]) else None
    if task == "sums_diffs" and not isinstance(solution, np.ndarray):
        solution = list(solution)
    solution = np.asarray(solution, dtype=float).tolist()
    data = {"solution": solution, "reported": reported}
    if task == "autocorrelation_third":
        data["loss"] = float(extras[1]) if len(extras) >= 2 and np.isscalar(extras[1]) else None
        data["n_points"] = int(extras[2]) if len(extras) >= 3 and np.isscalar(extras[2]) else None
    return data


class _LassoResultReader(pickle.Unpickler):  # noqa: S301 - rejects class loading and runs inside the disposable scorer
    def find_class(self, module, name):
        # The upstream Lasso worker emits only primitive timing and validity data.
        raise pickle.UnpicklingError("Expected a primitive Lasso result")


def _score(task: str) -> dict:
    if task != "lasso_path":
        # The optional SimpleTES construction recorder is outside the benchmark.
        construction = ModuleType("simpletes.construction")
        construction.__dict__["capture_construction_if_requested"] = lambda *_args, **_kwargs: None
        sys.modules["simpletes.construction"] = construction
    evaluator = _load("evaluator")
    if task == "lasso_path":
        scratch = Path(__file__).with_name(".lasso")
        scratch.mkdir()
        # The upstream scorer compiles and runs a binary under its temp directory.
        os.environ["TMPDIR"] = str(scratch)
        # One isolated evaluation owns the container's memory budget.
        evaluator._get_memory_limit_bytes = lambda: 1024 ** 3
        evaluator.pickle = SimpleNamespace(load=lambda stream: _LassoResultReader(stream).load(),
                                           UnpicklingError=pickle.UnpicklingError)
    else:
        candidate = json.loads(sys.stdin.buffer.read(MAX_RESULT_BYTES))
        evaluator.run_with_timeout = lambda *_args, **_kwargs: candidate
    result = evaluator.evaluate(str(Path(__file__).with_name("program.py")))
    return {"score": float(result["combined_score"]), "valid": "error" not in result and result["combined_score"] > 0}


def main() -> None:
    action, task = sys.argv[1:]
    if action == "candidate":
        try:
            with redirect_stdout(sys.stderr):
                result = _math_candidate(task)
            encoded = json.dumps(result, allow_nan=False, separators=(",", ":"))
            if len(encoded) > MAX_RESULT_BYTES:
                encoded = '{"rejected":true}'
        except (Exception, SystemExit):  # health: allow BLE001 -- invalid candidate programs are a measured rejection
            encoded = '{"rejected":true}'
    else:
        with redirect_stdout(sys.stderr):
            result = _score(task)
        encoded = json.dumps(result, allow_nan=False, separators=(",", ":"))
    print(RESULT_PREFIX + encoded)


if __name__ == "__main__":
    main()
