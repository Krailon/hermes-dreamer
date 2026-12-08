"""Opt-in CPU benchmarks using the pinned SimpleTES tasks."""

from dataclasses import replace
from pathlib import Path
import re
from subprocess import SubprocessError
from time import monotonic

from hermes_cli.exploration_search_policy import SearchPolicy
from hermes_cli.exploration_tree import collect_tree
from hermes_cli.exploration_tree_learning import Cohort, learn_tree
from hermes_cli.exploration_tree_replay import replay_live_path
from hermes_cli.exploration_tree_score import compare
from hermes_cli.exploration_trial import Task, TrialManifest, TrialSetup, prepare_trial
from hermes_cli.exploration_trial_sandbox import TrialDocker
from utils import atomic_json_write

from .upstream_assets import FINAL, HOLDOUT, SMOKE, TRAIN, load, prepare
from .upstream_scoring import Evaluator, _VERIFICATION_SECONDS


_BUDGETS = (2, 4)
_TURN_BUDGET = {"max_iterations": 8, "turn_seconds": 180, "command_seconds": 60}
_OUTPUT_TOKENS = 2048
_REPORT = "report.json"


def add_command(commands) -> None:
    parser = commands.add_parser("upstream", help="Benchmarks on the pinned upstream CPU tasks")
    actions = parser.add_subparsers(dest="upstream_action", required=True)
    prep = actions.add_parser("prepare", help="Fetch the pinned tasks into a workspace")
    prep.add_argument("--workspace", type=Path, required=True)
    prep.set_defaults(handler=_prepare)
    for name, handler, description in (
        ("smoke", _smoke, "Run a hosted Lasso exploration or check all seed scores locally"),
        ("compare", _compare, "Learn on math tasks and compare the qualified policy with FIFO"),
    ):
        action = actions.add_parser(name, help=description)
        action.add_argument("--workspace", type=Path, required=True)
        action.add_argument("--output", type=Path, required=True, help="New directory for this run and its report")
        action.add_argument("--image", required=True, help="Local Docker image ID or digest")
        action.add_argument("--provider", required=name == "compare")
        action.add_argument("--model", required=name == "compare")
        if name == "smoke":
            action.add_argument("--seed-only", action="store_true", help="Evaluate all five seeds without model calls")
        action.set_defaults(handler=handler)


def _prepare(args) -> int:
    try:
        result = prepare(args.workspace)
    except SubprocessError as exc:
        raise ValueError("Could not prepare the pinned Git seeds.") from exc
    print(f'Prepared {len(result["tasks"])} pinned SimpleTES tasks in {args.workspace / "assets"}.')
    return 0


def _manifest(args, task: Task) -> TrialManifest:
    return TrialManifest(args.provider, args.model, args.image, [task],
                         {**_TURN_BUDGET, "verify_seconds": _VERIFICATION_SECONDS[task.id]})


def _setup(manifest: TrialManifest) -> TrialSetup:
    from hermes_cli.env_loader import load_hermes_dotenv

    load_hermes_dotenv()
    setup = prepare_trial(manifest)
    settings = {**setup.profile_settings, "agent": {
        **setup.profile_settings["agent"], "api_max_retries": 1, "auto_recovery_cycles": 0,
    }}
    return replace(setup, identity={**setup.identity, "attempts": 1, "recovery": 0},
                   profile_settings=settings, max_output_tokens=_OUTPUT_TOKENS)


def _evaluators(workspace: Path, tasks: dict[str, Task]) -> dict[str, Evaluator]:
    return {name: Evaluator(name, (workspace / "assets" / name / "evaluator.py").read_bytes()) for name in tasks}


def _begin(args, metadata: dict, *, hosted: bool) -> dict:
    if not re.fullmatch(r"(?:[^\s@]+@)?sha256:[0-9a-f]{64}", args.image):
        raise ValueError("Specify the local benchmark image by ID or digest.")
    if hosted and (not args.provider or args.provider.lower() == "auto" or not args.model):
        raise ValueError("Hosted benchmarks require an explicit --provider and --model.")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    return {"version": 1, "kind": f"upstream-dream-rsi-{args.upstream_action}",
            "status": "running", "assets": metadata, "requested_image": args.image}


def _checkpoint(output: Path, report: dict) -> None:
    atomic_json_write(output / _REPORT, report, mode=0o600)


def _seed_scores(docker: TrialDocker, tasks: dict[str, Task], evaluators: dict[str, Evaluator]) -> dict:
    return {name: evaluators[name].verify(docker, (task.repository / "program.py").read_bytes())
            for name, task in tasks.items()}


def _measure(args, task: Task, evaluator: Evaluator, setup: TrialSetup, label: str,
             *, policy: SearchPolicy, budget: int, branches: int = 2) -> dict:
    path = args.output / f"{label}.json"
    started = monotonic()
    tree = collect_tree(_manifest(args, task), path, branches=branches, refinements=1, budget=budget,
                        policy=policy, setup=setup, verifier=evaluator)
    replay = replay_live_path(tree, policy, budget)
    return {"tree": path.name, "base_digest": tree["base_digest"],
            "wall_elapsed_ms": round((monotonic() - started) * 1000), "replay": replay}


def _smoke(args) -> int:
    metadata, tasks = load(args.workspace)
    evaluators = _evaluators(args.workspace, tasks)
    report = _begin(args, metadata, hosted=not args.seed_only)
    _checkpoint(args.output, report)
    if args.seed_only:
        docker = TrialDocker(args.image)
        report.update(image=docker.image, mode="seed_only", seeds=_seed_scores(docker, tasks, evaluators))
        complete = all(result["outcome"] == "pass" for result in report["seeds"].values())
    else:
        setup = _setup(_manifest(args, tasks[SMOKE]))
        report.update(mode="hosted", image=setup.docker.image, route=setup.identity,
                      budgets=_manifest(args, tasks[SMOKE]).budgets, max_output_tokens=_OUTPUT_TOKENS)
        report["lasso"] = _measure(args, tasks[SMOKE], evaluators[SMOKE], setup, "lasso",
                                   policy=SearchPolicy(), budget=2, branches=1)
        replay = report["lasso"]["replay"]
        costs = replay["costs"]["root_harness_requests"]
        complete = (replay["status"] == "completed" and len(replay["attempt_ids"]) == 2
                    and replay.get("scores", {}).get("missing_attempts") == 0 and replay["outcome"] == "pass"
                    and costs["missing_attempts"] == 0 and costs["known_sum"] >= 2)
    report["status"] = "completed" if complete else "inconclusive"
    _checkpoint(args.output, report)
    print(f'{report["status"]}: {args.output / _REPORT}')
    return 0 if complete else 1


def _cohort(output: Path, label: str, measurement: dict) -> Cohort:
    path = output / f"{label}-cohort.json"
    atomic_json_write(path, [measurement["tree"]], mode=0o600)
    return Cohort.load(path)


def _final_pairs(args, tasks, evaluators, setup, candidate, report) -> dict:
    policies = {"incumbent": SearchPolicy(), "candidate": candidate}
    observations = {arm: {budget: [] for budget in _BUDGETS} for arm in policies}
    for budget_index, budget in enumerate(_BUDGETS):
        for task_index, name in enumerate(FINAL):
            order = tuple(policies) if (budget_index + task_index) % 2 == 0 else tuple(reversed(policies))
            pair = {"task_id": name, "budget": budget, "order": order, "arms": {}}
            for arm in order:
                result = _measure(args, tasks[name], evaluators[name], setup, f"{name}-{budget}-{arm}",
                                  policy=policies[arm], budget=budget)
                observations[arm][budget].append(result["replay"])
                pair["arms"][arm] = result
            if len({arm["base_digest"] for arm in pair["arms"].values()}) != 1:
                raise ValueError("The paired arms used different seed snapshots.")
            report["pairs"].append(pair)
            _checkpoint(args.output, report)
    return compare(observations["incumbent"], observations["candidate"], scored=True)


def _compare(args) -> int:
    metadata, tasks = load(args.workspace)
    evaluators = _evaluators(args.workspace, tasks)
    report = _begin(args, metadata, hosted=True)
    _checkpoint(args.output, report)
    setup = _setup(_manifest(args, tasks[TRAIN]))
    report.update(image=setup.docker.image, route=setup.identity, budgets=_BUDGETS, branches=2, refinements=1,
                  per_attempt={name: _manifest(args, tasks[name]).budgets for name in (TRAIN, HOLDOUT, *FINAL)},
                  max_output_tokens=_OUTPUT_TOKENS, pairs=[])
    incumbent = SearchPolicy()
    cohorts = []
    for label, name in (("train", TRAIN), ("holdout", HOLDOUT)):
        result = _measure(args, tasks[name], evaluators[name], setup, label, policy=incumbent, budget=max(_BUDGETS))
        cohorts.append(_cohort(args.output, label, result))
        report[label] = result
        _checkpoint(args.output, report)
    proposal_route = {key: setup.route.get(key) for key in ("provider", "base_url", "api_key", "api_mode")}
    proposal_route["model"] = args.model
    learning = learn_tree(*cohorts, incumbent, list(_BUDGETS), scored=True, proposal_route=proposal_route)
    atomic_json_write(args.output / "learning.json", learning, mode=0o600)
    report.update(learning="learning.json", selection_reason=learning["selection_reason"],
                  policy=learning["selected_policy"], policy_hash=learning["selected_policy_hash"])
    _checkpoint(args.output, report)
    if learning["selection_reason"] == "holdout_improvement":
        candidate = SearchPolicy.from_dict(learning["selected_policy"])
        report["final"] = _final_pairs(args, tasks, evaluators, setup, candidate, report)
        report["status"] = "completed"
    else:
        report["status"] = "no_qualified_policy"
    _checkpoint(args.output, report)
    print(f'{report["status"]}: {args.output / _REPORT}')
    return 0
