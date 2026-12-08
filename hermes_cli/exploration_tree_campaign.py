"""A two-round repository search experiment confined to paired Docker trials."""

from dataclasses import dataclass, replace
from pathlib import Path
from subprocess import SubprocessError

from hermes_cli.exploration_analysis import read_json
from hermes_cli.exploration_frontier import Bounds
from hermes_cli.exploration_search_policy import SearchPolicy, fingerprint
from hermes_cli.exploration_tree import collect_tree
from hermes_cli.exploration_tree_learning import MAX_TREES, Cohort, learn_tree
from hermes_cli.exploration_tree_replay import RecordedTree, replay_tree
from hermes_cli.exploration_tree_score import compare
from hermes_cli.exploration_trial import Task, TrialManifest, TrialSetup, prepare_trial, read_manifest
from utils import atomic_json_write


@dataclass(frozen=True)
class Round:
    holdout: TrialManifest
    trial: TrialManifest


@dataclass(frozen=True)
class Campaign:
    bounds: Bounds
    budgets: tuple[int, ...]
    train: TrialManifest
    rounds: tuple[Round, ...]
    final: TrialManifest

    @classmethod
    def load(cls, path: Path) -> "Campaign":
        value = read_json(path)
        required = {"version", "branches", "refinements", "budgets", "train", "rounds", "final"}
        if (not isinstance(value, dict) or value.keys() != required
                or type(value["version"]) is not int or value["version"] != 1):
            raise ValueError("Expected a version 1 repository search campaign manifest.")
        bounds = Bounds(value["branches"], value["refinements"])
        budgets = _budgets(value["budgets"], bounds)
        rounds = value["rounds"]
        if (not isinstance(rounds, list) or len(rounds) != 2
                or any(not isinstance(item, dict) or item.keys() != {"holdout", "trial"} for item in rounds)):
            raise ValueError("A campaign needs exactly two rounds, each with a holdout and a trial manifest.")
        return cls(bounds, budgets, _manifest(path, value["train"]),
                   tuple(Round(_manifest(path, item["holdout"]), _manifest(path, item["trial"])) for item in rounds),
                   _manifest(path, value["final"]))

    @property
    def manifests(self) -> tuple[TrialManifest, ...]:
        return (self.train, *(manifest for stage in self.rounds for manifest in (stage.holdout, stage.trial)), self.final)

    def validate(self) -> None:
        if len(self.final.tasks) < 2:
            raise ValueError("A campaign needs at least two final evaluation tasks.")
        if any(_settings(manifest) != _settings(self.train) for manifest in self.manifests):
            raise ValueError("Campaign manifests must share the provider, model, image, and per-attempt budgets.")
        tasks = [task for manifest in self.manifests for task in manifest.tasks]
        if len({task.id for task in tasks}) != len(tasks) or len({_task_key(task) for task in tasks}) != len(tasks):
            raise ValueError("Campaign task IDs and pinned commit/verifier pairs must be disjoint.")
        if len(self.train.tasks) + 2 * sum(len(stage.trial.tasks) for stage in self.rounds) > MAX_TREES:
            raise ValueError(f"The campaign must keep its replay pool within {MAX_TREES} trees.")

    @property
    def digest(self) -> str:
        cohorts = [[(task.id, *_task_key(task), fingerprint(task.prompt)) for task in manifest.tasks]
                   for manifest in self.manifests]
        return fingerprint([self.bounds.branches, self.bounds.refinements, self.budgets, _settings(self.train), cohorts])


def _budgets(value: object, bounds: Bounds) -> tuple[int, ...]:
    maximum = bounds.max_attempts
    if (not isinstance(value, list) or not 2 <= len(value) <= maximum
            or any(type(limit) is not int or not 1 <= limit <= maximum for limit in value)
            or len(set(value)) != len(value) or maximum not in value):
        raise ValueError(f"Choose at least two distinct campaign budgets including the maximum of {maximum}.")
    return tuple(sorted(value))


def _manifest(campaign_path: Path, value: object) -> TrialManifest:
    if not isinstance(value, str) or not value or "\0" in value:
        raise ValueError("Campaign cohorts must reference trial manifest paths.")
    return read_manifest(campaign_path.parent / value)


def _task_key(task: Task) -> tuple[str, str]:
    return task.commit.lower(), fingerprint(task.verifier)


def _settings(manifest: TrialManifest) -> tuple:
    return manifest.provider, manifest.model, manifest.image, manifest.budgets


@dataclass(frozen=True)
class Experiment:
    campaign: Campaign
    workspace: Path
    setup: TrialSetup

    def collect(self, manifest: TrialManifest, task: Task, path: Path, budget: int,
                policy: SearchPolicy) -> dict:
        bounds = self.campaign.bounds
        return collect_tree(replace(manifest, tasks=[task]), self.workspace / path,
                            branches=bounds.branches, refinements=bounds.refinements,
                            budget=budget, policy=policy, setup=self.setup)

    def discover(self, manifest: TrialManifest, label: str) -> list[Path]:
        paths = [Path(f"{label}-{index}.json") for index in range(1, len(manifest.tasks) + 1)]
        for task, path in zip(manifest.tasks, paths, strict=True):
            self.collect(manifest, task, path, self.campaign.bounds.max_attempts, SearchPolicy())
        return paths

    def cohort(self, name: str, paths: list[Path]) -> Cohort:
        manifest = self.workspace / name
        atomic_json_write(manifest, [path.as_posix() for path in paths], mode=0o600)
        return Cohort.load(manifest)


def _live_result(raw: dict, policy: SearchPolicy, budget: int) -> dict:
    tree = RecordedTree.from_dict(raw)
    result = replay_tree(tree, policy, budget=budget)
    if (tree.status != "completed" or tree.attempt_limit != budget or result["decisions"] != tree.decisions
            or result["coverage"]["replayed_attempts"] != len(tree.attempts)):
        result.update(status="unsupported", outcome="unknown", failure={"code": "live_path_mismatch"})
    return result


def _compare_live(experiment: Experiment, manifest: TrialManifest, label: str,
                  incumbent: SearchPolicy, candidate: SearchPolicy) -> tuple[dict, list[Path]]:
    policies = {"incumbent": incumbent, "candidate": candidate}
    scored = {arm: {budget: [] for budget in experiment.campaign.budgets} for arm in policies}
    pool = []
    pairs = []
    for budget_index, budget in enumerate(experiment.campaign.budgets):
        for index, task in enumerate(manifest.tasks):
            order = list(policies) if (index + budget_index) % 2 == 0 else list(reversed(policies))
            pair = {"task_id": task.id, "budget": budget, "order": order, "trees": {}}
            base_digests = set()
            for arm in order:
                path = Path(f"{label}-{budget}-{index + 1}-{arm}.json")
                raw = experiment.collect(manifest, task, path, budget, policies[arm])
                base_digests.add(raw["base_digest"])
                result = _live_result(raw, policies[arm], budget)
                scored[arm][budget].append(result)
                pair["trees"][arm] = path.as_posix()
                if budget == experiment.campaign.bounds.max_attempts:
                    pool.append(path)
            if len(base_digests) != 1:
                raise ValueError("Paired arms produced different pinned source snapshots.")
            pairs.append(pair)
    evidence = compare(scored["incumbent"], scored["candidate"])
    evidence["pairs"] = pairs
    unknown = sum(row[arm]["outcomes"]["unknown"] for row in evidence["budgets"] for arm in policies)
    evidence["unknown_arms"] = unknown
    if unknown and evidence["gate"] == "improvement":
        evidence["gate"] = "unknown_live_outcome"
    return evidence, pool


def _reusable(experiment: Experiment, paths: list[Path], policy: SearchPolicy) -> list[Path]:
    reusable = []
    for path in paths:
        tree = RecordedTree.from_dict(read_json(experiment.workspace / path))
        if all(replay_tree(tree, policy, budget=budget)["status"] == "completed" for budget in experiment.campaign.budgets):
            reusable.append(path)
    return reusable


def _checkpoint(workspace: Path, report: dict) -> None:
    atomic_json_write(workspace / "report.json", report, mode=0o600)


def _run_round(experiment: Experiment, stage: Round, index: int, report: dict) -> str:
    label = f"round-{index}"
    report["stage"] = label
    _checkpoint(experiment.workspace, report)
    training = Cohort.load(experiment.workspace / report["replay_pool"])
    holdout = experiment.cohort(f"{label}-holdout.json", experiment.discover(stage.holdout, f"{label}-holdout-tree"))
    incumbent = SearchPolicy.from_dict(report["active_policy"])
    learning = learn_tree(training, holdout, incumbent, list(experiment.campaign.budgets))
    learning_path = f"{label}-learning.json"
    atomic_json_write(experiment.workspace / learning_path, learning, mode=0o600)
    candidate = SearchPolicy.from_artifact(learning)
    entry = {"round": index, "incumbent_hash": incumbent.digest, "selected_hash": candidate.digest,
             "training_pool": report["replay_pool"], "learning_report": learning_path}
    report["rounds"].append(entry)
    _checkpoint(experiment.workspace, report)
    if learning["selection_reason"] != "holdout_improvement" or candidate == incumbent:
        return "offline_" + learning["selection_reason"]
    entry["live"], paths = _compare_live(experiment, stage.trial, label, incumbent, candidate)
    if entry["live"]["gate"] != "improvement":
        return entry["live"]["gate"]
    additions = _reusable(experiment, paths, candidate)
    if not additions:
        return "no_reusable_live_trees"
    new_pool = f"pool-{index}.json"
    previous = [path.relative_to(experiment.workspace) for path in training.paths]
    next_training = experiment.cohort(new_pool, previous + additions)
    entry.update(added_trees=[path.as_posix() for path in additions], next_pool_fingerprint=next_training.digest)
    report.update(active_policy=candidate.to_dict(), active_policy_hash=candidate.digest, replay_pool=new_pool)
    _checkpoint(experiment.workspace, report)
    return "improvement"


def _run(experiment: Experiment, report: dict) -> str:
    paths = experiment.discover(experiment.campaign.train, "seed-train")
    experiment.cohort("pool-0.json", paths)
    report["replay_pool"] = "pool-0.json"
    for index, stage in enumerate(experiment.campaign.rounds, start=1):
        reason = _run_round(experiment, stage, index, report)
        if reason != "improvement":
            return reason
    report["stage"] = "final"
    _checkpoint(experiment.workspace, report)
    candidate = SearchPolicy.from_dict(report["active_policy"])
    report["final"], _ = _compare_live(experiment, experiment.campaign.final, "final", SearchPolicy(), candidate)
    return report["final"]["gate"]


def run_campaign(campaign: Campaign, workspace: Path) -> dict:
    campaign.validate()
    workspace.mkdir(mode=0o700)
    workspace = workspace.resolve()
    incumbent = SearchPolicy()
    report = {"version": 1, "kind": "repository-search-campaign", "status": "running", "stage": "seed",
              "campaign_fingerprint": campaign.digest, "budgets": list(campaign.budgets),
              "initial_policy": incumbent.to_dict(), "initial_policy_hash": incumbent.digest,
              "active_policy": incumbent.to_dict(), "active_policy_hash": incumbent.digest, "rounds": []}
    _checkpoint(workspace, report)
    try:
        setup = prepare_trial(campaign.train)
        report.update(image=setup.docker.image, route=setup.identity, per_attempt=campaign.train.budgets)
        _checkpoint(workspace, report)
        reason = _run(Experiment(campaign, workspace, setup), report)
    except KeyboardInterrupt:
        report.update(status="interrupted")
        _checkpoint(workspace, report)
        raise
    except (OSError, RuntimeError, ValueError, SubprocessError):
        report.update(status="failed")
        _checkpoint(workspace, report)
        raise
    report.update(status="completed" if reason == "improvement" else "rejected", reason=reason)
    _checkpoint(workspace, report)
    return report
