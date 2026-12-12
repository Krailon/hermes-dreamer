# Dream-RSI Integration Roadmap for Hermes Agent

## 1. Objective

Implement a native Dream-RSI-inspired recursive self-improvement loop in the Hermes agent harness, building on the exploration-policy and replay infrastructure introduced by Nagisa-3000 in [Hermes PR #122498](https://github.com/NousResearch/hermes-agent/pull/122498).

The goal is to improve how Hermes orchestrates its existing capabilities through experience: when to continue, stop, branch, delegate, retry, backtrack, verify, select an authorized model, and allocate inference budgets. The initial scope is improvement of exploration policies, not model-weight training or unrestricted modification of the harness itself.

## 2. Starting point

- Official upstream: [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent)
- Foundation fork: [Nagisa-3000/hermes-agent](https://github.com/Nagisa-3000/hermes-agent)
- Foundation branch: `codex/dream-rsi-replay-seam`
- Upstream PR: [#122498 — feat(agent): add replayable exploration policy seam](https://github.com/NousResearch/hermes-agent/pull/122498)
- Related upstream proposal: [Issue #117030 — Replay-based self-improvement for Hermes exploration policies](https://github.com/NousResearch/hermes-agent/issues/117030)
- Research references include the [Dream-RSI paper](https://arxiv.org/abs/2609.14858) and the [Google Research implementation](https://github.com/google-research/dream-rsi).
- `dream-rsi-next` carries the integration on the newer Hermes main. `dream-rsi` preserves the original integration stack and `dream-rsi-foundation` marks the imported PR snapshot if the foundation branch was created.

The project is based on an independently maintained, upstream-tracking Hermes fork. Preserve the foundation commits and their authorship. Avoid making the integration dependent on Nagisa's mutable development branch.

## 3. Feature implementation status

| Capability | Arithmetic benchmark | Ordinary Hermes sessions | Repository search |
| --- | --- | --- | --- |
| Capture and verification | Versioned discovery trees record attempts and scores from an exact integer verifier. | Opt-in captures record request and retry decisions, response backtracking, and linked delegation outcomes. Operators can attach project verification to a captured turn. | Phase 6 collects bounded repository discovery trees with independent verification for each attempt. |
| Policy actions and replay | Policies choose starts, refinements, and stopping. Offline replay follows reachable branches. | The retry policy bounds the transient API retry gate. Opted-in interactive CLI turns can run verified repository search and cap direct children. | Phase 7 replays branch choices, traversal order, parallel groups, and stopping over recorded repository attempts. Live collection shares the serial decision interface. |
| Candidate generation | The Hermes auxiliary client proposes bounded JSON policies using benchmark training traces. | Local learning ranks two retry ceilings and checks the nomination on separate holdout captures. | Phase 8 proposes and refines constrained search policies across collections of repository trees and multiple budgets. |
| Validation and deployment | Tool-free sessions enforce an attempt budget. The registry supports offline shadow, resumable canaries, manual promotion, and rollback. | Paired trials use disposable Docker workspaces. The profile registry supports explicit promotion, disable, rollback, and operator-run monitoring. | Phase 9 validates learned policies in paired Docker trials on fresh tasks. Phase 10 extends deployment to ordinary sessions. |
| Repeated improvement | The benchmark cycle checkpoints collection through canary and pauses for manual promotion. | An operator-started cycle can promote a one-attempt reduction with per-invocation authorization and two passing paired cohorts. | Phase 9 demonstrates repeated search-policy learning and redeployment on repository tasks. |

Existing explicit verifier scores and replay coverage reporting should be preserved and extended. Unverified outcomes must not silently become successes or failures.

## 4. Architectural direction

**Keep Dream-RSI's optimizer modular while integrating its instrumentation and policy execution natively into Hermes.**

The online Hermes harness should own task execution, tool use, delegation, exploration event capture and enforcement of runtime constraints. A separate optimizer should consume historical exploration records and produce candidate exploration policies. The harness should only execute policies that conform to a narrow, versioned contract and have passed the required validation and promotion gates.

```mermaid
flowchart TD
    A[Hermes runtime: online task execution] --> B[Exploration events and discovery trees]
    B --> C[Historical trajectories and verified outcomes]
    C --> D[Modular offline Dream-RSI optimizer]
    D --> E[Versioned candidate exploration policies]
    E --> F[Sandbox and offline replay]
    F --> G[Holdout evaluation and shadow or canary testing]
    G --> H{Promotion criteria met?}
    H -->|Yes| I[Versioned active policy]
    H -->|No| J[Reject or revise candidate]
    J --> D
    I --> A
    I --> K[Monitoring and rollback]
    K --> I
```

### 4.1 Native Hermes integration

- Extend the existing replay seam rather than introducing a competing orchestration engine.
- Instrument decisions at stable points in the agent lifecycle, including nested or delegated execution where applicable.
- Use a versioned event schema with task, run, decision and branch identifiers; record policy versions, available actions, costs and verifier outcomes where available.
- Keep instrumentation optional or appropriately bounded so existing Hermes behavior and performance remain acceptable.
- Preserve the existing default policy and provide a configuration switch to disable the new integration.

### 4.2 Modular optimizer

- Keep policy generation, offline replay, candidate evaluation and optimization logic separate from the live agent loop.
- Adapt relevant ideas or components from Google's Dream-RSI implementation rather than assuming its APIs or task representation directly match Hermes.
- Use a small, explicit interchange contract for trajectory data and policy artifacts. Version schemas and validate them at the boundary.
- Allow independent testing and execution of the optimizer without a running Hermes agent. Keep optimizer scheduling and implementation details replaceable.
- Prefer a constrained policy representation or isolated execution of policy code over importing arbitrary generated Python into the trusted harness process.

### 4.3 Replay and evaluation

- Replay recorded decisions without new model calls wherever the historical data supports it.
- Do not invent outcomes for unexplored branches. Report unsupported decisions, coverage, and evaluation uncertainty separately from measured performance.
- Use explicit task-level verifiers; retain unknown/unscored outcomes as such.
- Evaluate candidate policies against the incumbent on held-out tasks or trajectories, not only the data used to generate them.
- Track task success, inference cost, latency, tool usage, replay coverage and regressions. Define promotion thresholds before evaluating candidates.

### 4.4 Validation, promotion and runtime authority

- Treat generated policies as untrusted artifacts. Restrict their actions, resource consumption, filesystem access, network access and access to secrets.
- Keep credentials, tool permissions, user approval requirements and safety boundaries outside the learned policy's authority. Policies may choose among authorized actions, not expand their own authority.
- Begin with human-approved promotion. Add automated promotion only within explicit, externally enforced limits once evaluation and rollback are reliable.
- Use shadow execution where practical, then bounded canary deployment; monitor outcomes and restore the previous policy when regression thresholds are exceeded.
- Keep policy versions, evaluation evidence, promotion decisions and rollback history auditable. Avoid giving the optimizer authority to alter its own promotion gates or verifier definitions.
- Minimize sensitive content in stored trajectories and define retention and access controls before collecting real user data.

## 5. Suggested implementation sequence

Phases 0–5 establish the audit, arithmetic benchmark, and ordinary-session retry loop. Phases 6–9 add verified repository tree collection, replay, offline search-policy learning, and repeated redeployment in Docker trials. Phase 10 deploys validated search and delegation policies in opt-in interactive CLI sessions.

### Phase 0 — Audit and establish a baseline

- [x] Inspect the actual branch, foundation tag (if present), commit history, repository instructions, replay seam, event schemas, and relevant tests.
- [x] Compare the imported PR with official upstream `main` and assess integration conflicts before changing behavior.
- [x] Run the existing targeted tests and the relevant baseline test suite and document any pre-existing failures.
- [x] Map existing extension points and document which roadmap features are already implemented, partial, or absent.
- [x] Review the official Dream-RSI research code and identify reusable concepts, adapters, and applicable license obligations.

The audit confirmed `dream-rsi-foundation` at `ccc8572006`. A comparison with the local
`upstream/main` snapshot (`ada538d862`) found a conflict in `agent/trajectory.py` around upstream's
redaction before trajectory persistence. We kept the current fork base and noted that the next
upstream sync needs to preserve that redaction.

The Linux baseline passed 15 foundation tests and 134 adjacent tests covering verification, turn
finalization, retry, budgets, and delegation. The full repository suite was outside the baseline run.
The research review identified frozen discovery trees and a shared live and replay decision
interface as concepts to implement natively in Hermes, without importing Google code or datasets.

### Phase 1 — Improve observability and verification

- [x] Capture runtime decisions, response backtracking, and linked synchronous, background, and nested delegation outcomes.
- [x] Attach explicit arithmetic and project verification evidence and preserve unknown outcomes.
- [x] Exercise profile isolation, bounded retention, metadata-only capture, compatibility, and failure isolation through tests.

#### Opt-in Hermes runtime capture

Enable capture for the active Hermes profile and run a task in the project workspace:

```bash
hermes config set exploration.capture true
hermes exploration list
hermes exploration show "$RUN_ID"
hermes verify /path/to/project --exploration-run "$RUN_ID"
```

Captures default to disabled. The profile-local store records opaque IDs, decisions, operational
statuses, branch links, and available usage. Background completions link to their original branch
after the parent returns. The store retains up to 200 runs, 1,000 events per run, and 20 verification
receipts per run. It hides expired records after 30 days and prunes them on new capture. Recorder
failures leave the turn result intact.

An attachment requires a finished capture in the same profile and resolved local workspace.
Verification describes that workspace at check time. Full checks can provide a pass or fail.
Partial, skipped, timed-out, and unavailable checks leave the attached outcome unknown. The store
keeps no prompts, answers, command bodies, tool output, or raw workspace paths. Schema v2 also
retains up to 1,000 root retry-budget decisions per run. Older captures remain readable and can
provide retry signals for candidate nomination.

The Linux run passed 183 targeted tests and all 14 repository checks. The capture tests exercised
provider retries, discarded responses, nested and background delegation, and profile isolation.

#### Benchmark collection milestone

From the source checkout with the Hermes development environment active, run:

```bash
python -m evals.dream_rsi collect --seed 0 --tasks 1 --output dream-rsi-run.json
```

The collector resolves the configured Hermes route, with optional `--provider` and `--model`
overrides, and runs synthetic arithmetic tasks in temporary benchmark sessions. Each task gets two
independent starts and one refinement per usable integer answer. It checkpoints completed task trees
to the requested new JSON file. The records in `agent/exploration_benchmark.py` contain identifiers,
parent links, verifier outcomes, and available usage measurements. The legacy trajectory sidecar and
v1 replay contract remain independent of this benchmark format.

`tests/agent/test_exploration_benchmark.py` exercises the command through the real Hermes runtime
with a local scripted provider. It checks refinement links, pass/fail/unknown outcomes, usage,
metadata-only output, and isolation from regular agent runs. The Linux regression run passed 151
tests across the collector, foundation, and adjacent runtime suites during milestone 1.

### Phase 2 — Expand offline policy evaluation

- [x] Replay supported counterfactual choices on benchmark trees.
- [x] Report benchmark coverage, incumbent comparisons, held-out evidence, and recorded costs.
- [x] Exercise benchmark replay and selection with fixture data and a scripted auxiliary response.

#### Benchmark replay and candidate selection milestone

Collect training and holdout files with disjoint task IDs. Runs with different seeds are the simplest
way to create separate cohorts. Then run:

```bash
python -m evals.dream_rsi learn --train train.json --holdout holdout.json --output learning.json
python -m evals.dream_rsi replay --input holdout.json --policy learning.json
```

`learn` makes one request through the Hermes auxiliary client. Use `auxiliary.dream_rsi` in the
profile config to choose its route. The report contains the selected policy, cohort hashes, proposal
results, and paired evidence. `replay` also accepts a standalone policy such as
`{"schema_version":1,"rules":[{"action":"stop","has_pass":true}]}`. It makes no model calls.
Budget reports distinguish verified failures, unknown outcomes, and missing observations, and show
missing cost measurements. New collection records distinguish an ineligible refinement from a
missing observation. Older records infer refinement eligibility from recorded child links.

The fixture suite in `tests/agent/test_exploration_benchmark_replay.py` covers reachable replay,
cost accounting, compatibility, malformed proposals, cohort overlap, and holdout regression. The
Linux run passed 23 targeted collector, replay, and foundation tests and all 14 repository checks.
Candidate generation was verified through the Hermes auxiliary client with a local scripted provider.
The runtime retry workflow below adds replay, nomination, and controlled activation for ordinary Hermes turns.

### Phase 3 — Introduce the modular optimizer

- [x] Define versioned benchmark collections, policy artifacts, and learning reports.
- [x] Generate candidate policies from verified benchmark history and compare them with the incumbent.
- [x] Run holdout-selected policies in isolated Hermes benchmark sessions with a shared live and replay search driver.

#### Shared live and replay benchmark milestone

```bash
python -m evals.dream_rsi run --policy learning.json --holdout holdout.json --seed 10 --tasks 1 --budget 4 --output live.json
python -m evals.dream_rsi replay --input live.json --policy learning.json
```

Use a seed whose task IDs are disjoint from the supplied holdout. `run` checks the selected policy
hash, holdout fingerprint, recomputed improvement, and replay support for both policies at the
requested budget before resolving a provider. It accepts up to 20 tasks and four attempts per task,
uses the same temporary tool-free sessions as `collect`, and records the policy hash, holdout
fingerprint, and budget alongside the executed attempts. Replaying the same policy at that budget
reproduces the recorded path. Other policies may encounter choices the live run never visited.

The Linux run passed 32 targeted tests. The local scripted provider exercised early stopping,
parent-linked refinement, and replay parity. Negative cases verified evidence rejection before
provider resolution.

### Phase 4 — Integrate controlled deployment

- [x] Add a benchmark policy registry and workspace-controlled runtime selection.
- [x] Implement offline shadow evaluation and bounded, resumable benchmark canaries.
- [x] Require manual promotion, audit decisions, and support monitoring-triggered and manual rollback.
- [x] Verify that disabling registered policies restores the built-in benchmark incumbent.
- [x] Deploy a bounded retry policy to matching ordinary root turns with profile-local canary evidence and rollback.

#### Controlled benchmark deployment milestone

Prepare a learning report with disjoint training and holdout collections. Use at least 20 holdout
tasks. `stage` prints the candidate hash used by the subsequent commands.

```bash
python -m evals.dream_rsi stage --workspace rollout --policy learning.json --train train.json --holdout holdout.json --seed 30 --budget 4
python -m evals.dream_rsi shadow --workspace rollout --candidate "$CANDIDATE_HASH"
python -m evals.dream_rsi canary --workspace rollout --candidate "$CANDIDATE_HASH"
python -m evals.dream_rsi promote --workspace rollout --candidate "$CANDIDATE_HASH"
python -m evals.dream_rsi configure --workspace rollout --enabled on
python -m evals.dream_rsi run --workspace rollout --seed 31 --output live.json
python -m evals.dream_rsi monitor --workspace rollout --seed 32 --tasks 5
python -m evals.dream_rsi status --workspace rollout
```

The private SQLite registry starts disabled. Staging replays at the proposed budget against the
current incumbent and requires full support, no lost passes, and at least 10% attempt savings.
Canary freezes 100 fresh tasks, runs the incumbent on all 100, and then runs the candidate on ten
preselected tasks. Rerunning `canary` on the same route skips completed arms. An arm interrupted
before its checkpoint can be retried. Unknown paired outcomes, lost passes, or increased canary
attempts block promotion.

`configure --enabled off` selects the built-in incumbent for workspace runs. `rollback` restores
the previous activation. Explicit `monitor` runs compare the active policy with its predecessor on
fresh tasks and restore that predecessor on a verified lost pass. The audit history records both
operator decisions and automatic rollback.

The Linux run passed 36 targeted tests and 14 repository checks. Scripted rollout tests cover
interruption and resume, route pinning, promotion, disable-to-baseline, and rollback.
See the runtime retry deployment workflow below for ordinary sessions.

### Phase 5 — Close the improvement loop

- [x] Connect benchmark collection, candidate generation, replay, shadow, canary, and manual promotion into a repeatable workflow.
- [x] Require operator authorization through manual promotion or explicit opt-in on an ordinary-session cycle invocation.
- [x] Demonstrate two scripted benchmark cycles with independent arithmetic verification and measured attempt savings.
- [x] Use verified Hermes captures to nominate bounded retry policies and compare them in operator-requested paired trials.
- [x] Support narrowly bounded automatic promotion for ordinary-session retry policies after holdout replay and two fresh paired cohorts.

#### Repeatable benchmark improvement milestone

```bash
python -m evals.dream_rsi cycle --workspace rollout --seed 40 --budget 4
python -m evals.dream_rsi status --workspace rollout
python -m evals.dream_rsi promote --workspace rollout --candidate "$CANDIDATE_HASH"
python -m evals.dream_rsi cycle --workspace rollout --seed 43 --budget 4
```

A cycle reserves three consecutive seeds for 20 training tasks, 20 holdout tasks, and a 100-task
canary cohort. It freezes the incumbent and provider route, collects exhaustive discovery trees,
and learns from the new training cohort and earlier same-route training cohorts. Repeating the
command with the original options skips completed tasks and canary arms. The result `awaiting_promotion`
includes the candidate hash for `promote`. An incumbent change invalidates unfinished cycles.

The two-cycle scripted fixture preserved verified success on all ten paired canary tasks per
cycle. Mean attempts fell from 4 to 1 in the first cycle and from 3 to 2 against the promoted
incumbent in the second. The Linux run passed 39 targeted tests and 14 repository checks.
Scheduled cycles, automated promotion, hosted-provider evaluation, and ordinary-session capture
remain outside this benchmark milestone.

#### Runtime retry policy improvement

Capture and verify ordinary Hermes turns as described in Phase 1. Save two disjoint JSON arrays
of run IDs as `train.json` and `holdout.json` in the active profile's evaluation workspace.
Learning nominates a ceiling of one or two attempts if either would have flagged at least one
verified failure in training. To run standalone replay, save the report's `candidate` object
as `policy.json`. For example, `{"version":1,"max_attempts":2}` caps the gate at two attempts.

```bash
hermes exploration learn --train train.json --holdout holdout.json --output learning.json
hermes exploration replay --runs holdout.json --policy policy.json
hermes exploration trial --report learning.json --tasks tasks.json --output trial.json
```

Replay reports the recorded prefix and the first decision the candidate would change. A diverged,
legacy, or incomplete trace leaves the candidate's outcome and cost unknown. A holdout pass at
a divergence calls for review of the paired-trial evidence.

Use a version 1 `tasks.json` manifest with a configured OpenAI-compatible chat-completions provider,
an explicit model, and a trusted local Docker image pinned by ID or digest. The image needs
`/bin/sh`, `tar`, and the task's runtime and dependencies. Each task specifies an ID, local Git
repository, full commit ID, prompt, and verifier command. Relative repository paths are resolved
from the manifest directory.

```json
{
  "version": 1,
  "image": "sha256:<local image ID>",
  "provider": "custom",
  "model": "configured-model",
  "tasks": [
    {
      "id": "sum-edge-case",
      "repository": "./fixtures/calculator",
      "commit": "<full commit ID>",
      "prompt": "Fix the sum of an empty sequence.",
      "verifier": "python /opt/verifiers/check_sum.py"
    }
  ]
}
```

Both arms start from the pinned commit and get the same route, tools, and budgets. The agent and
verifier run their shell commands in fresh, network-disabled containers with only their arm's
workspace attached. Keep assertions in the verifier command or in the image, outside the editable
checkout. The optional `budgets` object overrides `max_iterations`, `turn_seconds`,
`command_seconds`, and `verify_seconds` (defaults 12, 300, 30, and 60).

The report records verifier outcomes, harness requests, tokens when available, turn time, and
retry interventions. A recommendation requires known outcomes for both arms of every pair, no
lost incumbent pass, at least one candidate intervention, and fewer total harness requests.
The `trial` command executes the candidate in its own arm and produces an exploratory report.
Deployment uses the canary command below to record evidence under operator control. The scripted
CLI exercise covers both a request-saving candidate and rejection after a verified regression.

#### Ordinary session retry policy deployment

Use `learn` to produce `learning.json` and the repository-task manifest format above for the
canary and monitoring cohorts. Run these commands in the profile that should receive the policy.
`stage` prints the candidate `id`.

```bash
hermes exploration deploy stage --report learning.json
hermes exploration deploy canary --candidate "$CANDIDATE_ID" --tasks canary.json
hermes exploration deploy promote --candidate "$CANDIDATE_ID"
hermes exploration deploy status
hermes exploration deploy monitor --tasks monitor.json
```

Staging recomputes nomination and holdout replay from the profile's retained captures. The
canary compares the stage against the current incumbent, using its own fresh tasks. Hermes
records completed pairs in the profile's private registry and resumes them when invoked with
the same manifest and settings. All pairs must have verified outcomes, the candidate must
preserve every incumbent pass, and it must reach a differing retry decision while saving
aggregate harness requests. Promotion requires an explicit operator command at the same
incumbent revision.

The promoted ceiling applies on the next eligible root turn across CLI, TUI, and gateway.
Eligibility requires the same provider, model, HTTP endpoint, chat-completions transport,
streaming setting, and retry and recovery limits as the canary, with a single provider route.
A route change during the turn restores configured retries at the gate. Opt-in captures record
the configured and effective limits and the applied policy ID at each retry decision.

`monitor` uses fresh tasks with the canary's route, image, and budgets. It records unknown
outcomes as inconclusive and restores the predecessor when the predecessor passes a task the
active policy fails. `hermes exploration deploy rollback` restores the predecessor manually.
`hermes exploration deploy disable` returns the profile to configured retries. A running turn
keeps its policy snapshot and the next admitted turn reads the new deployment state.

#### Ordinary session improvement cycle

Use the profile's capture IDs and the task manifest format above. Assign a stable `--id` to
each cycle. The cycle learns, stages, and runs its paired canary. A cycle started without
`--auto-promote` stops at `awaiting_promotion` after a passing canary. Use `deploy promote` with
the reported candidate ID to activate it manually.

```bash
hermes exploration deploy cycle --id retry-01 --train train.json --holdout holdout.json \
  --canary-tasks canary.json

hermes exploration deploy cycle --id retry-01 --train train.json --holdout holdout.json \
  --canary-tasks canary.json --confirmation-tasks confirmation.json --auto-promote
```

Automatic promotion is authorized only for the invocation carrying `--auto-promote`. It must
lower the incumbent's effective retry ceiling by exactly one attempt. At least one holdout run
must have a verified pass, and all verified holdout passes must have complete retry replay with
the same decision path under the candidate. Both paired cohorts must use fresh, disjoint tasks
and the same route, pinned image, and budgets. Each cohort must verify every pair, preserve every
incumbent pass, observe a changed retry decision, and save total harness requests.

Resume using the original capture cohorts and pinned trial manifests. The cycle reuses completed
pairs and a changed incumbent invalidates unfinished work. A verified lost pass rejects the
staged candidate for either promotion path. Other automatic gate failures after a passing canary
leave the stage available for manual review. `deploy status` shows the cycle, evidence, and audit
history. Operator-run monitoring, `rollback`, and `disable` apply to an automatically promoted
policy in the same way as a manually promoted policy.

### Phase 6 — Build verified repository discovery trees

- [x] Run bounded independent branches and parent-linked refinements on a pinned repository task. Give each attempt an isolated workspace and run the same independent verifier on each result.
- [x] Persist a versioned tree with parent and attempt IDs, available actions, artifact lineage, verifier outcomes, and measured costs. Preserve an explicit unknown outcome when verification cannot finish.
- [x] Demonstrate a repeatable repository run whose exported tree contains sibling branches, a child refinement, and both verified and unknown outcomes.

Use the single-task repository manifest format above. The defaults are two root branches and one
refinement per branch. Use `--branches` from 1 to 4 and `--refinements` from 0 to 2.

```bash
hermes exploration collect-tree --tasks tasks.json --output tree.json --branches 2 --refinements 1
```

Roots start from the pinned Git commit. Refinements receive their immediate parent's output in a
fresh workspace. The verifier runs against a separate copy using the same command each time. Keep
the verifier assertions outside the editable checkout. Snapshots are limited to 64 MiB and used as
temporary inputs during collection. The private JSON checkpoints retain the decision frontier,
input and output digests, verifier identity and outcome, and measured requests, tokens, and times.
An interrupted run preserves its completed prefix and marks the export `interrupted`.

The Hermes-owned Git fixture uses a scripted provider and real Docker. It produces two sibling
branches and two refinements with verified pass, verified fail, and unavailable verifier outcomes.
It checks that an untracked binary file reaches the right child and that verifier writes and sibling
files stay isolated. Set `HERMES_TEST_DOCKER_IMAGE` to a local pinned image with `/bin/sh`, `tar`, and
`sha256sum` to repeat the live fixture.

```bash
scripts/run_tests.sh tests/hermes_cli/test_exploration_repository_tree.py \
  -k test_collect_tree_verifies_isolated_repository_branches_in_docker
```

### Phase 7 — Replay alternative repository search policies

- [x] Use one bounded decision interface for live search and offline replay. Support choosing among recorded branches, reordering attempts, selecting parallel groups, and stopping within the evaluation budget.
- [x] Replay a recorded policy and recover its exact decision path. Report replay coverage, verified outcomes, and recorded costs. Mark unrecorded actions as unsupported and retain uncertainty where outcomes or costs are unavailable.
- [x] Replay a second policy that changes branch order or selection, parallel grouping, or stopping. Verify that supported results come from recorded attempts without model calls, tool execution, or verifier reruns.

Replay an existing Phase 6 tree with its recorded decisions, or supply an explicit action plan.
The default budget is the tree's recorded maximum. Set `--budget` to a smaller number to evaluate
plans under a tighter limit.

```bash
hermes exploration replay-tree --tree tree.json
hermes exploration replay-tree --tree tree.json --policy grouped.json --budget 3
```

The example `grouped.json` runs both recorded roots in reverse order as a group, selects one
refinement, then stops. Each member of a group consumes one attempt. All members must be eligible
before the group starts.

```json
{
  "version": 1,
  "steps": [
    {"kind": "run", "attempt_ids": ["branch-2-attempt-0", "branch-1-attempt-0"]},
    {"kind": "run", "attempt_ids": ["branch-1-attempt-1"]},
    {"kind": "stop"}
  ]
}
```

The report includes the supported path, coverage of requested attempts, verdicts, known sums, and
counts of missing measurements. An unsupported selection leaves the overall outcome unknown.
Each group contributes the sum of its recorded attempt times. Wall-clock savings for hypothetical
parallel execution are unmeasured.

For live collection, `hermes exploration collect-tree --tasks tasks.json --output tree.json
--policy serial.json` accepts a plan with one attempt ID per `run` step. The existing serial order
is the default. The Docker fixture checks exact replay of its recorded path and verifies a second
path with reordered roots, a parallel group, and an early stop while Docker and model calls are
blocked during replay.

### Phase 8 — Optimize policies across repository discovery trees

- [x] Use a modular offline loop to propose, score, and refine constrained search policies across accumulated repository trees and multiple compute budgets. Keep the task verifier, tool permissions, and promotion rules under harness control.
- [x] Compare candidates with a fixed incumbent using disjoint training and holdout cohorts. Report verified success, measured compute, and replay coverage at each budget used for comparison.
- [x] Demonstrate a candidate that changes a supported search decision and meets predefined holdout selection criteria. Keep the incumbent when the evidence falls short.

```bash
hermes exploration learn-tree --train train.json --holdout holdout.json --budget 1 --budget 2 --budget 4 --output learning.json
hermes exploration replay-tree --tree holdout/tree.json --policy learning.json --budget 4
```

Each cohort manifest is a JSON array with 1–64 discovery tree paths. Relative paths resolve from
the manifest directory. All run IDs must be unique, and task IDs must be disjoint across cohorts.
Independent runs of the same task can appear within one cohort. Use at least two distinct budgets
that fit every tree. The default budgets are 1 and the smallest tree maximum.

The default incumbent takes the first eligible attempt in collection order on every decision.
Use `--incumbent` to supply a search policy or reuse the selected policy from an earlier learning
report. Both commands accept standalone search policies such as this stop-and-refine policy.

```json
{
  "kind": "repository-search-policy",
  "version": 1,
  "rules": [
    {"action": "stop", "has_pass": true},
    {"action": "refine", "parent_outcome": "fail"}
  ]
}
```

A policy may have up to 12 ordered rules. The first matching rule with an eligible action wins.
Each rule may use `has_pass` and `remaining_at_most` (1–12). A `refine` rule may require a
recorded `parent_outcome` of `pass`, `fail`, or `unknown`. A `start` or `refine` rule may set
`order` to `lowest_branch` (default) or `highest_branch`. The fallback takes the first available
attempt. Decisions only see outcomes after the policy replays their attempts.

`hermes_cli/exploration_tree_learning.py` uses the configured `auxiliary.dream_rsi` route for up
to two proposal rounds with up to three policies each. The first round sees anonymized metadata
for up to 16 training trees. The second round also sees aggregate first-round training scores.
Every candidate is scored on all training trees at every budget. The private JSON report records
cohort and policy fingerprints and includes per-budget and per-run coverage, verdicts, known
requests, tokens and elapsed time, and counts of missing measurements.

Both policies need full replay support and complete request measurements. A candidate must
preserve every incumbent pass and keep each scored outcome known. It must change at least one
supported decision and save root harness requests in aggregate across the cohort and budgets.
Training ties on request savings are broken by verified wins, then proposal order. Only the
training winner is evaluated on holdout. Hermes selects the incumbent if that nomination fails
the holdout gate. Selection is offline. Live redeployment is part of Phase 9.

`tests/hermes_cli/test_exploration_tree_learning.py` exercises the learner and its selection gates.
The Docker fixture in `tests/hermes_cli/test_exploration_repository_tree.py` collects separate
training and holdout tasks and verifies their attempts in real containers. With scripted model
responses, the selected policy prioritized refinement after a failed start. On the holdout
tree at budgets 1, 2, and 4 it cut measured requests from 14 to 10 with full replay coverage,
preserved the incumbent pass at budget 4, and gained a verified pass at budget 2.

### Phase 9 — Demonstrate research parity on repository tasks

- [x] Run at least two rounds of offline policy learning and online redeployment. Add verified trees from each round to the replay pool for the next round.
- [x] Compare the learned policy with fixed exploration on fresh repository tasks, using the same agent, verifiers, and available budgets in both arms. Keep these tasks disjoint from the cohorts used to learn and select the policy.
- [x] Publish a reproducible result on a fresh multi-task cohort that preserves verified success and uses less compute. Include observed savings, replay coverage, unknown outcomes, and regressions.

```bash
hermes exploration cycle-tree --manifest campaign.json --workspace ./repository-campaign
```

Use a new workspace and a campaign manifest like the following. Each path points to a version 1
trial manifest and resolves from the campaign manifest directory.

```json
{
  "version": 1,
  "branches": 2,
  "refinements": 1,
  "budgets": [2, 4],
  "train": "seed-train.json",
  "rounds": [
    {"holdout": "holdout-1.json", "trial": "trial-1.json"},
    {"holdout": "holdout-2.json", "trial": "trial-2.json"}
  ],
  "final": "fresh-tasks.json"
}
```

Choose at least two attempt budgets including the structural maximum. Every cohort uses the same
provider, model, Docker image, and per-attempt budgets. Reserve distinct task IDs and commit/verifier
pairs for every cohort, and put at least two tasks in the final cohort.

The first round learns against FIFO. Each round checks its offline nominee on a live paired trial
against the current incumbent. The campaign pins one route, runs both arms from the same commit in
separate Docker workspaces, and replays each arm's own recorded decisions. A passing candidate
preserves every incumbent pass, has full replay coverage and complete request measurements, changes
a search decision, and saves requests in aggregate. An unknown outcome in either arm blocks the
round. The campaign adds reusable verified maximum-budget trees to the replay pool before advancing
the incumbent. The final evaluation compares the resulting policy with the original FIFO on tasks
reserved before learning.

The workspace holds the trees, versioned replay-pool manifests, both Phase 8 learning reports, and
`report.json` with paired live evidence. Discovery trees record the actual attempt cap separately
from the structural maximum so `replay-tree` uses the original cap by default. A rejected or
interrupted campaign keeps its evidence. To rerun, choose a new workspace. Policy activation is
local to the experiment. Phase 10 covers profile deployment.

#### Reproducible Docker result

The benchmark ran real Hermes turns and independent verifiers in Docker with scripted loopback
providers for repository work and policy proposals. Both live rounds added two verified trees
to the replay pool. The first policy stopped after a pass. The second prioritized refinement
after a failed start.

| Comparison | Root requests, baseline → learned | Verified passes, baseline → learned |
| --- | ---: | ---: |
| Round 1 vs. FIFO | 12 → 10 | 1 → 1 |
| Round 2 vs. round 1 | 10 → 8 | 1 → 2 |
| Final two fresh tasks vs. FIFO | 24 → 16 | 2 → 4 |

Totals span attempt budgets 2 and 4. Every live path replayed in full, with zero unknown arm
outcomes and zero lost passes. The final policy saved a third of root requests and gained a
verified pass on both fresh tasks at budget 2.

```bash
HERMES_TEST_DOCKER_IMAGE=debian:trixie-20261020-slim@sha256:62bd423aeee912639ca8ee681c2b762cb3e25137e0a92b20be455898a9f034ad \
  scripts/run_tests.sh tests/hermes_cli/test_exploration_tree_campaign.py \
  -k test_cycle_tree_redeploys_twice_and_evaluates_fresh_tasks_in_docker
```

### Phase 10 — Deploy broader search policies to ordinary sessions

- [x] Start with bounded stopping and refinement in opt-in profiles. Extend eligibility to branch selection and delegation budgets after collecting and verifying evidence for those actions.
- [x] Reuse the profile registry, canary, monitoring, disable, and rollback workflows. Demonstrate in live paired trials that each new action respects the profile’s existing permissions and budgets.
- [x] Verify that eligible ordinary turns use the promoted search policy. Demonstrate that disabling the policy restores incumbent behavior and that monitoring restores the predecessor after a verified regression.

The initial rollout targets the local interactive `hermes chat` CLI. The CLI's gateway owner binds
each verified task to the authenticated submission that selected it. The scripted prelude uses the
normal tool dispatcher. The tool consumes the task authorization once and gets the pinned source,
prompt, verifier, and limits from the profile's task manifest.

For repository search, enable the `verified-repository` plugin and give the session the `terminal`
and `verified_repository` toolsets. Configure the profile's terminal backend as Docker.

```yaml
exploration:
  search:
    enabled: true
    tasks_manifest: verified-tasks.json
  delegation:
    enabled: true
```

Both policies are opt-in. Configure only the sections you use. The manifest path resolves from the
profile directory. It uses the version 1 trial manifest format and lists the tasks available to
`/explore-task <task-id>`. The task runs from pinned Git in disposable Docker workspaces and
returns its verified outcome, attempt path, and measured costs to the turn. The profile's command
denials and the owning turn's remaining compute limits apply.

```bash
hermes exploration deploy search stage --report learning.json --train train.json --holdout holdout.json
hermes exploration deploy search canary --candidate "$CANDIDATE_ID" --tasks fresh-canary.json
hermes exploration deploy search promote --candidate "$CANDIDATE_ID"
hermes exploration deploy search monitor --tasks fresh-monitor.json
hermes exploration deploy delegation stage --max-children 1
```

Search staging recalculates training and holdout scores over the original trees. Promote verified
stopping and refinement before introducing branch selection. Delegation has its own canary,
promotion, and monitoring commands under `deploy delegation`. The first rollout verifies the
inherited default delegation route with leaf children (`delegation.orchestrator_enabled: false`).
The ceiling counts direct children
across the whole root turn. Existing batch validation, concurrency, approvals, and delivery
continue to apply.

`status` reports each lane's independent activation and paired evidence. `rollback` restores
the previous activation, and `disable` returns search to FIFO or delegation to the profile's
configured behavior. Monitoring rolls back on a verified pass-to-fail regression. Unknown
verification outcomes leave the active policy in place.

#### Reproducible interactive CLI and Docker result

The fixture uses scripted loopback model responses, real Hermes turns, pinned Docker workspaces,
and independent verifiers. At attempt budgets 2 and 4, the stopping and refinement canary reduced
requests from 12 to 8. The branch selection canary reduced requests from 8 to 4 against that
predecessor. Both preserved all verified passes. The delegation canary reduced combined root
and child requests from 6 to 5, kept its verified pass, and exercised the child ceiling.

The interactive test ran the branch policy, restored the predecessor after a verified monitoring
regression, and restored FIFO after disable. It also exercised delegation enforcement and manual
rollback. Separate tests cover profile-scoped command denials, an exhausted owning turn budget,
native CLI authorization, an inconclusive canary, and route drift.

```bash
HERMES_TEST_DOCKER_IMAGE=debian:trixie-20261020-slim@sha256:62bd423aeee912639ca8ee681c2b762cb3e25137e0a92b20be455898a9f034ad \
  scripts/run_tests.sh tests/hermes_cli/test_exploration_policy_deploy.py
```

### Phase 11 — Benchmark against upstream CPU workloads

- [x] Integrate the pinned SimpleTES math and Lasso workloads with Hermes’s Docker benchmark runner.
- [x] Compare fixed and learned search using numeric scores, measured requests, and replay coverage.
- [ ] Run the hosted Lasso smoke and the small paired math pilot with an approved model and budget.

The benchmark uses the [SimpleTES revision pinned by Dream-RSI](https://github.com/google-research/dream-rsi/blob/main/scripts/fetch_tasks.sh).
The prepare command downloads the problem statements, seeds, and scorers into the workspace and
records their hashes and license. Each arm starts from the same pinned Git seed. Math programs
submit data from one networkless container to the upstream scorer in another. The Lasso scorer
compiles and times the solver inside its own disposable workspace.

```bash
docker build -t hermes-dream-rsi-cpu -f evals/dream_rsi/upstream.Dockerfile evals/dream_rsi
image="$(docker image inspect --format '{{.Id}}' hermes-dream-rsi-cpu)"
work="$(mktemp -d)"
python -m evals.dream_rsi upstream prepare --workspace "$work"
python -m evals.dream_rsi upstream smoke --workspace "$work" --image "$image" \
  --output "$work/seeds" --seed-only
```

All five published seeds scored successfully in the local Docker check, with zero model calls.
The image ID was
`sha256:f19db599d44e5c08c2622912410967f4f3e13073371dc59e83a53ed50e700f60`.

| Seed | Upstream combined score |
| --- | ---: |
| Sum–Difference | 1.059793 |
| Autocorrelation | 0.460858 |
| Circle Packing 26 | 1.390317 |
| Circle Packing 32 | 1.722894 |
| Lasso path | 0.033750 |

The Lasso score depends on machine timing and the evaluator’s sampled inputs.

The hosted commands require an explicit Hermes provider and model that resolve to a chat
completions route. Use an approved provider project before running them. A full pilot schedules
at most 34 exploration attempts and two policy proposal calls. Each attempt has an eight-iteration
limit, a 180-second turn budget, and a 2,048-token output cap per model response.

```bash
python -m evals.dream_rsi upstream smoke --workspace "$work" --image "$image" \
  --output "$work/lasso" --provider "$provider" --model "$model"
python -m evals.dream_rsi upstream compare --workspace "$work" --image "$image" \
  --output "$work/compare" --provider "$provider" --model "$model"
```

The pilot trains on Sum–Difference and checks its nomination on Autocorrelation. If a policy
qualifies, the frozen policy and FIFO each run on Circle Packing 26 and 32 at budgets two and four.
Each report includes best scores, measured requests and tokens, elapsed time, replay coverage,
and unscored attempts. Candidate rejection scores zero. Unavailable measurements are recorded
as unknown. A comparison counts as an improvement only if every measured best score is
preserved, total request cost stays at or below the incumbent’s, and either scores or request
cost improve. When no policy qualifies, the learning report records the reason.

The default tests cover score handling and replay. Use the CPU image to run the scripted
end-to-end comparison through Docker.

```bash
HERMES_TEST_DOCKER_IMAGE="$image" scripts/run_tests.sh tests/evals/test_dream_rsi_upstream.py
```

The scripted Docker fixture preserved every measured score and cut root requests from 24 to 8
across its four final pairs, with full replay coverage and no unknown scores. It uses controlled
model responses and a fixture scorer.

A second Docker run used the published math scorers and a loopback model that kept each pinned
seed program. Its scripted proposer emitted the rule to stop after a valid result. This compares
the cost of that rule against FIFO under fixed model behavior. All four final pairs had full
replay coverage and zero unknown scores.

| Final task | Attempt budget | Score in both arms | FIFO requests | Learned requests |
| --- | ---: | ---: | ---: | ---: |
| Circle Packing 26 | 2 | 1.390317 | 4 | 2 |
| Circle Packing 32 | 2 | 1.722894 | 4 | 2 |
| Circle Packing 26 | 4 | 1.390317 | 8 | 2 |
| Circle Packing 32 | 4 | 1.722894 | 8 | 2 |

The final arms used 2,760 versus 920 reported fixture tokens and 46.289 versus 15.135 seconds
of summed attempt time. These totals cover final evaluation. The separate training and holdout
collections and two proposal calls are recorded in the benchmark workspace.

The paid pytest smoke uses the existing `live` marker. Set
`HERMES_TEST_DREAM_RSI_LIVE_SPEC` to a path outside the checkout containing a JSON object
with `workspace`, `provider`, `model`, `credential_file`, and `credential_env`.
The credential file is an operator-provided dotenv file. Select the marked test explicitly
with `-m live --file-retries 0 --file-timeout 1800`.

### Phase 12 — Run KernelBench on the RTX 2080 Ti

- [x] Add the pinned KernelBench LayerNorm and ConvMax references and CUDA candidates.
- [x] Run both full-size workloads with independent FP32 correctness and CUDA-event timing.
- [x] Add CPU report tests, opt-in GPU tests, and a reproducible benchmark command.

The benchmark uses the [KernelBench revision pinned by Dream-RSI](https://github.com/ScalingIntelligence/KernelBench/tree/423217d9fda91e0c2d67e4a43bf62f96f6d104f1)
and the same input shapes, five seeded FP32 correctness trials, and 100 timed forwards per
implementation. Results use KernelBench's `1e-4` absolute and relative tolerances. A
correct result scores `1 / mean latency in ms`. Incorrect output scores zero and
unavailable timing is recorded as null.

LayerNorm uses tiled CUDA moments reduction and an affine pass. ConvMax uses the reference
convolution and max pooling followed by a fused CUDA log-sum-exp and ReLU. The command times
the complete forward for each arm, including the shared ConvMax stages. It uses the PyTorch
CUDA wheel's NVRTC library to compile the bundled CUDA code for the detected GPU. The 2080 Ti
uses `compute_75`.

From the checkout root on Linux x86-64, use a separate Python 3.14 environment with `uv` on
`PATH`. The environment needs access to the NVIDIA driver.

```bash
bench="$(mktemp -d)"
uv --no-config venv --python 3.14 "$bench/venv"
uv --no-config pip install --python "$bench/venv/bin/python" \
  --index https://download.pytorch.org/whl/cu128 'torch==2.9.1+cu128'
CUDA_CACHE_PATH="$bench/cuda-cache" "$bench/venv/bin/python" -m evals.dream_rsi.gpu \
  --output "$bench/report.json"
HERMES_TEST_DREAM_RSI_GPU_PYTHON="$bench/venv/bin/python" \
  scripts/run_tests.sh tests/evals/test_dream_rsi_gpu.py
```

Use `--task layernorm` or `--task convmax` to run one workload and `--device` to select a
CUDA device. The JSON report records the device, compiler target, software versions, and
results for both arms.

Measured on the home server's RTX 2080 Ti with PyTorch 2.9.1+cu128, cuDNN 9.10.2,
NVRTC 12.8.93, and CUDA driver API 13.5. Both candidates passed all five correctness trials.

| Workload | Reference mean | CUDA mean | Speedup | CUDA score |
| --- | ---: | ---: | ---: | ---: |
| LayerNorm | 6.993 ms | 2.436 ms | 2.87× | 0.41047 |
| ConvMax | 25.442 ms | 24.835 ms | 1.024× | 0.04027 |

Two full runs measured LayerNorm speedups of 2.87× and 2.89×. The ConvMax speedup
was about 1.024× in both runs. The benchmark uses zero model calls.

### Validation on `dream-rsi-next`

The port carries all 18 commits that followed the foundation. The interactive
policy tests exercise the current gateway admission path, profile-scoped approval
guards, and the bundled opt-in repository tool. The Docker tests also exercise
retry deployment and rollback, repository replay and learning, and a two-round
search policy campaign. All 25 repository checks and 275 tests passed across
the integration, CPU, and GPU suites.

All five published CPU seeds passed again in Docker. The four math scores matched
the table above and Lasso scored 0.031926 on the rerun. The scripted CPU comparison
preserved scores in all four pairs and saved 16 requests with full replay coverage.
The hosted Lasso smoke and paired math pilot remain open in Phase 11.

Both full-size GPU workloads passed all five FP32 correctness trials again on the
RTX 2080 Ti. In the port run, LayerNorm went from 6.886 ms to 2.434 ms (2.83×)
and ConvMax went from 25.401 ms to 24.904 ms (1.020×).

## 6. Guidance for Codex

Continue with the first open phase. Read repository-level and applicable nested `AGENTS.md` instructions before editing. Inspect the current code for the relevant entry points and interfaces. Report the baseline test results, the actual feature status, and a small first implementation milestone grounded in the code.

Prefer small, reviewable commits, focused tests, backward-compatible changes and clear separation between trusted runtime code and experimental optimization code. Preserve upstream compatibility wherever practical. Do not silently expand the project into general-purpose autonomous code rewriting.

For each implementation milestone, update this roadmap with the relevant code paths, tests, known limitations and outstanding work. Do not mark features complete solely because a scaffold exists; require working behavior and supporting tests.

## 7. Success criteria

- **Completed retry loop.** Hermes collects verified ordinary-session captures, nominates a retry ceiling offline, evaluates it on supported replay and fresh paired tasks, and activates it with operator authorization. Tests cover restoring the predecessor and returning to configured retries.
- **Repository research parity.** Hermes builds verified discovery trees, replays and improves policies that make different search choices, and redeploys those policies over multiple rounds. On fresh repository tasks, the learned policy preserves verified success and reduces measured compute against a reproducible fixed baseline.
- **Broader ordinary-session rollout.** Eligible opt-in sessions can use validated stopping, refinement, branching, and delegation budget policies. Each action has live paired evidence, respects existing permissions and budgets, and supports disable and rollback.

Report success, cost, coverage, and unknown outcomes separately when measuring improvement against the baseline.
