# Agent candidate generators

Status: proposed, optional research track. The future compiler
([`architecture.md`](architecture.md)) does not depend on it: agents are one
`CandidateGenerator` kind ([`joint_planner.md`](joint_planner.md#13-one-protocol-different-proposal-policies)),
and everything they produce passes the same verifiers, reference checks and
measurement as rules and search.

## 1. Authority

- Agents may propose graph plans, fusion algorithms, target implementations,
  and cost extensions; they do not own semantics, correctness, or performance
  evidence.
- Explicit accounting and calibrated models remain the shared evaluation
  language; agent intuition is a proposal prior and measurement is performance
  evidence.
- Agent synthesis is Tier 3 of the tiered optimization in
  [`joint_planner.md`](joint_planner.md#121-tiered-optimization); deployment
  never waits for it.
- An agent may act as a lowering pass, emitting any registered target
  representation; direct lowering keeps the obligations of
  [`backend_lowering.md`](backend_lowering.md#21-direct-lowering).

## 2. Inputs and outputs

An agent receives canonical IR summaries, generic action schemas, topology and
capabilities, relevant profile slices, model uncertainty, verifier
obligations, and prior failures.

It may propose:

- complete graph-level numerical, partition, placement, redistribution, and
  asynchronous plans;
- partition or placement transformations;
- task decompositions and availability regions;
- compositional fusion, split, or algorithmic replacement regions;
- physical schedule templates or concrete physical IR;
- target lowering implementations in any registered inspectable target IR or
  source adapter;
- search-order and pruning hypotheses;
- new cost features, analytical components, event simulators, residual models,
  or candidate-specific cost extensions.

Typed builders are preferred. Free-form DSL must parse into the same typed IR
and pass the same checks. An agent is therefore allowed to act both as a
graph-level optimizer and as a kernel-lowering pass. It need not encode a
successful implementation as a deterministic compiler rule before that
implementation can be evaluated or installed.

## 3. Evaluation

```text
construct
-> verify
-> compile
-> reference/differential test
-> benchmark
-> classify and record
```

Failures are semantic, capability, resource, progress, compilation,
correctness, numerical, or performance failures.

The same agent must not make an uncalibrated performance claim authoritative
for the candidate it generated. It may request measurement, explain why the
current model is out of distribution, or propose an independently testable
cost extension.

## 4. Generated cost extensions

For a candidate outside the current explicit model, an agent may produce:

```text
GeneratedCostExtension {
  applicability_and_feature_extractor
  exact_accounting_dependencies
  analytical_decomposition_or_event_model
  topology_and_toolchain_dependencies
  calibration_parameters
  uncertainty_and_out_of_distribution_policy
  required_microbenchmarks_and_holdout_cases
}
```

The extension is advisory until dimensional and monotonicity checks,
microbenchmarks, held-out calibration, and candidate measurements establish
its useful range. A small candidate set may be measured directly instead.
Repeatedly validated extensions may enter the versioned shared cost model;
failed extensions remain failure records.

The resulting division of authority is:

```text
agent intuition      = proposal and exploration prior
explicit cost model  = shared calibrated critic
hardware measurement = performance evidence
verifier             = correctness authority
```

## 5. Insight promotion

```text
InsightRecord {
  semantic_preconditions
  topology_and_capability_preconditions
  transformation_or_feature
  predicted_resource_and_cost_delta
  measured_evidence
  uncertainty
  counterexamples_and_failure_boundaries
  toolchain_identity
}
```

An insight becomes a deterministic compiler rule only after held-out replay
across shapes, devices, versions, and negative cases. Generated artifacts stay
in caches or bundles rather than becoming a source kernel library. A
successful one-off generated implementation may be installed as a qualified
physical-plan variant without first becoming a general rule. Repeated success
may be distilled into an algorithmic rewrite, schedule schema, target lowering
pattern, cost feature, or residual model.

As agents improve they may control more proposal policy. They never replace
semantic authority, verification, reference checks, measurement, or immutable
plan installation.

## 6. Case study

[`llm_joint_optimization_case_study.html`](llm_joint_optimization_case_study.html)
is an interactive MoE decoder walkthrough. It shows how generic partition,
placement, partial-value, redistribution, fusion and representation rules
derive the plans usually called DP, TP, CP, EP and PP, and how agents and
rules propose them through one protocol.
