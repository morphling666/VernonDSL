# Coordinated contract version cut

Status: active. `versions.toml` is at `compiler_contract = 1`, `program = 2`.
The work below is implemented under those numbers, as the spec index allows
before publication, and is published by one coordinated
`COMPILER_CONTRACT_VERSION` and `PROGRAM_VERSION` cut. Delete this plan after
the cut is released.

## Implemented, waiting for the cut

- [ ] Integer color targets, interpolation qualifiers, texel fetch and typed
      clear values, Engine extension E5
      ([`../specs/program/integer_targets.md`](../specs/program/integer_targets.md)):
      both versions.
- [ ] Debug labels and timed scopes, Engine extension E8
      ([`../specs/runtime/gpu_profiling.md`](../specs/runtime/gpu_profiling.md)):
      `PROGRAM_VERSION`.
- [ ] `discard_fragment()`, Engine extension E12
      ([`../specs/program/fragment_discard.md`](../specs/program/fragment_discard.md)):
      `COMPILER_CONTRACT_VERSION`.
- [ ] Pass tables and draw streams
      ([`../specs/program/recorded_draws.md`](../specs/program/recorded_draws.md)):
      both versions.

## Contract text the cut needs

Pass tables are implemented, but these contracts do not yet state them:

- [ ] [`../specs/program/execution_manifest.md`](../specs/program/execution_manifest.md):
      section 2 admits pass tables; section 11.5 states that a graphics Node
      draws a pass table; section 18 adds the diagnostics of
      `recorded_draws.md` section 9; section 15.1 stops requiring one
      specialization key for all ProgramGraph children, which composition
      does not require.
- [ ] [`../specs/program/graphics_execution.md`](../specs/program/graphics_execution.md):
      section 5 lists pass tables as a DrawCommand form.
- [ ] [`../specs/runtime/design.md`](../specs/runtime/design.md): graphics
      pipelines and binding sets join the owner model.

## Exit criteria

- [ ] `versions.toml` bumps both numbers in one change, together with
      `RELEASE_READINESS.md` passing on the release commit.
