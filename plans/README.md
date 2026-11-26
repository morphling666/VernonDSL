# VernonDSL plans

Work in progress: checklists, gates and roadmaps. Each plan starts with
`Status: active` or `Status: blocked` (with what blocks it) and states its
exit criteria.

A plan is deleted when its work is done. Before that, its lasting decisions
move into [`../specs/`](../specs/README.md); Git history keeps the rest.
`python/tests/test_docs_layout.py` fails while a plan whose checklist is fully
checked still exists.

- [`roadmap.md`](roadmap.md): project-wide unfinished work.
- [`contract_version_cut.md`](contract_version_cut.md): implemented work
  waiting for the coordinated `COMPILER_CONTRACT_VERSION` and
  `PROGRAM_VERSION` cut, and the contract text that cut needs.
- [`language_v4.md`](language_v4.md): the gates that must pass before
  language version 4 is declared.
- [`cross_backend_language_testing.md`](cross_backend_language_testing.md):
  contract-driven, capability-based language tests on every backend.
- [`compiler_correctness.md`](compiler_correctness.md): independent oracles
  for compiler results: a reference interpreter, differential, metamorphic and
  random-program testing, and validators as hard errors.
- [`host_language.md`](host_language.md): the Host language's next features,
  its owned-container memory model, call-site type reflection and the ABI
  v0.1.3 freezes.