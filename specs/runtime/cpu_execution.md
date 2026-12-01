# Source epoch and CPU execution

Two runtime details that
[`architecture_v2.md`](architecture_v2.md) refers to.

## 1. Source epoch

The frontend checks a kernel's sources against a process-wide source epoch,
so a call compares one integer. In development a file watcher bumps the
epoch when a dependency changes, and the next call revalidates; in a
release the epoch never changes. Per-call `stat` was rejected: it costs
microseconds per dependency. Annotations are resolved once per
specialization.

## 2. CPU execution

Workers are persistent. A kernel with a chunk entry
([`../compiler/cpu_codegen.md`](../compiler/cpu_codegen.md)
section 1) runs as spans of whole workgroups, one call of the chunk entry
per span with the argument record's address; any other kernel runs one range
per workgroup. A runner takes whole workgroups: splitting one across threads
runs the barrier-phase protocol, which costs more than the work of small
launches. The CPU device gives each runner at least
`VERNON_CPU_INVOCATIONS_PER_RUNNER` invocations, 4096 by default, until a
per-machine measurement of the cost of waking a worker replaces it.

- **Claims.** Runners claim spans of about an eighth of a runner's share
  as they finish the last, because a kernel whose cost varies per lane
  (`nearest_segment`) leaves a static partition unbalanced. The calling
  thread is one of the runners.
- **Exclusive workgroups.** A workgroup whose lanes all run on one runner
  touches its workgroup and lane-private arenas from that thread only, so
  they take no locks; a kernel with barriers resumes each lane's coroutine
  from a handle slot the workgroup state holds, with no runtime call. A
  runner keeps one workgroup state for the groups it claims, whose arenas
  keep their sites and zero only the bytes they allocated before the next
  group, where a fresh state would allocate and zero a 128 KiB arena per
  group. A thread keeps the states of its 4 most recent workgroup volumes
  across launches, so kernels that alternate volumes reuse them too.
- **No spinning.** Idle workers sleep rather than poll for the next
  launch: a polling thread takes issue slots from its SMT sibling, which
  is still running the launch's last spans.
- **Pinned workers, opt-in.** With `VERNON_CPU_PIN_WORKERS=1` (Windows),
  worker N runs only on logical processor N, and a span launch splits its
  groups into one contiguous region per runner. Worker N claims spans of
  region N first, then of the others, and the calling thread, which may
  move, only waits. Repeated launches over the same data then find each
  region in the caches of the processor that ran it last; on a chip whose
  last-level cache is split between core complexes, unpinned workers move
  most of the data between caches on every launch. An affinity hint
  (`SetThreadIdealProcessor`) lets workers drift and loses most of the
  gain. Pinning is off by default because it competes with an
  application's own threads for fixed processors.
