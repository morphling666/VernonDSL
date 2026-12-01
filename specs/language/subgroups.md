# Subgroup operations

Status: implemented on CPU, CUDA, Vulkan, D3D12, OpenGL and OpenGL ES (tests in `python/tests/test_subgroups.py`,
which skip devices without the `subgroups` runtime capability). Metal has the SPIR-V lowering but reports no
subgroup support until that path has run on a device.

A subgroup is the group of invocations a device runs in lockstep: a CUDA warp, a Vulkan or GLSL subgroup, a D3D12
wave, a Metal SIMD-group. Its operations exchange values between those invocations without workgroup memory or
barriers:

```python
keep = values[i] % 2 == 1
kept = vd.subgroup_count(keep)                 # flagged invocations in the subgroup
slot = vd.subgroup_exclusive_count(keep)       # this invocation's slot among them
first = vd.u32(0)
if vd.subgroup_lane() == 0:
    first = vd.atomic_add(totals, group[0], kept)
first = vd.subgroup_shuffle(first, 0)          # one atomic per subgroup instead of one per invocation
if keep:
    vd.scatter(output, base + first + slot, values[i])
```

| Intrinsic | Value |
|---|---|
| `subgroup_size()` | u32 invocations per subgroup |
| `subgroup_lane()` | u32 index of the invocation in its subgroup |
| `subgroup_add(v)`, `subgroup_min(v)`, `subgroup_max(v)` | the sum, least or greatest `v` over the subgroup; i32, u32, f32 or f64 |
| `subgroup_shuffle(v, lane)` | `v` as held at `lane`; a lane outside the subgroup gives an unspecified value |
| `subgroup_count(flag)` | u32 number of invocations whose bool `flag` is set |
| `subgroup_exclusive_count(flag)` | u32 number of those at lower lanes |

## Rules

- **Compute kernels only**, and device-only: a host call raises `TypeError`. A `@func` helper may use them when
  every entry that calls it is a compute kernel; the rules below apply at each call.
- **Every invocation of the workgroup reaches a collective operation** (add, min, max, shuffle, both counts). They
  sit in workgroup-uniform control flow, with the same check and diagnostic as `workgroup_barrier()` ("subgroup
  operation is nested under a lane-varying condition"). A subgroup operation under a branch that splits a
  subgroup is undefined on GPUs, and the CPU emulation synchronizes the whole workgroup.
- **A workgroup's invocation count is a multiple of 32** ("subgroup operations require a workgroup of a multiple of
  32 invocations"), so subgroups of up to 32 invocations, including all CPU and CUDA ones, are whole. On a device
  with wider subgroups, a workgroup that does not fill one leaves it partial: `subgroup_size()` still reports the
  device size, and reductions, counts and shuffles cover only the invocations present.
- **Lane, reduction, shuffle and count results vary between invocations** for uniformity analysis, so a barrier
  under a branch on them is rejected.
- **Which invocations share a subgroup is the device's choice.** CPU subgroups are 32 consecutive workgroup-linear
  invocations, and so are CUDA warps; other devices are free to differ, and the size is 32 on CPU and CUDA and what
  the device reports elsewhere (commonly 32 or 64). A kernel that needs a subgroup key uses
  `subgroup_shuffle(i, 0)`.
- **Autodiff rejects collective subgroup operations** in a differentiated kernel ("autodiff does not support subgroup
  operations").

## Numerics

`subgroup_add` of floats combines in a backend-specific order, so sums differ in rounding between backends. Each
backend gives every invocation of a subgroup the same bits: CPU adds in lane order, CUDA's butterfly combines each
pair as (own, partner) with a commutative add, and SPIR-V `GroupNonUniform` reductions return one result to the
whole subgroup. f64 reductions and shuffles need the f64 capability. On OpenGL and OpenGL ES, f64 shuffles and
min/max are compile errors ("this target builds subgroup shuffles and min/max reductions from 32-bit ballots, so
they take i32 or f32 values"); `subgroup_add` of f64 lowers natively there. Float min and max return an unspecified
value when an operand is NaN; the OpenGL path also orders -0.0 below +0.0.

## Per backend

| Backend | Lowering |
|---|---|
| CPU | each collective operation stores to workgroup scratch, synchronizes, reads its subgroup's 32 slots in lane order, and synchronizes again |
| CUDA | NVVM `shfl.sync` (64-bit values as two halves), a butterfly over offsets 16 to 1 for reductions, `vote.sync` ballot and `popc` for counts |
| Vulkan, D3D12, Metal | SPIR-V `GroupNonUniform` arithmetic, shuffle, ballot and ballot bit count, translated by spirv-cross to HLSL wave operations (Shader Model 6.0) and MSL SIMD-group functions |
| OpenGL, OpenGL ES | add, ballot and counts as above; shuffle and min/max built from ballots (below) |

### Device support

`VernonRuntimeCapabilities::supports_subgroups` (Python: `capabilities["subgroups"]`) reports a created context's
support. It is set on CPU and CUDA; on Vulkan when compute shaders have the basic, arithmetic, ballot and
shuffle operations (`VkPhysicalDeviceSubgroupProperties`); on D3D12 with Shader Model 6.0 and `WaveOps`; and on
OpenGL and OpenGL ES when `GL_KHR_shader_subgroup` lists compute with the basic, arithmetic and ballot features and
a probe compute shader sees all three extension macros. Metal leaves it unset. The probe exists because an ES compiler can leave the macros
undefined on a context that lists the extension, and the translated shaders enable each extension only under its
macro. A kernel's reflection does not record that it uses subgroup operations, so on a device without support the
launch fails when the device builds the shader rather than at binding.

## Design

**Ballot is exposed as counts.** A raw ballot mask is 32 bits on CUDA, up to 128 in SPIR-V and 64 on many GPUs, so
a portable mask type would either waste bits or change width per device. The two counts are what compaction,
voting and slot assignment use, and they have one u32 meaning everywhere.

**The CPU emulates subgroups over the workgroup.** CPU workgroups already run their invocations as phases separated
by barriers, so a collective operation becomes a store to a per-entry scratch buffer of one 32- or 64-bit slot per
invocation, a barrier, a read of the subgroup's slots, and a barrier. Reductions read the 32 slots in lane order, so
a CPU float sum is deterministic. The scratch is a compiler-owned allocation outside the 64 KiB workgroup-storage
budget; the CPU's 128 KiB arena holds both. `subgroup_lane()` is the invocation's workgroup-linear index modulo 32, from the CPU ABI's
`vernonCpuWorkgroupLane` helper.

**OpenGL builds shuffle and min/max from ballots.** spirv-cross translates only ballot, ballot bit count and the
add-like reductions to OpenGL GLSL, and spirv-cross stays unpatched. On OpenGL targets a shuffle sends its value one
bit per ballot and each invocation extracts its source lane's bit (32 ballots). Min and max map the value to a u32
key whose unsigned order matches (sign bit flipped for i32; all bits of negative floats and the sign bit of
positive ones), then choose the result one bit at a time from the top: a bit is 1 only when no remaining candidate
has a 0 there (32 ballot counts). Both are exact.
