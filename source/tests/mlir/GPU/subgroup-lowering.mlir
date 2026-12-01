// RUN: %vernon-opt --vernon-lower-gpu-synchronization %s | %FileCheck %s --check-prefix=CUDA
// RUN: %vernon-opt --vernon-lower-gpu-synchronization="spirv=true" %s | %FileCheck %s --check-prefix=SPIRV
// RUN: %vernon-opt --vernon-lower-gpu-synchronization="spirv=true ballot-only-subgroups=true" %s \
// RUN:   | %FileCheck %s --check-prefix=BALLOT --implicit-check-not=GroupNonUniformFMax \
// RUN:     --implicit-check-not=GroupNonUniformUMin --implicit-check-not=GroupNonUniformShuffle

// CUDA-LABEL: func.func @collectives
// CUDA-COUNT-5: nvvm.shfl.sync  bfly
// CUDA: arith.addf
// CUDA: nvvm.shfl.sync  bfly
// CUDA: arith.maxnumf
// CUDA: nvvm.shfl.sync  bfly {{.*}} : i32 -> i32
// CUDA: arith.minui
// CUDA: nvvm.vote.sync  ballot
// CUDA: llvm.intr.ctpop
// CUDA: nvvm.shfl.sync  idx

// SPIRV-LABEL: func.func @collectives
// SPIRV: spirv.GroupNonUniformFAdd <Subgroup> <Reduce>
// SPIRV: spirv.GroupNonUniformFMax <Subgroup> <Reduce>
// SPIRV: spirv.GroupNonUniformUMin <Subgroup> <Reduce>
// SPIRV: spirv.GroupNonUniformBallotBitCount <Subgroup> <ExclusiveScan>
// SPIRV: spirv.GroupNonUniformShuffle <Subgroup>

// The ballot-only target keeps the native add and builds everything else from ballots.
// BALLOT-LABEL: func.func @collectives
// BALLOT: spirv.GroupNonUniformFAdd <Subgroup> <Reduce>
// BALLOT: spirv.GroupNonUniformBallotBitCount

func.func @collectives(%value: f32, %count: i32, %flag: i1) -> (f32, f32, i32, i32, f32) {
  %sum = "vernon.subgroup_reduce"(%value) {kind = "add"} : (f32) -> f32
  %max = "vernon.subgroup_reduce"(%value) {kind = "max"} : (f32) -> f32
  %umin = "vernon.subgroup_reduce"(%count) {kind = "umin"} : (i32) -> i32
  %before = "vernon.subgroup_count"(%flag) {exclusive} : (i1) -> i32
  %lane = "vernon.subgroup_lane"() : () -> i32
  %next = "vernon.subgroup_shuffle"(%value, %lane) : (f32, i32) -> f32
  return %sum, %max, %umin, %before, %next : f32, f32, i32, i32, f32
}
