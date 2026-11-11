// RUN: %vernon-opt --vernon-lower-cpu-synchronization %s | %FileCheck %s --implicit-check-not=vernon.subgroup
//
// A CPU subgroup is 32 consecutive workgroup-linear lanes. Each collective operation stores the lane's value in
// scratch, waits, reads its subgroup's values in lane order, and waits again before the next one may overwrite them.

// CHECK-LABEL: func.func @collectives(
// One 32-bit scratch slot per lane of the workgroup.
// CHECK: call @vernonCpuWorkgroupAddress(%{{.*}}, %c256_i64,
// CHECK: scf.if
// CHECK: arith.constant 32 : i32
// CHECK: %[[LINEAR:.*]] = arith.index_castui %{{.*}} : i64 to index
// CHECK: arith.remui %[[LINEAR]], %{{.*}} : index
// The add reduction: publish, wait, fold the 31 peers after the subgroup's first lane, wait.
// CHECK: llvm.store %{{.*}} : i32, !llvm.ptr
// CHECK-NEXT: arith.constant 0 : i64
// CHECK-NEXT: func.call @vernonCpuWorkgroupBarrier
// CHECK: scf.for %{{.*}} = %{{.*}} to %c32{{.*}} step %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (f32)
// CHECK: arith.addf
// CHECK: func.call @vernonCpuWorkgroupBarrier
// The exclusive count reads only the lanes below this one.
// CHECK: %[[LANE:.*]] = arith.remui %{{.*}}, %{{.*}} : index
// CHECK: arith.extui %{{.*}} : i1 to i32
// CHECK: func.call @vernonCpuWorkgroupBarrier
// CHECK: scf.for %{{.*}} = %c0 to %[[LANE]] step
// CHECK: arith.addi %{{.*}}, %{{.*}} : i32
// CHECK: func.call @vernonCpuWorkgroupBarrier
// The shuffle reads its source lane, wrapped into the subgroup.
// CHECK: func.call @vernonCpuWorkgroupBarrier
// CHECK: arith.remui %{{.*}}, %c32{{.*}} : index
// CHECK: llvm.load %{{.*}} : !llvm.ptr -> i32
// CHECK: func.call @vernonCpuWorkgroupBarrier
// CHECK: return

// CHECK-LABEL: func.func @full_workgroup_storage(
// CHECK: call @vernonCpuWorkgroupAddress(%{{.*}}, %c256_i64,
// CHECK: call @vernonCpuWorkgroupAddress(%{{.*}}, %c65536_i64,
// CHECK: arith.maxnumf %{{.*}}, %{{.*}} : f64

module {
  func.func @collectives(%value: f32, %flag: i1, %out: !vernon.tensor_view<f32, [64], "read_write", "workgroup">)
      attributes {vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>} {
    %size = "vernon.subgroup_size"() : () -> i32
    %lane = "vernon.subgroup_lane"() : () -> i32
    %sum = "vernon.subgroup_reduce"(%value) {kind = "add"} : (f32) -> f32
    %before = "vernon.subgroup_count"(%flag) {exclusive} : (i1) -> i32
    %next = "vernon.subgroup_shuffle"(%sum, %lane) : (f32, i32) -> f32
    return
  }

  // A full 64 KiB of workgroup storage leaves room for the emulation's scratch, which GPU targets do not need.
  func.func @full_workgroup_storage(%value: f64)
      attributes {vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 32, 1, 1>} {
    %shared = "vernon.workgroup_alloc"() : () -> !vernon.tensor_view<f64, [8192], "read_write", "workgroup">
    %max = "vernon.subgroup_reduce"(%value) {kind = "max"} : (f64) -> f64
    return
  }
}
