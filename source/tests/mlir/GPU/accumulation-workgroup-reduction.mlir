// RUN: %vernon-opt \
// RUN:   --vernon-lower-accumulation="f32-device-atomic=native supports-workgroup-reduction=true native-atomic-reduction-crossover=1" \
// RUN:   --vernon-to-gpu %s | %FileCheck %s --check-prefix=GENERIC
// RUN: %vernon-opt \
// RUN:   --vernon-lower-accumulation="f32-device-atomic=native supports-workgroup-reduction=true native-atomic-reduction-crossover=1" \
// RUN:   --vernon-to-gpu="use-spirv-storage=true use-spirv-workgroup-reduction=true" %s \
// RUN:   | %FileCheck %s --check-prefix=SPIRV
//
// GENERIC-LABEL: gpu.func @reduce(
// GENERIC-COUNT-2: gpu.all_reduce add {{.*}} uniform
// GENERIC: memref.atomic_rmw addf
// GENERIC-NOT: vernon.reduce_sum
//
// SPIRV-COUNT-1: spirv.GlobalVariable @__vernon_workgroup_reduce_reduce_f32
// SPIRV-LABEL: gpu.func @reduce(
// SPIRV: gpu.thread_id x
// SPIRV: gpu.thread_id y
// SPIRV: gpu.thread_id z
// SPIRV: arith.constant 2 : index
// SPIRV: arith.constant 3 : index
// SPIRV: scf.if
// SPIRV: gpu.barrier
// SPIRV-NOT: gpu.all_reduce
// SPIRV-NOT: vernon.reduce_sum
//
// A Tuple of a scalar and a Tensor reduces one scalar at a time through the one scratch array, each tree fenced
// from the previous scalar's read of slot 0, and the leader adds each sum to its leaf.
// GENERIC-LABEL: gpu.func @reduce_struct(
// GENERIC-COUNT-3: gpu.all_reduce add {{.*}} uniform
// GENERIC-COUNT-3: memref.atomic_rmw addf
// GENERIC-NOT: vernon.reduce_sum
//
// SPIRV: spirv.GlobalVariable @__vernon_workgroup_reduce_reduce_struct_f32
// SPIRV-NOT: spirv.GlobalVariable
// SPIRV-LABEL: gpu.func @reduce_struct(
// SPIRV-COUNT-11: gpu.barrier
// SPIRV-COUNT-3: memref.atomic_rmw addf
// SPIRV-NOT: gpu.barrier
// SPIRV-NOT: vernon.reduce_sum

module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @reduce(
      %gradient: !vernon.tensor_view<f32, [1], "read_write", "device"> {
        vernon.interface = "resource",
        vernon.set = 0 : i64,
        vernon.binding = 0 : i64
      }) attributes {
        vernon.entry,
        vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 3, 1, 1>
      } {
    %index = arith.constant 0 : index
    %value = arith.constant 1.0 : f32
    "vernon.reduce_sum"(%value, %gradient, %index) {
      deterministic = false
    } : (f32, !vernon.tensor_view<f32, [1], "read_write", "device">, index) -> ()
    "vernon.reduce_sum"(%value, %gradient, %index) {
      deterministic = false
    } : (f32, !vernon.tensor_view<f32, [1], "read_write", "device">, index) -> ()
    return
  }

  func.func @reduce_struct(
      %gradient: !vernon.tensor_view<tuple<f32, tensor<2xf32>>, [], "read_write", "device"> {
        vernon.interface = "resource",
        vernon.set = 0 : i64,
        vernon.binding = 0 : i64
      }) attributes {
        vernon.entry,
        vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 4, 1, 1>
      } {
    %scalar = arith.constant 1.0 : f32
    %pair = arith.constant dense<[2.0, 3.0]> : tensor<2xf32>
    %value = "vernon.tuple_create"(%scalar, %pair) : (f32, tensor<2xf32>) -> tuple<f32, tensor<2xf32>>
    "vernon.reduce_sum"(%value, %gradient) {
      deterministic = false
    } : (tuple<f32, tensor<2xf32>>, !vernon.tensor_view<tuple<f32, tensor<2xf32>>, [], "read_write", "device">) -> ()
    return
  }
}
