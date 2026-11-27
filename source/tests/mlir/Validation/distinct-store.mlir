// RUN: %vernon-opt --vernon-validate --split-input-file --verify-diagnostics %s | %FileCheck %s

// A distinct store stands on the author's assertion: validation accepts a data-dependent index without a proof,
// and the store fixes no grid axis of the dispatch contract.
// CHECK-LABEL: func.func @permute
// CHECK-SAME: vernon.dispatch_contract = {requires_unit_workgroup = false, unit_grid_axes = array<i32>}
module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @permute(
      %destinations: !vernon.tensor_view<i32, [-1], "read", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %output: !vernon.tensor_view<f32, [-1], "write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 1 : i64
      },
      %gid: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "global_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %value = arith.constant 1.0 : f32
    %gx = tensor.extract %gid[%zero] : tensor<3xi32>
    %i = arith.index_cast %gx : i32 to index
    %destination = "vernon.load"(%destinations, %i) : (!vernon.tensor_view<i32, [-1], "read", "device">, index) -> i32
    %slot = arith.index_cast %destination : i32 to index
    "vernon.store"(%value, %output, %slot) {distinct}
        : (f32, !vernon.tensor_view<f32, [-1], "write", "device">, index) -> ()
    return
  }
}

// -----

// The same store without the assertion has no proof.
module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @permute_unasserted(
      %destinations: !vernon.tensor_view<i32, [-1], "read", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %output: !vernon.tensor_view<f32, [-1], "write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 1 : i64
      },
      %gid: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "global_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %value = arith.constant 1.0 : f32
    %gx = tensor.extract %gid[%zero] : tensor<3xi32>
    %i = arith.index_cast %gx : i32 to index
    %destination = "vernon.load"(%destinations, %i) : (!vernon.tensor_view<i32, [-1], "read", "device">, index) -> i32
    %slot = arith.index_cast %destination : i32 to index
    // expected-error @+1 {{ordinary device TensorView store is not proven lane-exclusive}}
    "vernon.store"(%value, %output, %slot) : (f32, !vernon.tensor_view<f32, [-1], "write", "device">, index) -> ()
    return
  }
}

// -----

// A scattered element read by another lane after a barrier is still unproven communication.
module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @scatter_then_neighbor(
      %destinations: !vernon.tensor_view<i32, [-1], "read", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %scratch: !vernon.tensor_view<f32, [-1], "read_write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 1 : i64
      },
      %gid: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "global_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %value = arith.constant 1.0 : f32
    %gx = tensor.extract %gid[%zero] : tensor<3xi32>
    %i = arith.index_cast %gx : i32 to index
    %destination = "vernon.load"(%destinations, %i) : (!vernon.tensor_view<i32, [-1], "read", "device">, index) -> i32
    %slot = arith.index_cast %destination : i32 to index
    // expected-note @+1 {{the write}}
    "vernon.store"(%value, %scratch, %slot) {distinct}
        : (f32, !vernon.tensor_view<f32, [-1], "read_write", "device">, index) -> ()
    // expected-note @+1 {{the barrier}}
    "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    %neighbor = arith.addi %i, %one : index
    // expected-error @+1 {{device TensorView write followed by a workgroup barrier and a cross-lane or unproven read}}
    %loaded = "vernon.load"(%scratch, %neighbor) : (!vernon.tensor_view<f32, [-1], "read_write", "device">, index) -> f32
    return
  }
}

// -----

module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @workgroup_distinct(
      %lane: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %value = arith.constant 1.0 : f32
    %shared = "vernon.workgroup_alloc"() : () -> !vernon.tensor_view<f32, [64], "read_write", "workgroup">
    %lane_x = tensor.extract %lane[%zero] : tensor<3xi32>
    %slot = arith.index_cast %lane_x : i32 to index
    // expected-error @+1 {{distinct requires a device TensorView}}
    "vernon.store"(%value, %shared, %slot) {distinct}
        : (f32, !vernon.tensor_view<f32, [64], "read_write", "workgroup">, index) -> ()
    return
  }
}
