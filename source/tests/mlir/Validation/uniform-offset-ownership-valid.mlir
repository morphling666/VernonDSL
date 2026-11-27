// RUN: %vernon-opt --vernon-validate %s | %FileCheck %s
//
// A launch-uniform offset (a scalar argument, or a load from a read-only device view at a uniform index) shifts every
// invocation's index alike, and `gid // W` is the workgroup id (specs/compiler/invocation_index_ownership.md
// sections 3.1 and 5).

// CHECK-LABEL: func.func @loaded_base
// CHECK-SAME: vernon.dispatch_contract = {requires_unit_workgroup = false, unit_grid_axes = array<i32: 1, 2>}
// CHECK-LABEL: func.func @scalar_base_row
// CHECK-SAME: vernon.dispatch_contract = {requires_unit_workgroup = false, unit_grid_axes = array<i32: 1, 2>}
// CHECK-LABEL: func.func @leader_writes_quotient
// CHECK-SAME: vernon.dispatch_contract = {requires_unit_workgroup = false, unit_grid_axes = array<i32: 1, 2>}

module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @loaded_base(
      %output: !vernon.tensor_view<f32, [-1], "write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %counts: !vernon.tensor_view<i32, [8], "read", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 1 : i64
      },
      %gid: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "global_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 8, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %slot = arith.constant 3 : index
    %base = "vernon.load"(%counts, %slot) : (!vernon.tensor_view<i32, [8], "read", "device">, index) -> i32
    %gx = tensor.extract %gid[%zero] : tensor<3xi32>
    %sum = arith.addi %base, %gx : i32
    %index = arith.index_castui %sum : i32 to index
    %value = arith.constant 1.0 : f32
    "vernon.store"(%value, %output, %index) : (f32, !vernon.tensor_view<f32, [-1], "write", "device">, index) -> ()
    return
  }

  func.func @scalar_base_row(
      %output: !vernon.tensor_view<f32, [-1, 4], "write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %base: i32 {vernon.interface = "uniform", vernon.set = 0 : i64, vernon.binding = 1 : i64},
      %gid: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "global_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 8, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %column = arith.constant 2 : index
    %gx = tensor.extract %gid[%zero] : tensor<3xi32>
    %row_i32 = arith.addi %gx, %base : i32
    %row = arith.index_castui %row_i32 : i32 to index
    %value = arith.constant 1.0 : f32
    "vernon.store"(%value, %output, %row, %column)
        : (f32, !vernon.tensor_view<f32, [-1, 4], "write", "device">, index, index) -> ()
    return
  }

  func.func @leader_writes_quotient(
      %output: !vernon.tensor_view<f32, [-1], "write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %gid: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "global_invocation_id"},
      %local: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 4, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %zero_i32 = arith.constant 0 : i32
    %four = arith.constant 4 : i32
    %lx = tensor.extract %local[%zero] : tensor<3xi32>
    %leader = arith.cmpi eq, %lx, %zero_i32 : i32
    scf.if %leader {
      %gx = tensor.extract %gid[%zero] : tensor<3xi32>
      %group = arith.divui %gx, %four : i32
      %index = arith.index_castui %group : i32 to index
      %value = arith.constant 1.0 : f32
      "vernon.store"(%value, %output, %index) : (f32, !vernon.tensor_view<f32, [-1], "write", "device">, index) -> ()
    }
    return
  }
}
