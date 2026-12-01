// RUN: %vernon-opt --vernon-validate %s | %FileCheck %s
//
// A loop that starts at the local invocation id and steps by the workgroup's extent on that axis gives each lane
// of a workgroup its own elements, and the workgroup id owns the row (specs/compiler/invocation_index_ownership.md
// section 5.1).

// CHECK-LABEL: func.func @strided_for
// CHECK-SAME: vernon.dispatch_contract = {requires_unit_workgroup = false, unit_grid_axes = array<i32: 1, 2>}
// CHECK-LABEL: func.func @strided_while
// CHECK-SAME: vernon.dispatch_contract = {requires_unit_workgroup = false, unit_grid_axes = array<i32: 1, 2>}
// CHECK-LABEL: func.func @strided_while_forwarded
// CHECK-SAME: vernon.dispatch_contract = {requires_unit_workgroup = false, unit_grid_axes = array<i32: 1, 2>}

module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @strided_for(
      %output: !vernon.tensor_view<f32, [-1, -1], "write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %n: index {vernon.interface = "input", vernon.location = 0 : i64},
      %lane: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"},
      %group: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "workgroup_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %step = arith.constant 64 : index
    %value = arith.constant 1.0 : f32
    %lane_x = tensor.extract %lane[%zero] : tensor<3xi32>
    %first = arith.index_cast %lane_x : i32 to index
    %group_x = tensor.extract %group[%zero] : tensor<3xi32>
    %row = arith.index_cast %group_x : i32 to index
    scf.for %column = %first to %n step %step {
      "vernon.store"(%value, %output, %row, %column)
          : (f32, !vernon.tensor_view<f32, [-1, -1], "write", "device">, index, index) -> ()
    }
    return
  }

  func.func @strided_while(
      %output: !vernon.tensor_view<f32, [-1, -1], "write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %n: i32 {vernon.interface = "input", vernon.location = 0 : i64},
      %lane: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"},
      %group: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "workgroup_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %step = arith.constant 64 : i32
    %value = arith.constant 1.0 : f32
    %first = tensor.extract %lane[%zero] : tensor<3xi32>
    %group_x = tensor.extract %group[%zero] : tensor<3xi32>
    %row = arith.index_cast %group_x : i32 to index
    %last = scf.while (%counter = %first) : (i32) -> i32 {
      %more = arith.cmpi ult, %counter, %n : i32
      scf.condition(%more) %counter : i32
    } do {
    ^bb0(%column_i32: i32):
      %column = arith.index_cast %column_i32 : i32 to index
      "vernon.store"(%value, %output, %row, %column)
          : (f32, !vernon.tensor_view<f32, [-1, -1], "write", "device">, index, index) -> ()
      %next = arith.addi %column_i32, %step : i32
      scf.yield %next : i32
    }
    return
  }

  // The body indexes with the counter as the before region sees it, not as the condition forwards it.
  func.func @strided_while_forwarded(
      %output: !vernon.tensor_view<f32, [-1, -1], "write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %n: i32 {vernon.interface = "input", vernon.location = 0 : i64},
      %lane: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"},
      %group: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "workgroup_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %step = arith.constant 64 : i32
    %value = arith.constant 1.0 : f32
    %first = tensor.extract %lane[%zero] : tensor<3xi32>
    %group_x = tensor.extract %group[%zero] : tensor<3xi32>
    %row = arith.index_cast %group_x : i32 to index
    %last:2 = scf.while (%counter = %first, %count = %zero) : (i32, index) -> (i32, index) {
      %more = arith.cmpi ult, %counter, %n : i32
      scf.condition(%more) %counter, %count : i32, index
    } do {
    ^bb0(%column_i32: i32, %seen: index):
      %column = arith.index_cast %column_i32 : i32 to index
      "vernon.store"(%value, %output, %row, %column)
          : (f32, !vernon.tensor_view<f32, [-1, -1], "write", "device">, index, index) -> ()
      %next = arith.addi %step, %column_i32 : i32
      scf.yield %next, %seen : i32, index
    }
    return
  }
}
