// RUN: %vernon-opt --vernon-validate --split-input-file --verify-diagnostics %s

// A step of half the workgroup's extent lets lane i and lane i + 32 reach the same column.
module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @half_step(
      %output: !vernon.tensor_view<f32, [-1, -1], "write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %n: index {vernon.interface = "input", vernon.location = 0 : i64},
      %lane: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"},
      %group: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "workgroup_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %step = arith.constant 32 : index
    %value = arith.constant 1.0 : f32
    %lane_x = tensor.extract %lane[%zero] : tensor<3xi32>
    %first = arith.index_cast %lane_x : i32 to index
    %group_x = tensor.extract %group[%zero] : tensor<3xi32>
    %row = arith.index_cast %group_x : i32 to index
    scf.for %column = %first to %n step %step {
      // expected-error @+1 {{ordinary device TensorView store is not proven lane-exclusive}}
      "vernon.store"(%value, %output, %row, %column)
          : (f32, !vernon.tensor_view<f32, [-1, -1], "write", "device">, index, index) -> ()
    }
    return
  }
}

// -----

// The same mistake in a while loop.
module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @half_step_while(
      %output: !vernon.tensor_view<f32, [-1, -1], "write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %n: i32 {vernon.interface = "input", vernon.location = 0 : i64},
      %lane: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"},
      %group: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "workgroup_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %step = arith.constant 32 : i32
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
      // expected-error @+1 {{ordinary device TensorView store is not proven lane-exclusive}}
      "vernon.store"(%value, %output, %row, %column)
          : (f32, !vernon.tensor_view<f32, [-1, -1], "write", "device">, index, index) -> ()
      %next = arith.addi %column_i32, %step : i32
      scf.yield %next : i32
    }
    return
  }
}

// -----

// With two non-unit workgroup axes, lanes that differ only in y share every x-strided column.
module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @two_lane_axes(
      %output: !vernon.tensor_view<f32, [-1, -1], "write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %n: index {vernon.interface = "input", vernon.location = 0 : i64},
      %lane: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"},
      %group: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "workgroup_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 8, 8, 1>
      } {
    %zero = arith.constant 0 : index
    %step = arith.constant 8 : index
    %value = arith.constant 1.0 : f32
    %lane_x = tensor.extract %lane[%zero] : tensor<3xi32>
    %first = arith.index_cast %lane_x : i32 to index
    %group_x = tensor.extract %group[%zero] : tensor<3xi32>
    %row = arith.index_cast %group_x : i32 to index
    scf.for %column = %first to %n step %step {
      // expected-error @+1 {{ordinary device TensorView store is not proven lane-exclusive}}
      "vernon.store"(%value, %output, %row, %column)
          : (f32, !vernon.tensor_view<f32, [-1, -1], "write", "device">, index, index) -> ()
    }
    return
  }
}
