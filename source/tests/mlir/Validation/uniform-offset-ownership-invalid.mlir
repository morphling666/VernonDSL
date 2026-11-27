// RUN: %not %vernon-opt --vernon-validate %s 2>&1 | %FileCheck %s
//
// An offset is uniform only when no invocation of the launch can see another value: not a load from a writable view,
// and not a loop counter, which differs between iterations. `gid // c` is the workgroup id only for the workgroup's
// own extent.

// CHECK-COUNT-3: ordinary device TensorView store is not proven lane-exclusive

module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @base_from_writable_view(
      %output: !vernon.tensor_view<f32, [-1], "write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %counts: !vernon.tensor_view<i32, [8], "read_write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 1 : i64
      },
      %gid: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "global_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 8, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %base = "vernon.load"(%counts, %zero) : (!vernon.tensor_view<i32, [8], "read_write", "device">, index) -> i32
    %gx = tensor.extract %gid[%zero] : tensor<3xi32>
    %sum = arith.addi %base, %gx : i32
    %index = arith.index_castui %sum : i32 to index
    %value = arith.constant 1.0 : f32
    "vernon.store"(%value, %output, %index) : (f32, !vernon.tensor_view<f32, [-1], "write", "device">, index) -> ()
    return
  }

  func.func @loop_counter_offset(
      %output: !vernon.tensor_view<f32, [-1], "write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %gid: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "global_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 8, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %three = arith.constant 3 : index
    %gx_i32 = tensor.extract %gid[%zero] : tensor<3xi32>
    %gx = arith.index_castui %gx_i32 : i32 to index
    scf.for %k = %zero to %three step %one {
      %index = arith.addi %gx, %k : index
      %value = arith.constant 1.0 : f32
      "vernon.store"(%value, %output, %index) : (f32, !vernon.tensor_view<f32, [-1], "write", "device">, index) -> ()
    }
    return
  }

  func.func @leader_writes_wrong_quotient(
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
    %two = arith.constant 2 : i32
    %lx = tensor.extract %local[%zero] : tensor<3xi32>
    %leader = arith.cmpi eq, %lx, %zero_i32 : i32
    scf.if %leader {
      %gx = tensor.extract %gid[%zero] : tensor<3xi32>
      %half = arith.divui %gx, %two : i32
      %index = arith.index_castui %half : i32 to index
      %value = arith.constant 1.0 : f32
      "vernon.store"(%value, %output, %index) : (f32, !vernon.tensor_view<f32, [-1], "write", "device">, index) -> ()
    }
    return
  }
}
