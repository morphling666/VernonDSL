// RUN: %vernon-opt --vernon-validate --split-input-file --verify-diagnostics %s

module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @lane_condition(
      %lane: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %four = arith.constant 4 : i32
    %lane_x = tensor.extract %lane[%zero] : tensor<3xi32>
    %low = arith.cmpi ult, %lane_x, %four : i32
    scf.if %low {
      // expected-error @+1 {{subgroup operation is nested under a lane-varying condition}}
      %sum = "vernon.subgroup_reduce"(%lane_x) {kind = "add"} : (i32) -> i32
    }
    return
  }
}

// -----

// CUDA and the CPU emulation run subgroups of 32 lanes.
module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @partial_subgroup(
      %lane: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 16, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %lane_x = tensor.extract %lane[%zero] : tensor<3xi32>
    // expected-error @+1 {{subgroup operations require a workgroup of a multiple of 32 invocations}}
    %sum = "vernon.subgroup_reduce"(%lane_x) {kind = "add"} : (i32) -> i32
    return
  }
}

// -----

module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @helper(%value: f32) -> f32 {
    // expected-error @+1 {{subgroup operations require a compute entry}}
    %sum = "vernon.subgroup_reduce"(%value) {kind = "add"} : (f32) -> f32
    return %sum : f32
  }
}

// -----

// A count loaded from storage may differ between lanes unless the kernel asserts otherwise.
module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @loaded_bound(
      %totals: !vernon.tensor_view<i32, [-1], "read", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %group: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "workgroup_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %group_x = tensor.extract %group[%zero] : tensor<3xi32>
    %row = arith.index_cast %group_x : i32 to index
    %total = "vernon.load"(%totals, %row) : (!vernon.tensor_view<i32, [-1], "read", "device">, index) -> i32
    %count = arith.index_cast %total : i32 to index
    scf.for %i = %zero to %count step %one {
      // expected-error @+1 {{workgroup barrier is nested in a lane-varying loop}}
      "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    }
    return
  }
}

// -----

// A subgroup result is alike within one subgroup only, and this workgroup holds two.
module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @subgroup_bound(
      %lane: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %lane_x = tensor.extract %lane[%zero] : tensor<3xi32>
    %sum = "vernon.subgroup_reduce"(%lane_x) {kind = "add"} : (i32) -> i32
    %count = arith.index_cast %sum : i32 to index
    scf.for %i = %zero to %count step %one {
      // expected-error @+1 {{workgroup barrier is nested in a lane-varying loop}}
      "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    }
    return
  }
}

// -----

// A helper's result is as lane-varying as the operands it is computed from.
module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @twice(%value: i32) -> i32 {
    %sum = arith.addi %value, %value : i32
    return %sum : i32
  }

  func.func @helper_of_lane(
      %lane: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %lane_x = tensor.extract %lane[%zero] : tensor<3xi32>
    %bound = func.call @twice(%lane_x) : (i32) -> i32
    %count = arith.index_cast %bound : i32 to index
    scf.for %i = %zero to %count step %one {
      // expected-error @+1 {{workgroup barrier is nested in a lane-varying loop}}
      "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    }
    return
  }
}

// -----

// A recursive helper's result is lane-varying even from uniform operands.
module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @recurse(%value: i32) -> i32 {
    %again = func.call @recurse(%value) : (i32) -> i32
    return %again : i32
  }

  func.func @recursive_bound(
      %n: i32 {vernon.interface = "input", vernon.location = 0 : i64}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %bound = func.call @recurse(%n) : (i32) -> i32
    %count = arith.index_cast %bound : i32 to index
    scf.for %i = %zero to %count step %one {
      // expected-error @+1 {{workgroup barrier is nested in a lane-varying loop}}
      "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    }
    return
  }
}

// -----

module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @lane_counter_while(
      %n: i32 {vernon.interface = "input", vernon.location = 0 : i64},
      %lane: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : i32
    %first = tensor.extract %lane[%zero] : tensor<3xi32>
    %last = scf.while (%counter = %first) : (i32) -> i32 {
      %more = arith.cmpi ult, %counter, %n : i32
      scf.condition(%more) %counter : i32
    } do {
    ^bb0(%i: i32):
      // expected-error @+1 {{workgroup barrier is nested in a lane-varying loop}}
      "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
      %next = arith.addi %i, %one : i32
      scf.yield %next : i32
    }
    return
  }
}
