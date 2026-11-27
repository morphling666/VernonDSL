// RUN: %vernon-opt --vernon-validate %s -o %t
//
// Barriers and collective subgroup operations under control flow every invocation of the workgroup evaluates
// alike: parameters, the workgroup id, loop counters and carried values that combine only such values, values
// asserted with vernon.workgroup_uniform, and helper results computed only from such values. A helper's atomics and
// barriers are judged at each call from a compute entry.

module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @asserted_bound(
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
    %loaded = "vernon.load"(%totals, %row) : (!vernon.tensor_view<i32, [-1], "read", "device">, index) -> i32
    %total = "vernon.workgroup_uniform"(%loaded) : (i32) -> i32
    %count = arith.index_cast %total : i32 to index
    scf.for %i = %zero to %count step %one {
      "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    }
    return
  }

  func.func @uniform_while(
      %n: i32 {vernon.interface = "input", vernon.location = 0 : i64},
      %group: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "workgroup_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : i32
    %first = tensor.extract %group[%zero] : tensor<3xi32>
    %last:2 = scf.while (%counter = %first, %sum = %one) : (i32, i32) -> (i32, i32) {
      %more = arith.cmpi ult, %counter, %n : i32
      scf.condition(%more) %counter, %sum : i32, i32
    } do {
    ^bb0(%i: i32, %carried: i32):
      "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
      %next = arith.addi %i, %one : i32
      %total = arith.addi %carried, %i : i32
      scf.yield %next, %total : i32, i32
    }
    return
  }

  func.func @uniform_condition(
      %n: i32 {vernon.interface = "input", vernon.location = 0 : i64},
      %lane: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"},
      %group: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "workgroup_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 32, 2, 1>
      } {
    %zero = arith.constant 0 : index
    %group_x = tensor.extract %group[%zero] : tensor<3xi32>
    %lane_x = tensor.extract %lane[%zero] : tensor<3xi32>
    %inside = arith.cmpi ult, %group_x, %n : i32
    scf.if %inside {
      %sum = "vernon.subgroup_reduce"(%lane_x) {kind = "add"} : (i32) -> i32
      %flag = arith.cmpi ugt, %lane_x, %sum : i32
      %before = "vernon.subgroup_count"(%flag) {exclusive} : (i1) -> i32
    }
    return
  }

  func.func @twice(%value: i32, %unused: i32) -> (i32, i32) {
    %sum = arith.addi %value, %value : i32
    return %sum, %unused : i32, i32
  }

  func.func @helper_bound(
      %n: i32 {vernon.interface = "input", vernon.location = 0 : i64},
      %lane: tensor<3xi32> {vernon.interface = "input", vernon.builtin = "local_invocation_id"}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %lane_x = tensor.extract %lane[%zero] : tensor<3xi32>
    // The second result passes the lane id through, but the bound is the first, which depends only on %n.
    %bound:2 = func.call @twice(%n, %lane_x) : (i32, i32) -> (i32, i32)
    %count = arith.index_cast %bound#0 : i32 to index
    scf.for %i = %zero to %count step %one {
      "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    }
    return
  }

  func.func @carried_results(
      %n: i32 {vernon.interface = "input", vernon.location = 0 : i64}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %start = arith.constant 0 : i32
    %step = arith.constant 1 : i32
    %rounds = arith.index_cast %n : i32 to index
    %total = scf.for %i = %zero to %rounds step %one iter_args(%sum = %start) -> (i32) {
      %next = arith.addi %sum, %step : i32
      scf.yield %next : i32
    }
    %positive = arith.cmpi sgt, %total, %start : i32
    scf.if %positive {
      "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    }
    %last = scf.while (%counter = %start) : (i32) -> i32 {
      %more = arith.cmpi slt, %counter, %n : i32
      scf.condition(%more) %counter : i32
    } do {
    ^bb0(%value: i32):
      %next = arith.addi %value, %step : i32
      scf.yield %next : i32
    }
    %count = arith.index_cast %last : i32 to index
    scf.for %i = %zero to %count step %one {
      "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    }
    return
  }

  func.func @count_and_synchronize(%counts: !vernon.tensor_view<i32, [-1], "read_write", "device">, %rounds: i32) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %increment = arith.constant 1 : i32
    %bound = arith.index_cast %rounds : i32 to index
    scf.for %i = %zero to %bound step %one {
      %previous = "vernon.atomic"(%counts, %zero, %increment) {atomic_kind = "add", ordering = "relaxed"}
          : (!vernon.tensor_view<i32, [-1], "read_write", "device">, index, i32) -> i32
      "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    }
    return
  }

  func.func @helper_synchronization(
      %counts: !vernon.tensor_view<i32, [-1], "read_write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %n: i32 {vernon.interface = "input", vernon.location = 0 : i64}) attributes {
        vernon.entry, vernon.stage = "compute", vernon.workgroup_size = array<i32: 64, 1, 1>
      } {
    func.call @count_and_synchronize(%counts, %n) : (!vernon.tensor_view<i32, [-1], "read_write", "device">, i32) -> ()
    return
  }
}
