// RUN: %vernon-opt --pass-pipeline='builtin.module(vernon-inline-helpers)' %s | %FileCheck %s --check-prefix=NONE
// RUN: %vernon-opt --pass-pipeline='builtin.module(vernon-inline-helpers{kept-helpers=shared})' %s \
// RUN:   | %FileCheck %s --check-prefix=SHARED
// RUN: %vernon-opt --pass-pipeline='builtin.module(vernon-inline-helpers{kept-helpers=entry-called})' %s \
// RUN:   | %FileCheck %s --check-prefix=ENTRY
//
// @outer is called twice from the entry and @inner twice from @outer; @single is called once.
// NONE-NOT: func.func @
// NONE: func.func @main(
// NONE-NOT: call
//
// SHARED: func.func @inner(
// SHARED: func.func @outer(
// SHARED-COUNT-2: call @inner(
// SHARED-NOT: func.func @single(
// SHARED: func.func @main(
// SHARED-COUNT-2: call @outer(
// SHARED-NOT: call
//
// ENTRY-NOT: func.func @inner(
// ENTRY: func.func @outer(
// ENTRY-NOT: call
// ENTRY-COUNT-2: arith.mulf
// ENTRY-NOT: func.func @single(
// ENTRY: func.func @main(
// ENTRY-COUNT-2: call @outer(
// ENTRY-NOT: call
module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @inner(%x: f32) -> f32 {
    %y = arith.mulf %x, %x : f32
    return %y : f32
  }
  func.func @outer(%x: f32) -> f32 {
    %a = call @inner(%x) : (f32) -> f32
    %b = call @inner(%a) : (f32) -> f32
    return %b : f32
  }
  func.func @single(%x: f32) -> f32 {
    %y = arith.addf %x, %x : f32
    return %y : f32
  }
  func.func @main(
      %target: !vernon.tensor_view<f32, [-1], "write", "device"> {
        vernon.element_abi_leaf_dtypes = ["f32"],
        vernon.interface = "resource",
        vernon.set = 0 : i64,
        vernon.binding = 0 : i64
      }) attributes {
        vernon.entry,
        vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 1, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %seed = arith.constant 2.0 : f32
    %a = call @outer(%seed) : (f32) -> f32
    %b = call @outer(%a) : (f32) -> f32
    %c = call @single(%b) : (f32) -> f32
    "vernon.store"(%c, %target, %zero) : (f32, !vernon.tensor_view<f32, [-1], "write", "device">, index) -> ()
    return
  }
}
