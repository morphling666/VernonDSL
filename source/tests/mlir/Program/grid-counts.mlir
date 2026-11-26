// RUN: %vernon-opt %s -split-input-file -verify-diagnostics | %FileCheck %s

// A dispatch sized on the device takes its counts from the operand after its named arguments, which its
// implementation need not take, and keeps the unit static grid.
// CHECK-LABEL: func.func @counted
// CHECK: "vernon_program.compute"(%arg1, %arg0)
// CHECK-SAME: operand_names = ["marks"]
func.func @counted(%groups: tensor<3xui32>, %marks: tensor<8xui32>) {
  "vernon_program.compute"(%marks, %groups) {
    callee = "mark", grid = array<i64: 1, 1, 1>,
    operand_names = ["marks"], result_names = []
  } : (tensor<8xui32>, tensor<3xui32>) -> ()
  func.return
}

// -----

// The counts may also be an argument the implementation reads.
// CHECK-LABEL: func.func @read_argument
func.func @read_argument(%groups: tensor<3xui32>) {
  "vernon_program.compute"(%groups, %groups) {
    callee = "mark", grid = array<i64: 1, 1, 1>,
    operand_names = ["groups"], result_names = [], vernon_program.operand_accesses = ["read"]
  } : (tensor<3xui32>, tensor<3xui32>) -> ()
  func.return
}

// -----

func.func @unnamed(%groups: tensor<3xui32>, %marks: tensor<8xui32>) {
  // expected-error @+1 {{operand_names must name every operand but the workgroup counts}}
  "vernon_program.compute"(%marks, %groups, %groups) {
    callee = "mark", grid = array<i64: 1, 1, 1>,
    operand_names = ["marks"], result_names = []
  } : (tensor<8xui32>, tensor<3xui32>, tensor<3xui32>) -> ()
  func.return
}

// -----

func.func @static_grid(%groups: tensor<3xui32>) {
  // expected-error @+1 {{a dispatch with workgroup counts has the grid [1, 1, 1] and no grid controls}}
  "vernon_program.compute"(%groups) {
    callee = "mark", grid = array<i64: 4, 1, 1>,
    operand_names = [], result_names = []
  } : (tensor<3xui32>) -> ()
  func.return
}

// -----

func.func @written(%groups: tensor<3xui32>) {
  // expected-error @+1 {{a dispatch writes no operand its workgroup counts are read from}}
  "vernon_program.compute"(%groups, %groups) {
    callee = "mark", grid = array<i64: 1, 1, 1>,
    operand_names = ["groups"], result_names = [], vernon_program.operand_accesses = ["write"]
  } : (tensor<3xui32>, tensor<3xui32>) -> ()
  func.return
}
