// RUN: %vernon-opt %s -split-input-file -verify-diagnostics | %FileCheck %s

// A dispatch sized on the device names the operand holding its counts and keeps the unit static grid.
// CHECK-LABEL: func.func @counted
// CHECK: grid_counts = "groups"
func.func @counted(%groups: tensor<3xui32>, %marks: tensor<8xui32>) {
  "vernon_program.compute"(%groups, %marks) {
    callee = "mark", grid = array<i64: 1, 1, 1>, grid_counts = "groups",
    operand_names = ["groups", "marks"], result_names = []
  } : (tensor<3xui32>, tensor<8xui32>) -> ()
  func.return
}

// -----

func.func @unnamed(%groups: tensor<3xui32>) {
  // expected-error @+1 {{grid_counts must name an operand}}
  "vernon_program.compute"(%groups) {
    callee = "mark", grid = array<i64: 1, 1, 1>, grid_counts = "counts",
    operand_names = ["groups"], result_names = []
  } : (tensor<3xui32>) -> ()
  func.return
}

// -----

func.func @static_grid(%groups: tensor<3xui32>) {
  // expected-error @+1 {{a dispatch with grid_counts has the grid [1, 1, 1] and no grid controls}}
  "vernon_program.compute"(%groups) {
    callee = "mark", grid = array<i64: 4, 1, 1>, grid_counts = "groups",
    operand_names = ["groups"], result_names = []
  } : (tensor<3xui32>) -> ()
  func.return
}
