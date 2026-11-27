// RUN: %vernon-opt %s \
// RUN:   --vernon-program-vjp="wrt=left,scale forward=forward backward=backward" \
// RUN:   --vernon-program-select-implementations \
// RUN:   --vernon-program-build-executable \
// RUN:   | %FileCheck %s

module {
  func.func @primal(
      %left: !vernon.tensor_view<f32, [4], "read", "device"> {vernon.source_name = "left"},
      %scale: f32 {vernon.source_name = "scale"})
      -> !vernon.tensor_view<f32, [4], "read_write", "device">
      attributes {vernon_program.graph = "primal"} {
    %first = "vernon.intrinsic"(%left) {name = "empty_like"}
        : (!vernon.tensor_view<f32, [4], "read", "device">) -> !vernon.tensor_view<f32, [4], "read_write", "device">
    %second = "vernon.intrinsic"(%left) {name = "empty_like"}
        : (!vernon.tensor_view<f32, [4], "read", "device">) -> !vernon.tensor_view<f32, [4], "read_write", "device">
    %scaled = "vernon_program.compute"(%left, %scale, %first) {
      callee = "blend",
      grid = array<i64: 1, 1, 1>,
      operand_names = ["left", "scale", "output"],
      result_names = ["output"],
      vernon_program.operand_accesses = ["read", "read", "write"],
      vernon_program.result_resource_sources = array<i64: 2>
    } : (!vernon.tensor_view<f32, [4], "read", "device">, f32, !vernon.tensor_view<f32, [4], "read_write", "device">)
        -> !vernon.tensor_view<f32, [4], "read_write", "device">
    %result = "vernon_program.compute"(%scaled, %left, %scale, %second) {
      callee = "mix",
      grid = array<i64: 1, 1, 1>,
      operand_names = ["blended", "left", "scale", "output"],
      result_names = ["output"],
      vernon_program.operand_accesses = ["read", "read", "read", "write"],
      vernon_program.result_resource_sources = array<i64: 3>
    } : (!vernon.tensor_view<f32, [4], "read_write", "device">, !vernon.tensor_view<f32, [4], "read", "device">, f32,
         !vernon.tensor_view<f32, [4], "read_write", "device">) -> !vernon.tensor_view<f32, [4], "read_write", "device">
    func.return %result : !vernon.tensor_view<f32, [4], "read_write", "device">
  }
}

// CHECK-LABEL: func.func @forward
// CHECK-SAME: vernon_program.graph = "forward"
// CHECK-NOT: vernon.entry
// CHECK: callee = "blend.forward_with_tape"
// CHECK: callee = "mix.forward_with_tape"
// CHECK-LABEL: func.func @backward
// CHECK-SAME: -> (!vernon.tensor_view<f32, [4], "write", "device"> {vernon.autodiff_role = "gradient", vernon.source_name = "left"}, !vernon.tensor_view<f32, [], "write", "device"> {vernon.autodiff_role = "gradient", vernon.source_name = "scale"})
// CHECK-NOT: vernon.entry
// A Value operand's gradient is a Storage of one element, which the kernel VJP writes like a Storage operand's.
// CHECK: callee = "mix.vjp"
// CHECK-SAME: operand_names = ["tape", "primal.blended", "primal.left", "primal.scale", "primal.output", "result.output", "cotangent.output", "gradient.blended", "gradient.left", "gradient.scale"]
// CHECK-SAME: !vernon.tensor_view<f32, [], "write", "device">
// CHECK: callee = "blend.vjp"
// CHECK-SAME: operand_names = ["tape", "primal.left", "primal.scale", "primal.output", "result.output", "cotangent.output", "gradient.left", "gradient.scale"]
// Both nodes' gradients of each of `left` and `scale` fan in through one Storage add apiece.
// CHECK-COUNT-2: callee = "vernon.builtin.add"
// CHECK-NOT: callee = "vernon.builtin.add"
// CHECK: return
