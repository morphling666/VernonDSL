// RUN: %vernon-opt --vernon-validate --split-input-file --verify-diagnostics %s

// The write and the barrier sit in sibling branches, so neither runs before the other.
module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @write_and_barrier_in_sibling_branches(
      %scratch: !vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %flag: i1 {vernon.interface = "input", vernon.location = 0 : i64},
      %gid: tensor<3xi32> {
        vernon.interface = "input", vernon.builtin = "global_invocation_id"
      }) attributes {
        vernon.entry, vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 8, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %eight = arith.constant 8 : index
    %gx_i32 = tensor.extract %gid[%zero] : tensor<3xi32>
    %gy_i32 = tensor.extract %gid[%one] : tensor<3xi32>
    %gz_i32 = tensor.extract %gid[%two] : tensor<3xi32>
    %gx = arith.index_cast %gx_i32 : i32 to index
    %gy = arith.index_cast %gy_i32 : i32 to index
    %gz = arith.index_cast %gz_i32 : i32 to index
    %value = arith.constant 1.0 : f32
    scf.if %flag {
      "vernon.store"(%value, %scratch, %gx, %gy, %gz)
          : (f32, !vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device">, index, index, index) -> ()
    } else {
      "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    }
    %next = arith.addi %gx, %one : index
    %neighbor = arith.remui %next, %eight : index
    // expected-error @+1 {{device TensorView communication around a barrier has unsupported structured placement}}
    %loaded = "vernon.load"(%scratch, %neighbor, %gy, %gz)
        : (!vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device">, index, index, index) -> f32
    return
  }
}
