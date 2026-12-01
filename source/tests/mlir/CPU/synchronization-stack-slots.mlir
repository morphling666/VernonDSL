// RUN: %vernon-opt --vernon-lower-cpu-synchronization %s | %FileCheck %s
//
// The preflight's barrier becomes the CPU coroutine's first suspend, and LLVM's coroutine split breaks an alloca that
// follows a suspend point, so a static stack slot and its constant size stay ahead of the preflight in the entry block.
// CHECK-LABEL: func.func @stack_slot(
// CHECK-NEXT: %[[ONE:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK-NEXT: %[[SLOT:.*]] = llvm.alloca %[[ONE]] x !llvm.array<9 x f64>
// CHECK-NOT: llvm.alloca
// CHECK: call @vernonCpuWorkgroupBarrier
// CHECK: scf.if
// CHECK-NOT: llvm.alloca
// CHECK: llvm.getelementptr %[[SLOT]][0, 1]
// CHECK: return
func.func @stack_slot(%index: index, %value: f64) {
  %one = llvm.mlir.constant(1 : i64) : i64
  %slot = llvm.alloca %one x !llvm.array<9 x f64> : (i64) -> !llvm.ptr
  %shared = "vernon.workgroup_alloc"() : () -> !vernon.tensor_view<f64, [4], "read_write", "workgroup">
  "vernon.physical_store"(%value, %shared, %index)
      : (f64, !vernon.tensor_view<f64, [4], "read_write", "workgroup">, index) -> ()
  "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
  %loaded = "vernon.physical_load"(%shared, %index)
      : (!vernon.tensor_view<f64, [4], "read_write", "workgroup">, index) -> f64
  %element = llvm.getelementptr %slot[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<9 x f64>
  llvm.store %loaded, %element : f64, !llvm.ptr
  return
}
