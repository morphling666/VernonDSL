// RUN: %vernon-opt '--pass-pipeline=builtin.module(gpu.module(vernon-lower-cuda-math))' %s | %FileCheck %s
//
// CUDA contracts floating-point arithmetic as the Vulkan and D3D12 drivers do, keeping the flags an operation has.
// CHECK-LABEL: gpu.func @multiply_add(
// CHECK: arith.mulf %{{.*}}, %{{.*}} fastmath<contract> : f32
// CHECK: arith.addf %{{.*}}, %{{.*}} fastmath<nnan,contract> : f32
// CHECK: arith.subf %{{.*}}, %{{.*}} fastmath<contract> : f64
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @multiply_add(%a: f32, %b: f32, %c: f64, %out: memref<1xf32>, %wide: memref<1xf64>) {
      %zero = arith.constant 0 : index
      %product = arith.mulf %a, %b : f32
      %sum = arith.addf %product, %a fastmath<nnan> : f32
      %difference = arith.subf %c, %c : f64
      memref.store %sum, %out[%zero] : memref<1xf32>
      memref.store %difference, %wide[%zero] : memref<1xf64>
      gpu.return
    }
  }
}
