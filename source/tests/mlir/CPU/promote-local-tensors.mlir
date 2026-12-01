// RUN: %vernon-opt --vernon-promote-local-tensors %s | %FileCheck %s
// RUN: %vernon-opt "--vernon-promote-local-tensors=spirv=true" %s | %FileCheck %s --check-prefix=SPIRV
//
// A loop-carried Tensor updated at runtime indices lives in one private array: the loop no longer carries it, a
// dynamic read is a clamped load, and a dynamic insert stores back the old element when its index is out of range.
// CHECK-LABEL: func.func @carried(
// CHECK: llvm.alloca %{{.*}} x !llvm.array<6 x f32>
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK-NOT: tensor.
// CHECK: arith.cmpi ult
// CHECK: llvm.load %{{.*}} : !llvm.ptr -> f32
// CHECK: arith.select %{{.*}}, %{{.*}}, %{{.*}} : f32
// CHECK-NEXT: arith.index_cast
// CHECK-NEXT: llvm.getelementptr
// CHECK-NEXT: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr
// CHECK-NEXT: }
// CHECK: tensor.from_elements
// CHECK: return
// SPIRV-LABEL: func.func @carried(
// SPIRV: spirv.Variable : !spirv.ptr<!spirv.array<2 x vector<4xf32>>, Function>
// SPIRV: arith.divui
// SPIRV: arith.remui
// SPIRV: spirv.AccessChain %{{.*}}[%{{.*}}, %{{.*}}] : !spirv.ptr<!spirv.array<2 x vector<4xf32>>, Function>, i32, i32
// SPIRV: spirv.Store "Function"
//
// While the old version is still read, two versions are live, so the Tensor keeps its register form and the insert
// becomes per-element selects.
// CHECK-LABEL: func.func @two_versions(
// CHECK-NOT: llvm.alloca
// CHECK-NOT: tensor.insert
// CHECK: arith.select
// CHECK: tensor.from_elements
// CHECK: return
//
// A Tensor an inlined helper returned in a Tuple is read straight from the Tuple's constructor, so it stays one web
// with one root and is promoted.
// CHECK-LABEL: func.func @through_tuple(
// CHECK: llvm.alloca %{{.*}} x !llvm.array<6 x f32>
// CHECK-NOT: vernon.tuple_create
// CHECK-NOT: vernon.tuple_get
// CHECK: llvm.load %{{.*}} : !llvm.ptr -> f32
// CHECK: return
//
// A dynamic read and insert bound every axis, so an out-of-range column cannot reach the next row's element.
// CHECK-LABEL: func.func @per_axis(
// CHECK: llvm.alloca %{{.*}} x !llvm.array<6 x f32>
// CHECK-COUNT-2: arith.cmpi ult
// CHECK: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr
// CHECK-COUNT-2: arith.cmpi ult
// CHECK: llvm.load %{{.*}} : !llvm.ptr -> f32
// CHECK: return
//
// A while loop and an if join the versions they carry into one web, and drop the Tensor positions they carried.
// CHECK-LABEL: func.func @through_while(
// CHECK: llvm.alloca %{{.*}} x !llvm.array<6 x f32>
// CHECK: scf.while (%{{.*}} = %{{.*}}) : (i32) -> i32 {
// CHECK: } do {
// CHECK: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr
// CHECK: scf.yield %{{.*}} : i32
// CHECK: llvm.load %{{.*}} : !llvm.ptr -> f32
// CHECK: return
// CHECK-LABEL: func.func @through_if(
// CHECK: llvm.alloca %{{.*}} x !llvm.array<6 x f32>
// CHECK: scf.if %{{.*}} {
// CHECK: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr
// CHECK: }
// CHECK: llvm.load %{{.*}} : !llvm.ptr -> f32
// CHECK: return
//
// An operation that takes the whole Tensor reads it back from the array at that point, and later updates continue in
// the array.
// CHECK-LABEL: func.func @escape_between_updates(
// CHECK: llvm.alloca %{{.*}} x !llvm.array<6 x f32>
// CHECK: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr
// CHECK: %[[SNAPSHOT:.*]] = tensor.from_elements
// CHECK-NEXT: arith.negf %[[SNAPSHOT]] : tensor<6xf32>
// CHECK: arith.select
// CHECK: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr
// CHECK: tensor.from_elements
// CHECK: return
//
// Only a dynamic index needs the array; constant indices fold to scalars.
// CHECK-LABEL: func.func @static_indices(
// CHECK-NOT: llvm.alloca
// CHECK: tensor.from_elements
// CHECK: return
//
// A web with two roots would need both written into the array on their paths, so it keeps its register form.
// CHECK-LABEL: func.func @two_roots(
// CHECK-NOT: llvm.alloca
// CHECK: scf.if %{{.*}} -> (tensor<6xf32>)
// CHECK: arith.select
// CHECK: return

module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @carried(%count: index, %value: f32) -> tensor<6xf32> {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %initial = arith.constant dense<0.0> : tensor<6xf32>
    %result = scf.for %index = %zero to %count step %one iter_args(%lanes = %initial) -> (tensor<6xf32>) {
      %old = tensor.extract %lanes[%index] : tensor<6xf32>
      %sum = arith.addf %old, %value : f32
      %next = tensor.insert %sum into %lanes[%index] : tensor<6xf32>
      scf.yield %next : tensor<6xf32>
    }
    return %result : tensor<6xf32>
  }

  func.func @two_versions(%index: index, %value: f32) -> f32 {
    %initial = arith.constant dense<1.0> : tensor<6xf32>
    %next = tensor.insert %value into %initial[%index] : tensor<6xf32>
    %old = tensor.extract %initial[%index] : tensor<6xf32>
    %new = tensor.extract %next[%index] : tensor<6xf32>
    %sum = arith.addf %old, %new : f32
    return %sum : f32
  }

  func.func @through_tuple(%index: index, %value: f32) -> f32 {
    %initial = arith.constant dense<0.0> : tensor<6xf32>
    %next = tensor.insert %value into %initial[%index] : tensor<6xf32>
    %pair = "vernon.tuple_create"(%next, %value) : (tensor<6xf32>, f32) -> tuple<tensor<6xf32>, f32>
    %unpacked = "vernon.tuple_get"(%pair) {index = 0 : i64} : (tuple<tensor<6xf32>, f32>) -> tensor<6xf32>
    %again = tensor.insert %value into %unpacked[%index] : tensor<6xf32>
    %read = tensor.extract %again[%index] : tensor<6xf32>
    return %read : f32
  }

  func.func @per_axis(%row: index, %column: index, %value: f32) -> f32 {
    %initial = arith.constant dense<0.0> : tensor<2x3xf32>
    %next = tensor.insert %value into %initial[%row, %column] : tensor<2x3xf32>
    %read = tensor.extract %next[%column, %row] : tensor<2x3xf32>
    return %read : f32
  }

  func.func @through_while(%count: i32, %value: f32) -> f32 {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %initial = arith.constant dense<0.0> : tensor<6xf32>
    %last:2 = scf.while (%index = %zero, %lanes = %initial) : (i32, tensor<6xf32>) -> (i32, tensor<6xf32>) {
      %more = arith.cmpi ult, %index, %count : i32
      scf.condition(%more) %index, %lanes : i32, tensor<6xf32>
    } do {
    ^bb0(%i: i32, %carried: tensor<6xf32>):
      %slot = arith.index_cast %i : i32 to index
      %next = tensor.insert %value into %carried[%slot] : tensor<6xf32>
      %step = arith.addi %i, %one : i32
      scf.yield %step, %next : i32, tensor<6xf32>
    }
    %slot = arith.index_cast %count : i32 to index
    %read = tensor.extract %last#1[%slot] : tensor<6xf32>
    return %read : f32
  }

  func.func @through_if(%flag: i1, %index: index, %value: f32) -> f32 {
    %initial = arith.constant dense<0.0> : tensor<6xf32>
    %chosen = scf.if %flag -> (tensor<6xf32>) {
      %next = tensor.insert %value into %initial[%index] : tensor<6xf32>
      scf.yield %next : tensor<6xf32>
    } else {
      scf.yield %initial : tensor<6xf32>
    }
    %read = tensor.extract %chosen[%index] : tensor<6xf32>
    return %read : f32
  }

  func.func @escape_between_updates(%index: index, %value: f32) -> tensor<6xf32> {
    %initial = arith.constant dense<0.0> : tensor<6xf32>
    %next = tensor.insert %value into %initial[%index] : tensor<6xf32>
    %doubled = arith.negf %next : tensor<6xf32>
    %again = tensor.insert %value into %next[%index] : tensor<6xf32>
    %sum = arith.addf %doubled, %again : tensor<6xf32>
    return %sum : tensor<6xf32>
  }

  func.func @static_indices(%value: f32) -> f32 {
    %two = arith.constant 2 : index
    %initial = arith.constant dense<0.0> : tensor<6xf32>
    %next = tensor.insert %value into %initial[%two] : tensor<6xf32>
    %read = tensor.extract %next[%two] : tensor<6xf32>
    return %read : f32
  }

  func.func @two_roots(%flag: i1, %index: index, %value: f32) -> f32 {
    %zeros = arith.constant dense<0.0> : tensor<6xf32>
    %ones = arith.constant dense<1.0> : tensor<6xf32>
    %chosen = scf.if %flag -> (tensor<6xf32>) {
      scf.yield %zeros : tensor<6xf32>
    } else {
      scf.yield %ones : tensor<6xf32>
    }
    %next = tensor.insert %value into %chosen[%index] : tensor<6xf32>
    %read = tensor.extract %next[%index] : tensor<6xf32>
    return %read : f32
  }
}
