// RUN: %vernon-opt --vernon-validate %s -o %t

module attributes {vernon.compiler_contract_version = 1 : i64, vernon.program_version = 2 : i64} {
  func.func @same_lane_device_epoch(
      %scratch: !vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %gid: tensor<3xi32> {
        vernon.interface = "input", vernon.builtin = "global_invocation_id"
      }) attributes {
        vernon.entry, vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 8, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %gx_i32 = tensor.extract %gid[%zero] : tensor<3xi32>
    %gy_i32 = tensor.extract %gid[%one] : tensor<3xi32>
    %gz_i32 = tensor.extract %gid[%two] : tensor<3xi32>
    %gx = arith.index_cast %gx_i32 : i32 to index
    %gy = arith.index_cast %gy_i32 : i32 to index
    %gz = arith.index_cast %gz_i32 : i32 to index
    %offset = arith.addi %gx, %one : index
    %value = arith.constant 1.0 : f32
    "vernon.store"(%value, %scratch, %offset, %gy, %gz)
        : (f32, !vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device">,
           index, index, index) -> ()
    "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    %loaded = "vernon.load"(%scratch, %offset, %gy, %gz)
        : (!vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device">,
           index, index, index) -> f32
    return
  }

  func.func @same_lane_device_epoch_2d(
      %scratch: !vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %gid: tensor<3xi32> {
        vernon.interface = "input", vernon.builtin = "global_invocation_id"
      }) attributes {
        vernon.entry, vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 8, 4, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %gx_i32 = tensor.extract %gid[%zero] : tensor<3xi32>
    %gy_i32 = tensor.extract %gid[%one] : tensor<3xi32>
    %gz_i32 = tensor.extract %gid[%two] : tensor<3xi32>
    %gx = arith.index_cast %gx_i32 : i32 to index
    %gy = arith.index_cast %gy_i32 : i32 to index
    %gz = arith.index_cast %gz_i32 : i32 to index
    %value = arith.constant 1.0 : f32
    "vernon.store"(%value, %scratch, %gy, %gx, %gz)
        : (f32, !vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device">,
           index, index, index) -> ()
    "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    %loaded = "vernon.load"(%scratch, %gy, %gx, %gz)
        : (!vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device">,
           index, index, index) -> f32
    return
  }

  func.func @same_lane_device_epoch_3d(
      %scratch: !vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %gid: tensor<3xi32> {
        vernon.interface = "input", vernon.builtin = "global_invocation_id"
      }) attributes {
        vernon.entry, vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 4, 2, 2>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %gx_i32 = tensor.extract %gid[%zero] : tensor<3xi32>
    %gy_i32 = tensor.extract %gid[%one] : tensor<3xi32>
    %gz_i32 = tensor.extract %gid[%two] : tensor<3xi32>
    %gx = arith.index_cast %gx_i32 : i32 to index
    %gy = arith.index_cast %gy_i32 : i32 to index
    %gz = arith.index_cast %gz_i32 : i32 to index
    %value = arith.constant 1.0 : f32
    "vernon.store"(%value, %scratch, %gz, %gy, %gx)
        : (f32, !vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device">, index, index, index) -> ()
    "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    %loaded = "vernon.load"(%scratch, %gz, %gy, %gx)
        : (!vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device">, index, index, index) -> f32
    return
  }

  // A device-scope barrier makes the workgroup's device writes visible to all its lanes, so the read may cross lanes.
  func.func @cross_lane_device_epoch_storage_barrier(
      %scratch: !vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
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
    "vernon.store"(%value, %scratch, %gx, %gy, %gz)
        : (f32, !vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device">, index, index, index) -> ()
    "vernon.barrier"() {ordering = "acquire_release", scope = "device"} : () -> ()
    %next = arith.addi %gx, %one : index
    %neighbor = arith.remui %next, %eight : index
    %loaded = "vernon.load"(%scratch, %neighbor, %gy, %gz)
        : (!vernon.tensor_view<f32, [-1, -1, -1], "read_write", "device">, index, index, index) -> f32
    return
  }

  func.func @store_shared(%shared: !vernon.tensor_view<i32, [8], "read_write", "workgroup">, %lane: index) {
    %value = arith.index_cast %lane : index to i32
    "vernon.store"(%value, %shared, %lane) : (i32, !vernon.tensor_view<i32, [8], "read_write", "workgroup">, index) -> ()
    return
  }

  func.func @load_shared(%shared: !vernon.tensor_view<i32, [8], "read_write", "workgroup">, %lane: index) -> i32 {
    %value = "vernon.load"(%shared, %lane) : (!vernon.tensor_view<i32, [8], "read_write", "workgroup">, index) -> i32
    return %value : i32
  }

  func.func @workgroup_storage_through_helpers(
      %lid: tensor<3xi32> {
        vernon.interface = "input", vernon.builtin = "local_invocation_id"
      }) attributes {
        vernon.entry, vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 8, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %eight = arith.constant 8 : index
    %shared = "vernon.workgroup_alloc"() : () -> !vernon.tensor_view<i32, [8], "read_write", "workgroup">
    %lane_i32 = tensor.extract %lid[%zero] : tensor<3xi32>
    %lane = arith.index_cast %lane_i32 : i32 to index
    func.call @store_shared(%shared, %lane) : (!vernon.tensor_view<i32, [8], "read_write", "workgroup">, index) -> ()
    "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    %next = arith.addi %lane, %one : index
    %neighbor = arith.remui %next, %eight : index
    %loaded = func.call @load_shared(%shared, %neighbor)
        : (!vernon.tensor_view<i32, [8], "read_write", "workgroup">, index) -> i32
    return
  }

  // The barrier and the neighbor's read sit in sibling branches no loop repeats, so no path waits at the barrier and
  // then reads; the read is in the write's phase.
  func.func @barrier_and_read_in_sibling_branches(
      %scratch: !vernon.tensor_view<f32, [-1], "read_write", "device"> {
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
    %eight = arith.constant 8 : index
    %gx_i32 = tensor.extract %gid[%zero] : tensor<3xi32>
    %gx = arith.index_cast %gx_i32 : i32 to index
    %value = arith.constant 1.0 : f32
    "vernon.store"(%value, %scratch, %gx) : (f32, !vernon.tensor_view<f32, [-1], "read_write", "device">, index) -> ()
    scf.if %flag {
      "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    } else {
      %next = arith.addi %gx, %one : index
      %neighbor = arith.remui %next, %eight : index
      %loaded = "vernon.load"(%scratch, %neighbor)
          : (!vernon.tensor_view<f32, [-1], "read_write", "device">, index) -> f32
    }
    return
  }

  // A lone invocation per workgroup has no other lane whose write the barrier could publish.
  func.func @scatter_barrier_and_read_in_unit_workgroup(
      %scratch: !vernon.tensor_view<f32, [-1], "read_write", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 0 : i64
      },
      %slots: !vernon.tensor_view<i32, [-1], "read", "device"> {
        vernon.interface = "resource", vernon.set = 0 : i64, vernon.binding = 1 : i64
      },
      %gid: tensor<3xi32> {
        vernon.interface = "input", vernon.builtin = "global_invocation_id"
      }) attributes {
        vernon.entry, vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 1, 1, 1>
      } {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %gx_i32 = tensor.extract %gid[%zero] : tensor<3xi32>
    %gx = arith.index_cast %gx_i32 : i32 to index
    %slot_i32 = "vernon.load"(%slots, %gx) : (!vernon.tensor_view<i32, [-1], "read", "device">, index) -> i32
    %slot = arith.index_cast %slot_i32 : i32 to index
    %value = arith.constant 1.0 : f32
    "vernon.store"(%value, %scratch, %slot) {distinct}
        : (f32, !vernon.tensor_view<f32, [-1], "read_write", "device">, index) -> ()
    "vernon.barrier"() {ordering = "acquire_release", scope = "workgroup"} : () -> ()
    %neighbor = arith.addi %slot, %one : index
    %loaded = "vernon.load"(%scratch, %neighbor)
        : (!vernon.tensor_view<f32, [-1], "read_write", "device">, index) -> f32
    return
  }
}
