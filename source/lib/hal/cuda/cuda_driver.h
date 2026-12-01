#ifndef VERNON_HAL_CUDA_DRIVER_H
#define VERNON_HAL_CUDA_DRIVER_H

#include "platform/platform_library.h"

#include <cstddef>
#include <mutex>
#include <string>

namespace vernon::hal::cuda {

using Device = int;
using DevicePointer = unsigned long long;
using Context = struct ContextOpaque *;
using Module = struct ModuleOpaque *;
using Function = struct FunctionOpaque *;
using Stream = struct StreamOpaque *;
using Event = struct EventOpaque *;
using Graph = struct GraphOpaque *;
using GraphExec = struct GraphExecOpaque *;
using GraphNode = struct GraphNodeOpaque *;
using Result = int;

// CUDA_KERNEL_NODE_PARAMS_v2, whose prefix is the v1 layout that drivers before CUDA 12 read.
struct KernelNodeParams {
    Function function;
    unsigned gridDimX, gridDimY, gridDimZ;
    unsigned blockDimX, blockDimY, blockDimZ;
    unsigned sharedMemBytes;
    void **kernelParams;
    void **extra;
    void *kernel;
    Context context;
};

constexpr Result kSuccess = 0;
constexpr Result kErrorOutOfMemory = 2;
constexpr Result kNotReady = 600;
constexpr unsigned kEventDisableTiming = 0x2;
constexpr int kAttributeMultiprocessorCount = 16;

// The CUDA Driver API entry points, loaded from the driver library on first use.
struct Driver {
    using Init = Result (*)(unsigned);
    using DeviceGet = Result (*)(Device *, int);
    using DeviceGetAttribute = Result (*)(int *, int, Device);
    using DriverGetVersion = Result (*)(int *);
    using PrimaryContextRetain = Result (*)(Context *, Device);
    using PrimaryContextRelease = Result (*)(Device);
    using ContextSetCurrent = Result (*)(Context);
    using ErrorName = Result (*)(Result, const char **);
    using ErrorString = Result (*)(Result, const char **);
    using MemoryAllocate = Result (*)(DevicePointer *, size_t);
    using MemoryFree = Result (*)(DevicePointer);
    using HostAllocate = Result (*)(void **, size_t, unsigned);
    using HostFree = Result (*)(void *);
    using CopyHostToDeviceAsync = Result (*)(DevicePointer, const void *, size_t, Stream);
    using CopyDeviceToHostAsync = Result (*)(void *, DevicePointer, size_t, Stream);
    using CopyDeviceToDeviceAsync = Result (*)(DevicePointer, DevicePointer, size_t, Stream);
    using MemsetD8Async = Result (*)(DevicePointer, unsigned char, size_t, Stream);
    using ModuleLoadData = Result (*)(Module *, const void *, unsigned, int *, void **);
    using ModuleGetFunction = Result (*)(Function *, Module, const char *);
    using ModuleUnload = Result (*)(Module);
    using StreamCreate = Result (*)(Stream *, unsigned);
    using StreamDestroy = Result (*)(Stream);
    using StreamSynchronize = Result (*)(Stream);
    using EventCreate = Result (*)(Event *, unsigned);
    using EventDestroy = Result (*)(Event);
    using EventRecord = Result (*)(Event, Stream);
    using EventQuery = Result (*)(Event);
    using EventSynchronize = Result (*)(Event);
    using EventElapsedTime = Result (*)(float *, Event, Event);
    using LaunchKernel = Result (*)(Function, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                    Stream, void **, void **);
    using GraphCreate = Result (*)(Graph *, unsigned);
    using GraphDestroy = Result (*)(Graph);
    using GraphAddKernelNode = Result (*)(GraphNode *, Graph, const GraphNode *, size_t, const KernelNodeParams *);
    using GraphInstantiate = Result (*)(GraphExec *, Graph, unsigned long long);
    using GraphExecDestroy = Result (*)(GraphExec);
    using GraphLaunch = Result (*)(GraphExec, Stream);
    using GraphExecKernelNodeSetParams = Result (*)(GraphExec, GraphNode, const KernelNodeParams *);
    using OccupancyMaxActiveBlocksPerMultiprocessor = Result (*)(int *, Function, int, size_t);
    bool load();
    // Graph entry points are optional; without them launches go to the stream one by one.
    bool hasGraphs() const {
        return graphCreate && graphDestroy && graphAddKernelNode && graphInstantiate && graphExecDestroy &&
               graphLaunch && graphExecKernelNodeSetParams;
    }

    platform::PlatformLibrary library;
    std::mutex mutex;
    std::string error;
    bool attempted{};
    bool available{};
    Init init{};
    DeviceGet deviceGet{};
    DeviceGetAttribute deviceGetAttribute{};
    DriverGetVersion driverGetVersion{};
    PrimaryContextRetain primaryContextRetain{};
    PrimaryContextRelease primaryContextRelease{};
    ContextSetCurrent contextSetCurrent{};
    ErrorName errorName{};
    ErrorString errorString{};
    MemoryAllocate memoryAllocate{};
    MemoryFree memoryFree{};
    HostAllocate hostAllocate{};
    HostFree hostFree{};
    CopyHostToDeviceAsync copyHostToDeviceAsync{};
    CopyDeviceToHostAsync copyDeviceToHostAsync{};
    CopyDeviceToDeviceAsync copyDeviceToDeviceAsync{};
    MemsetD8Async memsetD8Async{};
    ModuleLoadData moduleLoadData{};
    ModuleGetFunction moduleGetFunction{};
    ModuleUnload moduleUnload{};
    StreamCreate streamCreate{};
    StreamDestroy streamDestroy{};
    StreamSynchronize streamSynchronize{};
    EventCreate eventCreate{};
    EventDestroy eventDestroy{};
    EventRecord eventRecord{};
    EventQuery eventQuery{};
    EventSynchronize eventSynchronize{};
    EventElapsedTime eventElapsedTime{};
    LaunchKernel launchKernel{};
    GraphCreate graphCreate{};
    GraphDestroy graphDestroy{};
    GraphAddKernelNode graphAddKernelNode{};
    GraphInstantiate graphInstantiate{};
    GraphExecDestroy graphExecDestroy{};
    GraphLaunch graphLaunch{};
    GraphExecKernelNodeSetParams graphExecKernelNodeSetParams{};
    OccupancyMaxActiveBlocksPerMultiprocessor occupancyMaxActiveBlocksPerMultiprocessor{};
};

Driver &driver();

} // namespace vernon::hal::cuda

#endif
