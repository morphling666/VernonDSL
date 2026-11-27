#include "VernonHal.h"

#include <gtest/gtest.h>

#include <string>

#if defined(VERNON_HAS_DIRECTX12_RUNTIME)
#include "hal/d3d12/d3d12_state.h"

namespace {

// Messages are injected as application messages, so the test exercises the reporting without relying on which API
// misuse a given debug layer version detects.
TEST(HalValidation, D3D12MessagesFailTheNextOperationOnce) {
    vernon::hal::d3d12::DeviceState state;
    std::string error;
    if (!state.initialize(0, VERNON_HAL_DEVICE_VALIDATION, error) || !state.infoQueue)
        GTEST_SKIP() << "no D3D12 device with the debug layer: " << error;

    state.infoQueue->AddApplicationMessage(D3D12_MESSAGE_SEVERITY_INFO, "an informational message");
    EXPECT_TRUE(state.synchronize(error)) << "messages below warning severity are filtered: " << error;

    state.infoQueue->AddApplicationMessage(D3D12_MESSAGE_SEVERITY_ERROR, "an injected error");
    EXPECT_FALSE(state.synchronize(error));
    EXPECT_NE(error.find("D3D12 validation: an injected error"), std::string::npos) << error;
    error.clear();
    EXPECT_TRUE(state.synchronize(error)) << "taking the messages clears them: " << error;
}

} // namespace
#endif
