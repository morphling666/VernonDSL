#include "runtime/cpu_workgroup_dispatch.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

template <typename Callback> VernonStatus forEachLane(VernonCpuRange &range, Callback &&callback) {
    for (size_t localLinear = range.lane_begin; localLinear < range.lane_end; ++localLinear) {
        range.active_lane = localLinear;
        const VernonStatus status = callback(vernon::runtime::cpuRangeCoordinates(range, localLinear));
        if (status != VERNON_STATUS_OK)
            return status;
    }
    return VERNON_STATUS_OK;
}

class CpuWorkgroupDispatchTest : public ::testing::Test {
protected:
    void SetUp() override {
        vernon::runtime::CpuWorkgroupSchedulerConfig config{8, 256};
#if defined(VERNON_RUNTIME_PROFILE_WEB)
        config.executionPolicy = vernon::runtime::CpuSchedulerExecutionPolicy::CallingThread;
#endif
        scheduler_ = vernon::runtime::CpuWorkgroupScheduler::create(config, error_);
        ASSERT_NE(scheduler_, nullptr) << error_;
    }

    static void yield(VernonCpuRange &range, uint64_t site) {
        range.yielded_site = site;
        range.outcome = VERNON_CPU_RANGE_YIELDED;
    }

    std::string error_;
    std::unique_ptr<vernon::runtime::CpuWorkgroupScheduler> scheduler_;
};

TEST_F(CpuWorkgroupDispatchTest, ExecutesEachInvocationInContiguousGroupRangesAndReusesWorkers) {
    constexpr uint32_t grid[3]{7, 5, 3};
    constexpr uint32_t workgroup[3]{4, 2, 1};
    constexpr size_t invocationCount = 7 * 5 * 3 * 4 * 2;
    std::array<std::atomic<uint32_t>, invocationCount> visits{};
    std::array<std::set<std::thread::id>, 2> launchThreads;

    for (size_t launch = 0; launch < launchThreads.size(); ++launch) {
        std::mutex threadsMutex;
        ASSERT_EQ(
            scheduler_->dispatch(grid, workgroup,
                                 [&](VernonCpuRange &range) {
                                     {
                                         std::lock_guard lock(threadsMutex);
                                         launchThreads[launch].insert(std::this_thread::get_id());
                                     }
                                     EXPECT_EQ(range.lane_begin, 0u);
                                     EXPECT_EQ(range.lane_end, 8u);
                                     return forEachLane(range, [&](const vernon::runtime::CpuLaneCoordinates &lane) {
                                         visits[lane.linearIndex].fetch_add(1, std::memory_order_relaxed);
                                         EXPECT_EQ(lane.global[0], lane.group[0] * workgroup[0] + lane.local[0]);
                                         EXPECT_EQ(lane.global[1], lane.group[1] * workgroup[1] + lane.local[1]);
                                         return VERNON_STATUS_OK;
                                     });
                                 }),
            VERNON_STATUS_OK)
            << scheduler_->lastDiagnostic();
    }

    for (const std::atomic<uint32_t> &visit : visits)
        EXPECT_EQ(visit.load(std::memory_order_relaxed), 2u);
    EXPECT_FALSE(launchThreads[0].empty());
    EXPECT_FALSE(launchThreads[1].empty());
    EXPECT_LE(launchThreads[0].size(), 8u);
    EXPECT_LE(launchThreads[1].size(), 8u);
    std::set<std::thread::id> workerPool = launchThreads[0];
    workerPool.insert(launchThreads[1].begin(), launchThreads[1].end());
    EXPECT_LE(workerPool.size(), 8u);
}

TEST_F(CpuWorkgroupDispatchTest, DispatchesOneOriginalVirtualGroup) {
    constexpr uint32_t grid[3]{4, 3, 2};
    constexpr uint32_t workgroup[3]{4, 2, 1};
    constexpr size_t selectedGroup = 17;
    size_t visits = 0;
    ASSERT_EQ(scheduler_->dispatchGroupInline(grid, workgroup, selectedGroup,
                                              [&](VernonCpuRange &range) {
                                                  EXPECT_EQ(range.group[0], 1u);
                                                  EXPECT_EQ(range.group[1], 1u);
                                                  EXPECT_EQ(range.group[2], 1u);
                                                  return forEachLane(
                                                      range, [&](const vernon::runtime::CpuLaneCoordinates &lane) {
                                                          EXPECT_EQ(lane.global[0], 4u + lane.local[0]);
                                                          EXPECT_EQ(lane.global[1], 2u + lane.local[1]);
                                                          EXPECT_EQ(lane.global[2], 1u);
                                                          ++visits;
                                                          return VERNON_STATUS_OK;
                                                      });
                                              }),
              VERNON_STATUS_OK)
        << scheduler_->lastDiagnostic();
    EXPECT_EQ(visits, 8u);
}

TEST_F(CpuWorkgroupDispatchTest, CallingThreadPolicyReusesRangePhaseEngineWithoutWorkers) {
    std::string error;
    auto scheduler = vernon::runtime::CpuWorkgroupScheduler::create(
        {1, 256, vernon::runtime::CpuSchedulerExecutionPolicy::CallingThread}, error);
    ASSERT_NE(scheduler, nullptr) << error;
    constexpr uint32_t grid[3]{3, 1, 1};
    constexpr uint32_t workgroup[3]{4, 1, 1};
    std::array<uint32_t, 12> visits{};
    const std::thread::id callingThread = std::this_thread::get_id();

    ASSERT_EQ(scheduler->dispatch(grid, workgroup,
                                  [&](VernonCpuRange &range) {
                                      EXPECT_EQ(std::this_thread::get_id(), callingThread);
                                      if (range.phase == 0) {
                                          yield(range, 7);
                                          return VERNON_STATUS_OK;
                                      }
                                      return forEachLane(range, [&](const vernon::runtime::CpuLaneCoordinates &lane) {
                                          ++visits[lane.linearIndex];
                                          return VERNON_STATUS_OK;
                                      });
                                  }),
              VERNON_STATUS_OK)
        << scheduler->lastDiagnostic();
    EXPECT_TRUE(std::all_of(visits.begin(), visits.end(), [](uint32_t count) { return count == 1; }));
}

TEST_F(CpuWorkgroupDispatchTest, InlineDispatchBypassesWorkerPoolForMultipleLargeGroups) {
    constexpr uint32_t grid[3]{4, 1, 1};
    constexpr uint32_t workgroup[3]{256, 1, 1};
    const std::thread::id callingThread = std::this_thread::get_id();
    std::atomic<size_t> visits{};

    ASSERT_EQ(scheduler_->dispatchInline(grid, workgroup,
                                         [&](VernonCpuRange &range) {
                                             EXPECT_EQ(std::this_thread::get_id(), callingThread);
                                             visits.fetch_add(range.lane_end - range.lane_begin,
                                                              std::memory_order_relaxed);
                                             return VERNON_STATUS_OK;
                                         }),
              VERNON_STATUS_OK)
        << scheduler_->lastDiagnostic();
    EXPECT_EQ(visits.load(std::memory_order_relaxed), 1024u);
}

TEST_F(CpuWorkgroupDispatchTest, PersistsSharedStorageAcrossNonblockingPhases) {
    constexpr uint32_t grid[3]{2, 1, 1};
    constexpr uint32_t workgroup[3]{4, 1, 1};
    std::array<int32_t, 10> result{};

    ASSERT_EQ(scheduler_->dispatch(grid, workgroup,
                                   [&](VernonCpuRange &range) {
                                       const uint64_t address = vernonCpuWorkgroupAddress(
                                           0, sizeof(std::atomic<int32_t>), alignof(std::atomic<int32_t>), 0);
                                       if (!address)
                                           return VERNON_STATUS_INTERNAL_ERROR;
                                       auto *shared = reinterpret_cast<std::atomic<int32_t> *>(address);
                                       if (range.phase == 0) {
                                           if (range.lane_begin == 0)
                                               new (shared)
                                                   std::atomic<int32_t>(static_cast<int32_t>(range.group[0] * 100));
                                           yield(range, 0);
                                           return VERNON_STATUS_OK;
                                       }
                                       if (range.phase == 1) {
                                           VernonStatus status =
                                               forEachLane(range, [&](const vernon::runtime::CpuLaneCoordinates &lane) {
                                                   result[lane.group[0] * 4 + lane.local[0]] =
                                                       shared->fetch_add(1, std::memory_order_relaxed);
                                                   return VERNON_STATUS_OK;
                                               });
                                           yield(range, 1);
                                           return status;
                                       }
                                       if (range.lane_begin == 0)
                                           result[8 + range.group[0]] = shared->load(std::memory_order_relaxed);
                                       return VERNON_STATUS_OK;
                                   }),
              VERNON_STATUS_OK)
        << scheduler_->lastDiagnostic();

    for (size_t group = 0; group < 2; ++group) {
        std::array<int32_t, 4> previous{result[group * 4], result[group * 4 + 1], result[group * 4 + 2],
                                        result[group * 4 + 3]};
        std::sort(previous.begin(), previous.end());
        const int32_t base = static_cast<int32_t>(group * 100);
        EXPECT_EQ(previous, (std::array<int32_t, 4>{base, base + 1, base + 2, base + 3}));
        EXPECT_EQ(result[8 + group], base + 4);
    }
}

TEST_F(CpuWorkgroupDispatchTest, SupportsRepeatedPhaseGenerations) {
    constexpr uint32_t grid[3]{2, 1, 1};
    constexpr uint32_t workgroup[3]{4, 1, 1};
    std::array<std::atomic<uint32_t>, 2> generations{};

    ASSERT_EQ(scheduler_->dispatch(grid, workgroup,
                                   [&](VernonCpuRange &range) {
                                       if (range.phase == 64)
                                           return VERNON_STATUS_OK;
                                       if ((range.phase & 1) == 0 && range.lane_begin == 0)
                                           generations[range.group[0]].fetch_add(1, std::memory_order_relaxed);
                                       else if ((range.phase & 1) != 0 &&
                                                generations[range.group[0]].load(std::memory_order_relaxed) !=
                                                    (range.phase + 1) / 2)
                                           return VERNON_STATUS_INTERNAL_ERROR;
                                       yield(range, range.phase);
                                       return VERNON_STATUS_OK;
                                   }),
              VERNON_STATUS_OK)
        << scheduler_->lastDiagnostic();
    EXPECT_EQ(generations[0].load(std::memory_order_relaxed), 32u);
    EXPECT_EQ(generations[1].load(std::memory_order_relaxed), 32u);
}

TEST_F(CpuWorkgroupDispatchTest, PersistsLanePrivateScratchAcrossPhases) {
    constexpr uint32_t grid[3]{1, 1, 1};
    constexpr uint32_t workgroup[3]{16, 1, 1};

    ASSERT_EQ(scheduler_->dispatch(grid, workgroup,
                                   [&](VernonCpuRange &range) {
                                       VernonStatus status =
                                           forEachLane(range, [&](const vernon::runtime::CpuLaneCoordinates &lane) {
                                               const uint64_t address =
                                                   vernonCpuLaneAddress(7, sizeof(uint32_t), alignof(uint32_t), 0);
                                               if (!address)
                                                   return VERNON_STATUS_INTERNAL_ERROR;
                                               auto *value = reinterpret_cast<uint32_t *>(address);
                                               if (range.phase == 0)
                                                   *value = lane.local[0] + 100;
                                               else if (*value != lane.local[0] + 100)
                                                   return VERNON_STATUS_INTERNAL_ERROR;
                                               return VERNON_STATUS_OK;
                                           });
                                       if (range.phase == 0)
                                           yield(range, 0);
                                       return status;
                                   }),
              VERNON_STATUS_OK)
        << scheduler_->lastDiagnostic();
}

#if !defined(VERNON_RUNTIME_PROFILE_WEB)
TEST_F(CpuWorkgroupDispatchTest, RunsConcurrentDispatchesWithinOneWorkerBudget) {
    constexpr uint32_t grid[3]{8, 1, 1};
    constexpr uint32_t workgroup[3]{4, 1, 1};
    std::mutex mutex;
    std::condition_variable rendezvous;
    size_t arrived = 0;
    bool release = false;
    bool timedOut = false;
    std::array<VernonStatus, 2> statuses{VERNON_STATUS_INTERNAL_ERROR, VERNON_STATUS_INTERNAL_ERROR};
    std::array<std::thread, 2> callers;

    for (size_t dispatch = 0; dispatch < callers.size(); ++dispatch) {
        callers[dispatch] = std::thread([&, dispatch] {
            statuses[dispatch] = scheduler_->dispatch(grid, workgroup, [&](VernonCpuRange &) {
                std::unique_lock lock(mutex);
                ++arrived;
                if (arrived == 8) {
                    release = true;
                    rendezvous.notify_all();
                } else if (!rendezvous.wait_for(lock, std::chrono::seconds(5), [&] { return release; })) {
                    timedOut = true;
                    release = true;
                    rendezvous.notify_all();
                }
                return VERNON_STATUS_OK;
            });
        });
    }
    for (std::thread &caller : callers)
        caller.join();

    EXPECT_FALSE(timedOut);
    EXPECT_EQ(arrived, 16u);
    EXPECT_EQ(statuses[0], VERNON_STATUS_OK);
    EXPECT_EQ(statuses[1], VERNON_STATUS_OK);
}
#endif

TEST_F(CpuWorkgroupDispatchTest, ContainsRangeFailuresAndInvalidOutcomes) {
    constexpr uint32_t grid[3]{2, 1, 1};
    constexpr uint32_t workgroup[3]{4, 1, 1};

    EXPECT_EQ(scheduler_->dispatch(grid, workgroup,
                                   [](VernonCpuRange &range) {
                                       return range.group[0] == 0 ? VERNON_STATUS_INTERNAL_ERROR : VERNON_STATUS_OK;
                                   }),
              VERNON_STATUS_INTERNAL_ERROR);
    EXPECT_NE(scheduler_->lastDiagnostic().find("CPU range returned an error"), std::string::npos);

    EXPECT_EQ(scheduler_->dispatch(grid, workgroup,
                                   [](VernonCpuRange &range) {
                                       range.outcome = UINT32_MAX;
                                       return VERNON_STATUS_OK;
                                   }),
              VERNON_STATUS_INTERNAL_ERROR);
    EXPECT_NE(scheduler_->lastDiagnostic().find("invalid phase outcome"), std::string::npos);
}

TEST_F(CpuWorkgroupDispatchTest, ReportsArenaOverflowAndSealsAtFirstYield) {
    constexpr uint32_t grid[3]{1, 1, 1};
    constexpr uint32_t workgroup[3]{4, 1, 1};

    EXPECT_EQ(scheduler_->dispatch(grid, workgroup,
                                   [&](VernonCpuRange &) {
                                       EXPECT_EQ(vernonCpuWorkgroupAddress(0, 128 * 1024 + 1, 4, 0), 0u);
                                       return VERNON_STATUS_OK;
                                   }),
              VERNON_STATUS_INTERNAL_ERROR);
    EXPECT_EQ(scheduler_->dispatch(grid, workgroup,
                                   [&](VernonCpuRange &) {
                                       EXPECT_EQ(vernonCpuLaneAddress(0, uint64_t{1} << 63, 1, 0), 0u);
                                       return VERNON_STATUS_OK;
                                   }),
              VERNON_STATUS_INTERNAL_ERROR);

    EXPECT_EQ(scheduler_->dispatch(grid, workgroup,
                                   [&](VernonCpuRange &range) {
                                       if (range.phase == 0) {
                                           EXPECT_NE(vernonCpuWorkgroupAddress(0, 4, 4, 0), 0u);
                                           yield(range, 0);
                                           return VERNON_STATUS_OK;
                                       }
                                       EXPECT_EQ(vernonCpuWorkgroupAddress(1, 4, 4, 0), 0u);
                                       return VERNON_STATUS_OK;
                                   }),
              VERNON_STATUS_INTERNAL_ERROR);
    EXPECT_NE(scheduler_->lastDiagnostic().find("not established during preflight"), std::string::npos);
}

#if !defined(VERNON_RUNTIME_PROFILE_WEB)
TEST_F(CpuWorkgroupDispatchTest, KeepsWorkerCountBoundedForLargeWorkgroups) {
    constexpr uint32_t grid[3]{1, 1, 1};
    constexpr uint32_t workgroup[3]{256, 1, 1};
    std::atomic<uint32_t> visits{};
    std::mutex threadsMutex;
    std::set<std::thread::id> threads;

    ASSERT_EQ(scheduler_->dispatch(grid, workgroup,
                                   [&](VernonCpuRange &range) {
                                       {
                                           std::lock_guard lock(threadsMutex);
                                           threads.insert(std::this_thread::get_id());
                                       }
                                       visits.fetch_add(static_cast<uint32_t>(range.lane_end - range.lane_begin),
                                                        std::memory_order_relaxed);
                                       return VERNON_STATUS_OK;
                                   }),
              VERNON_STATUS_OK)
        << scheduler_->lastDiagnostic();
    EXPECT_EQ(visits.load(std::memory_order_relaxed), 256u);
    EXPECT_GT(threads.size(), 1u);
    EXPECT_LE(threads.size(), 8u);
}
#endif

TEST_F(CpuWorkgroupDispatchTest, PartitionsUnevenLaneChunksWithoutEmptyRanges) {
    constexpr uint32_t grid[3]{2, 1, 1};
    constexpr uint32_t workgroup[3]{6, 1, 1};
    std::array<std::atomic<uint32_t>, 12> visits{};

    ASSERT_EQ(scheduler_->dispatch(grid, workgroup,
                                   [&](VernonCpuRange &range) {
                                       if (range.lane_begin >= range.lane_end)
                                           return VERNON_STATUS_INTERNAL_ERROR;
                                       return forEachLane(
                                           range, [&](const vernon::runtime::CpuLaneCoordinates &coordinates) {
                                               visits[coordinates.linearIndex].fetch_add(1, std::memory_order_relaxed);
                                               return VERNON_STATUS_OK;
                                           });
                                   }),
              VERNON_STATUS_OK)
        << scheduler_->lastDiagnostic();
    for (const std::atomic<uint32_t> &visit : visits)
        EXPECT_EQ(visit.load(std::memory_order_relaxed), 1u);
}

TEST_F(CpuWorkgroupDispatchTest, ExecutesTinyDispatchInline) {
    constexpr uint32_t grid[3]{1, 1, 1};
    constexpr uint32_t workgroup[3]{8, 1, 1};
    const std::thread::id caller = std::this_thread::get_id();

    ASSERT_EQ(scheduler_->dispatch(grid, workgroup,
                                   [&](VernonCpuRange &range) {
                                       EXPECT_EQ(std::this_thread::get_id(), caller);
                                       EXPECT_EQ(range.lane_begin, 0u);
                                       EXPECT_EQ(range.lane_end, 8u);
                                       return VERNON_STATUS_OK;
                                   }),
              VERNON_STATUS_OK);
}

TEST_F(CpuWorkgroupDispatchTest, AllocatesLaneStateAsOneContiguousGroupSlab) {
    constexpr uint32_t grid[3]{1, 1, 1};
    constexpr uint32_t workgroup[3]{256, 1, 1};
    std::vector<uint64_t> addresses(256);

    ASSERT_EQ(scheduler_->dispatch(grid, workgroup,
                                   [&](VernonCpuRange &range) {
                                       return forEachLane(range, [&](const vernon::runtime::CpuLaneCoordinates &lane) {
                                           addresses[lane.local[0]] =
                                               vernonCpuLaneAddress(42, sizeof(uint64_t), alignof(uint64_t), 0);
                                           return addresses[lane.local[0]] ? VERNON_STATUS_OK
                                                                           : VERNON_STATUS_INTERNAL_ERROR;
                                       });
                                   }),
              VERNON_STATUS_OK)
        << scheduler_->lastDiagnostic();

    for (size_t lane = 1; lane < addresses.size(); ++lane)
        EXPECT_EQ(addresses[lane], addresses[0] + lane * sizeof(uint64_t));
}

TEST_F(CpuWorkgroupDispatchTest, ReusedGroupStateReadsZeroButKeepsCoroutineFrames) {
    constexpr uint32_t grid[3]{3, 1, 1};
    constexpr uint32_t workgroup[3]{4, 1, 1};
    std::array<bool, 3> sharedReadZero{};
    std::array<bool, 3> lanesReadZero{};
    std::array<bool, 3> coroutinesNull{};
    std::array<uint64_t, 3> frameAddress{};
    std::array<uint64_t, 3> frameValue{};
    int sentinel = 0;

    ASSERT_EQ(scheduler_->dispatchInline(
                  grid, workgroup,
                  [&](VernonCpuRange &range) {
                      const size_t group = range.group[0];
                      if (range.phase == 1)
                          return forEachLane(range, [&](const vernon::runtime::CpuLaneCoordinates &lane) {
                              return range.lane_coroutines[lane.local[0]] == &sentinel ? VERNON_STATUS_OK
                                                                                       : VERNON_STATUS_INTERNAL_ERROR;
                          });
                      auto *shared = reinterpret_cast<uint32_t *>(vernonCpuWorkgroupAddress(0, 4, 4, 0));
                      if (!shared)
                          return VERNON_STATUS_INTERNAL_ERROR;
                      sharedReadZero[group] = *shared == 0;
                      *shared = static_cast<uint32_t>(group + 1);
                      lanesReadZero[group] = true;
                      coroutinesNull[group] = true;
                      const VernonStatus status =
                          forEachLane(range, [&](const vernon::runtime::CpuLaneCoordinates &lane) {
                              auto *value = reinterpret_cast<uint32_t *>(vernonCpuLaneAddress(1, 4, 4, 0));
                              auto *frame = reinterpret_cast<uint64_t *>(
                                  vernonCpuLaneAddress(VERNON_CPU_LANE_COROUTINE_FRAME_SITE, 8, 8, 0));
                              if (!value || !frame)
                                  return VERNON_STATUS_INTERNAL_ERROR;
                              lanesReadZero[group] = lanesReadZero[group] && *value == 0;
                              *value = 7;
                              coroutinesNull[group] =
                                  coroutinesNull[group] && range.lane_coroutines[lane.local[0]] == nullptr;
                              range.lane_coroutines[lane.local[0]] = &sentinel;
                              if (lane.local[0] == 0) {
                                  frameAddress[group] = reinterpret_cast<uint64_t>(frame);
                                  frameValue[group] = *frame;
                              }
                              *frame = group + 1;
                              return VERNON_STATUS_OK;
                          });
                      yield(range, 0);
                      return status;
                  }),
              VERNON_STATUS_OK)
        << scheduler_->lastDiagnostic();

    for (size_t group = 0; group < 3; ++group) {
        EXPECT_TRUE(sharedReadZero[group]) << group;
        EXPECT_TRUE(lanesReadZero[group]) << group;
        EXPECT_TRUE(coroutinesNull[group]) << group;
        EXPECT_EQ(frameAddress[group], frameAddress[0]) << group;
        if (group > 0)
            EXPECT_EQ(frameValue[group], group) << group;
    }
}

TEST_F(CpuWorkgroupDispatchTest, ConsecutiveDispatchesOfOneVolumeReadZeroUnderNewSiteLayouts) {
    constexpr uint32_t grid[3]{1, 1, 1};
    constexpr uint32_t workgroup[3]{4, 1, 1};
    const auto readsZero = [](uint64_t address, size_t size) {
        const auto *bytes = reinterpret_cast<const unsigned char *>(address);
        return address && std::all_of(bytes, bytes + size, [](unsigned char byte) { return byte == 0; });
    };
    const auto fill = [](uint64_t address, size_t size) { std::fill_n(reinterpret_cast<char *>(address), size, 1); };
    const auto dispatchSites = [&](std::vector<std::pair<uint64_t, size_t>> laneSites, uint64_t sharedSite,
                                   size_t sharedSize) {
        bool zero = true;
        bool disjoint = true;
        const VernonStatus status = scheduler_->dispatchInline(grid, workgroup, [&](VernonCpuRange &range) {
            const uint64_t shared = vernonCpuWorkgroupAddress(sharedSite, sharedSize, 8, 0);
            zero = zero && readsZero(shared, sharedSize);
            if (shared)
                fill(shared, sharedSize);
            return forEachLane(range, [&](const vernon::runtime::CpuLaneCoordinates &) {
                std::vector<std::pair<uint64_t, size_t>> extents;
                for (const auto &[site, size] : laneSites) {
                    const uint64_t address = vernonCpuLaneAddress(site, size, 8, 0);
                    zero = zero && readsZero(address, size);
                    if (address)
                        fill(address, size);
                    for (const auto &[other, otherSize] : extents)
                        disjoint = disjoint && (address + size <= other || other + otherSize <= address);
                    extents.emplace_back(address, size);
                }
                return VERNON_STATUS_OK;
            });
        });
        EXPECT_EQ(status, VERNON_STATUS_OK) << scheduler_->lastDiagnostic();
        EXPECT_TRUE(zero);
        EXPECT_TRUE(disjoint);
    };

    dispatchSites({{1, 16}}, 0, 64);
    dispatchSites({{2, 8}, {3, 64}}, 5, 32);
    dispatchSites({{1, 16}, {4, 256}}, 0, 128);
}

TEST_F(CpuWorkgroupDispatchTest, StreamsLargeGridThroughBoundedActiveGroups) {
    constexpr uint32_t grid[3]{100000, 1, 1};
    constexpr uint32_t workgroup[3]{1, 1, 1};
    std::atomic<size_t> completed{};

    ASSERT_EQ(scheduler_->dispatch(grid, workgroup,
                                   [&](VernonCpuRange &) {
                                       completed.fetch_add(1, std::memory_order_relaxed);
                                       return VERNON_STATUS_OK;
                                   }),
              VERNON_STATUS_OK)
        << scheduler_->lastDiagnostic();
    EXPECT_EQ(completed.load(std::memory_order_relaxed), 100000u);
}

TEST_F(CpuWorkgroupDispatchTest, RejectsWorkgroupsAboveConfiguredVolumeBeforeExecution) {
    constexpr uint32_t grid[3]{1, 1, 1};
    constexpr uint32_t workgroup[3]{257, 1, 1};
    std::atomic<bool> executed{};

    EXPECT_EQ(scheduler_->dispatch(grid, workgroup,
                                   [&](VernonCpuRange &) {
                                       executed.store(true, std::memory_order_relaxed);
                                       return VERNON_STATUS_OK;
                                   }),
              VERNON_STATUS_INVALID_ARGUMENT);
    EXPECT_FALSE(executed.load(std::memory_order_relaxed));
}

TEST(CpuWorkgroupSchedulerConfig, RejectsInvalidLimits) {
    std::string error;
    EXPECT_EQ(vernon::runtime::CpuWorkgroupScheduler::create({0, 16}, error), nullptr);
    EXPECT_FALSE(error.empty());
    error.clear();
    EXPECT_EQ(vernon::runtime::CpuWorkgroupScheduler::create({8, 0}, error), nullptr);
    EXPECT_FALSE(error.empty());
}

TEST(CpuWorkgroupHelpers, FailHardOutsideActiveWorkgroup) {
    EXPECT_DEATH_IF_SUPPORTED((void)vernonCpuWorkgroupAddress(0, 4, 4, 0), "vernonCpuWorkgroupAddress called outside");
    EXPECT_DEATH_IF_SUPPORTED((void)vernonCpuLaneAddress(0, 4, 4, 0), "vernonCpuLaneAddress called outside");
    EXPECT_DEATH_IF_SUPPORTED(vernonCpuWorkgroupBarrier(0), "vernonCpuWorkgroupBarrier called outside");
    EXPECT_DEATH_IF_SUPPORTED((void)vernonCpuWorkgroupLane(), "vernonCpuWorkgroupLane called outside");
}

} // namespace
