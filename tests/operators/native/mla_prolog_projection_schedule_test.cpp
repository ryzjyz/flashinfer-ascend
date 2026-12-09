// Host-only native wrapper for deterministic projection-scheduler tests.
// This file is outside the operator recipe and is never linked into production.
#include "mla_prolog_projection_schedule.h"

namespace optiling::mla_prolog_schedule {

extern "C" {

int MlaScheduleEvaluate(uint32_t t, uint32_t aicCount,
    ProjectionScheduleCandidate *candidates, uint32_t capacity) noexcept
{
    return static_cast<int>(EvaluateProjectionScheduleCandidates(t, aicCount, candidates, capacity));
}

int MlaSchedulePlan(uint32_t t, uint32_t aicCount, ProjectionSchedule *schedule) noexcept
{
    if (schedule == nullptr) {
        return 0;
    }
    *schedule = PlanProjectionSchedule(t, aicCount);
    return 1;
}

int MlaScheduleCached(uint32_t t, uint32_t aicCount, ProjectionSchedule *schedule) noexcept
{
    if (schedule == nullptr) {
        return 0;
    }
    *schedule = GetCachedProjectionSchedule(t, aicCount);
    return 1;
}

ProjectionScheduleCacheStats MlaScheduleCacheStats() noexcept
{
    return GetProjectionScheduleCacheStats();
}

uint32_t MlaScheduleCacheIndex(uint32_t t, uint32_t aicCount) noexcept
{
    return CacheIndex(t, aicCount);
}

int MlaScheduleBetter(const ProjectionSchedule *a, const ProjectionSchedule *b) noexcept
{
    if (a == nullptr || b == nullptr) {
        return 0;
    }
    return BetterProjectionSchedule(*a, *b) ? 1 : 0;
}

void MlaScheduleResetCache() noexcept
{
    ResetProjectionScheduleCacheForTesting();
}

} // extern "C"
} // namespace optiling::mla_prolog_schedule
