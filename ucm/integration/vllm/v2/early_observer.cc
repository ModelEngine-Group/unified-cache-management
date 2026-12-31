// A passive V2 Store between Cache and Posix. The public prefix verdict
// collapses all tiers into one bit, but this call still has the missing keys.
#include <algorithm>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

#include "store.h"

namespace UC::Store {
namespace {
using Keys = std::vector<BlockId>;
using Boundary = std::pair<std::int64_t, bool>;

// The proxy releases the GIL but calls the Store synchronously on the same
// thread. No worker, global map, or cross-request key lifetime is needed.
struct Observation {
    bool active = false;
    bool valid = false;
    bool seen = false;
    Keys hits;
};

thread_local Observation observation;

void Observe(const Keys& keys, std::int64_t index) noexcept
{
    auto& scope = observation;
    if (!scope.active) { return; }
    if (scope.seen || index < -1 || index >= static_cast<std::int64_t>(keys.size())) {
        scope.valid = false;
        return;
    }
    scope.seen = true;
    try {
        scope.hits.assign(keys.begin(), keys.begin() + (index + 1));
    } catch (...) {
        // A failed observation must not fail an otherwise successful lookup.
        scope.valid = false;
    }
}

class LookupObserver final : public Store {
public:
    Status Setup(const Dict& config) override
    {
        config.Get("__ucm_lower_store__", lower_);
        if (auto status = config.Result(); status.Failure()) { return status; }
        if (!lower_) { return Status::InvalidParam("LookupObserver requires a lower Store"); }
        return Status::Ok();
    }

    Boundary LookupOnPrefix(const Keys& keys) override
    {
        auto result = lower_->LookupOnPrefix(keys);
        Observe(keys, result.first);
        return result;
    }

    std::pair<std::vector<std::uint8_t>, bool> Lookup(const Keys& keys) override
    {
        return lower_->Lookup(keys);
    }
    Boundary LookupOnReverse(const Keys& keys) override { return lower_->LookupOnReverse(keys); }
    void Touch(const Keys& keys) override { lower_->Touch(keys); }
    Status PrepareLoad(const Keys& keys) override { return lower_->PrepareLoad(keys); }
    void FinishLoad(const Keys& keys, bool ok) override { lower_->FinishLoad(keys, ok); }
    Expected<std::vector<std::uint8_t>> PrepareDump(const Keys& keys) override
    {
        return lower_->PrepareDump(keys);
    }
    void FinishDump(const Keys& keys, bool ok) override { lower_->FinishDump(keys, ok); }
    Status Load(std::size_t id, JobDescriptor job) override { return lower_->Load(id, std::move(job)); }
    Status Dump(std::size_t id, JobDescriptor job) override { return lower_->Dump(id, std::move(job)); }
    std::vector<std::pair<std::size_t, bool>> GetFinished() override { return lower_->GetFinished(); }
    Status Wait(std::size_t id) override { return lower_->Wait(id); }
    Prefetchable* AsPrefetchable() override { return lower_->AsPrefetchable(); }
    Offloadable* AsOffloadable() override { return lower_->AsOffloadable(); }

private:
    Store* lower_ = nullptr;
};
}  // namespace

extern "C" UC_EXPORT Store* UCCreateStore() { return new (std::nothrow) LookupObserver(); }
extern "C" UC_EXPORT void UCDestroyStore(Store* store) { delete store; }

extern "C" UC_EXPORT bool UCBeginPrefixObservation()
{
    auto& scope = observation;
    if (scope.active) {
        scope.valid = false;
        return false;
    }
    scope.hits.clear();
    scope.active = true;
    scope.valid = true;
    scope.seen = false;
    return true;
}

// The caller copies these bytes before the next observation on this thread.
// No pointer to the Cache's transient missing-key vector escapes its call.
extern "C" UC_EXPORT std::int64_t UCEndPrefixObservation(const void** data)
{
    static_assert(sizeof(BlockId) == 16);
    auto& scope = observation;
    const bool valid = scope.active && scope.valid && scope.seen;
    scope.active = false;
    *data = valid ? scope.hits.data() : nullptr;
    return valid ? static_cast<std::int64_t>(scope.hits.size()) : -1;
}
}  // namespace UC::Store
