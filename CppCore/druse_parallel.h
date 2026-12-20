// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#ifndef DRUSE_PARALLEL_H
#define DRUSE_PARALLEL_H

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <type_traits>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace druse {

inline std::atomic<int32_t> &maxThreadsStorage() {
    static std::atomic<int32_t> limit{0}; // 0 = hardware concurrency
    return limit;
}

inline int32_t hardwareThreads() {
    unsigned int hc = std::thread::hardware_concurrency();
    return hc > 0 ? static_cast<int32_t>(hc) : 4;
}

inline int32_t max_threads() {
    int32_t lim = maxThreadsStorage().load(std::memory_order_relaxed);
    return lim > 0 ? lim : hardwareThreads();
}

inline int32_t set_max_threads(int32_t maxThreads) {
    maxThreadsStorage().store(maxThreads > 0 ? maxThreads : 0, std::memory_order_relaxed);
    return max_threads();
}

template <typename T>
struct BlockedRange {
    T begin_;
    T end_;
    size_t grain_;

    BlockedRange(T b, T e, size_t grain = 1) : begin_(b), end_(e), grain_(grain > 0 ? grain : 1) {}
    T begin() const { return begin_; }
    T end() const { return end_; }
    size_t grain() const { return grain_; }
};

/// Dynamic work-stealing parallel_for over BlockedRange<T>, backed by native Apple GCD
/// (`dispatch_apply_f`) with zero external dependencies and strict `max_threads()` enforcement.
template <typename T, typename Fn>
inline void parallel_for(const BlockedRange<T> &range, const Fn &fn) {
    if (range.end_ <= range.begin_) return;
    const size_t total = static_cast<size_t>(range.end_ - range.begin_);
    const int32_t workers = std::min<int32_t>(max_threads(), static_cast<int32_t>(total));

    if (workers <= 1 || total <= range.grain_) {
        fn(BlockedRange<T>(range.begin_, range.end_, range.grain_));
        return;
    }

    // Partition into ~4 chunks per worker for dynamic load balancing across uneven items
    const size_t targetChunks = static_cast<size_t>(workers) * 4u;
    const size_t chunkSize = std::max(range.grain_, (total + targetChunks - 1u) / targetChunks);
    const size_t numChunks = (total + chunkSize - 1u) / chunkSize;
    const size_t actualWorkers = std::min(static_cast<size_t>(workers), numChunks);

#ifdef __APPLE__
    struct Context {
        T base;
        size_t total;
        size_t chunkSize;
        size_t numChunks;
        size_t grain;
        const Fn *fn;
        std::atomic<size_t> nextChunk{0};
    };

    Context ctx{ range.begin_, total, chunkSize, numChunks, range.grain_, &fn };
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f(actualWorkers, q, &ctx, [](void *raw, size_t) {
        auto *c = static_cast<Context *>(raw);
        while (true) {
            size_t cid = c->nextChunk.fetch_add(1u, std::memory_order_relaxed);
            if (cid >= c->numChunks) break;
            size_t off0 = cid * c->chunkSize;
            size_t off1 = std::min(off0 + c->chunkSize, c->total);
            (*c->fn)(BlockedRange<T>(
                static_cast<T>(c->base + static_cast<T>(off0)),
                static_cast<T>(c->base + static_cast<T>(off1)),
                c->grain
            ));
        }
    });
#else
    fn(BlockedRange<T>(range.begin_, range.end_, range.grain_));
#endif
}

/// Index-based parallel_for(begin, end, [&](T i) { ... }).
template <typename T, typename Fn>
inline void parallel_for(T begin, T end, const Fn &fn) {
    if (end <= begin) return;
    parallel_for(BlockedRange<T>(begin, end, 1), [&](const BlockedRange<T> &r) {
        for (T i = r.begin(); i < r.end(); ++i) {
            fn(i);
        }
    });
}

} // namespace druse

#endif /* DRUSE_PARALLEL_H */
