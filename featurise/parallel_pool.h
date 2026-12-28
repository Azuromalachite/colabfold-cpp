// Shared affinity-aware persistent worker pool for featurise/ headers (msa.h, species_pairing.h, ccd.h, ...).
// Keeping maxParallelThreads() and parallelFor() in one header ensures every caller shares a single
// ODR-consistent definition regardless of header include order.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

#if defined(__linux__) && !defined(__CUDACC__)
#include <sched.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#include <unistd.h>
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC__) && \
    (defined(__SSE2__) || defined(_M_X64))
#include <emmintrin.h>
#define LF_POOL_PAUSE() _mm_pause()
#else
#define LF_POOL_PAUSE() std::this_thread::yield()
#endif

namespace lf {
namespace detail {

// Effective parallel worker cap (<= 8): cached once per process so hot paths never re-open
// /sys/devices/system/cpu/online, and bounded by Linux CPU affinity (taskset / cgroups).
inline size_t maxParallelThreads() noexcept {
  static const size_t cached = []() noexcept -> size_t {
    size_t n = 0;
#if defined(__linux__) && !defined(__CUDACC__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (::sched_getaffinity(0, sizeof(mask), &mask) == 0) {
      const int cnt = CPU_COUNT(&mask);
      if (cnt > 0) n = (size_t)cnt;
    }
#endif
    if (n == 0) n = (size_t)std::thread::hardware_concurrency();
    if (n == 0) n = 1;
    if (n > 8) n = 8;
    return n;
  }();
  return cached;
}

inline std::atomic<bool>& poolForkedFlag() noexcept {
  static std::atomic<bool> flag{false};
  return flag;
}
#if defined(__unix__) || defined(__APPLE__)
inline void poolChildAtFork() noexcept {
  poolForkedFlag().store(true, std::memory_order_relaxed);
}
#endif

// Persistent lazy worker pool for detail::parallelFor: avoids per-call OS thread clone/join churn,
// prevents nested parallelFor oversubscription/deadlock, and stays fork- and exception-safe.
class ParallelPool {
 public:
  static ParallelPool& instance() {
    static ParallelPool* const p = new ParallelPool;      // (never destroyed: exit() in a worker or a forked child would have to join itself or end the process)
    return *p;
  }
  static bool& inWorker() noexcept {
    thread_local bool flag = false;
    return flag;
  }

  template <class Fn>
  bool tryRun(size_t n, size_t threads, Fn& fn) {
    if (inWorker() || poolForkedFlag().load(std::memory_order_relaxed)) return false;
    if (busy_.exchange(true, std::memory_order_acquire)) return false;
    struct BusyGuard {
      std::atomic<bool>& b;
      ~BusyGuard() noexcept { b.store(false, std::memory_order_release); }
    } busyGuard{busy_};

    const size_t needWorkers = threads - 1;
    ensureWorkers(needWorkers);
    const size_t availWorkers = workers_.size();
    if (availWorkers == 0) return false;
    const size_t activeThreads = std::min(threads, availWorkers + 1);
    const size_t chunk = (n + activeThreads - 1) / activeThreads;
    size_t activeWorkers = 0;
    for (size_t t = 1; t < activeThreads; ++t) {
      if (t * chunk < n) ++activeWorkers;
    }
    if (activeWorkers == 0) {
      fn(size_t(0), n, size_t(0));
      return true;
    }

    auto thunk = [](void* ctx, size_t lo, size_t hi, size_t tid) {
      (*static_cast<Fn*>(ctx))(lo, hi, tid);
    };
    std::exception_ptr err;
    {
      std::lock_guard<std::mutex> lk(mu_);
      taskFn_ = thunk;
      taskCtx_ = &fn;
      taskN_ = n;
      taskChunk_ = chunk;
      taskActiveWorkers_ = activeWorkers;
      taskErr_ = &err;
      remaining_.store(activeWorkers, std::memory_order_release);
      ++gen_;
    }
    cv_.notify_all();

    auto waitAll = [&]() noexcept {
      for (int spin = 0; spin < 64; ++spin) {
        if (remaining_.load(std::memory_order_acquire) == 0) return;
        LF_POOL_PAUSE();
      }
      if (remaining_.load(std::memory_order_acquire) == 0) return;
      std::unique_lock<std::mutex> dlk(doneMu_);
      doneCv_.wait(dlk, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
    };
    struct WaitGuard {
      decltype(waitAll)& w;
      ~WaitGuard() noexcept { w(); }
    } waitGuard{waitAll};

    try {
      fn(size_t(0), std::min(n, chunk), size_t(0));
    } catch (...) {
      std::lock_guard<std::mutex> elk(errMu_);
      if (!err) err = std::current_exception();
    }
    waitAll();
    if (err) std::rethrow_exception(err);
    return true;
  }

 private:
  ParallelPool() {
    workers_.reserve(7);
#if defined(__unix__) || defined(__APPLE__)
    ::pthread_atfork(nullptr, nullptr, poolChildAtFork);
#endif
  }
  ParallelPool(const ParallelPool&) = delete;
  ParallelPool& operator=(const ParallelPool&) = delete;

  void ensureWorkers(size_t need) {
    if (workers_.size() >= need) return;
    const uint64_t initGen = gen_;  // busy_ is held, so gen_ is quiescent here.
    try {
      while (workers_.size() < need) {
        const size_t wid = workers_.size() + 1;
        workers_.emplace_back([this, wid, initGen] { workerLoop(wid, initGen); });
      }
    } catch (const std::system_error&) {}
  }

  void workerLoop(size_t wid, uint64_t myGen) noexcept {
    inWorker() = true;
    for (;;) {
      void (*fn)(void*, size_t, size_t, size_t) = nullptr;
      void* ctx = nullptr;
      size_t n = 0, chunk = 0;
      bool active = false;
      std::exception_ptr* errPtr = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return gen_ != myGen; });
        myGen = gen_;
        if (wid <= taskActiveWorkers_) {
          active = true;
          fn = taskFn_;
          ctx = taskCtx_;
          n = taskN_;
          chunk = taskChunk_;
          errPtr = taskErr_;
        }
      }
      if (active) {
        const size_t lo = wid * chunk;
        const size_t hi = std::min(n, lo + chunk);
        if (lo < hi) {
          try {
            fn(ctx, lo, hi, wid);
          } catch (...) {
            std::lock_guard<std::mutex> elk(errMu_);
            if (!*errPtr) *errPtr = std::current_exception();
          }
        }
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> dlk(doneMu_);
          doneCv_.notify_one();
        }
      }
    }
  }

  std::atomic<bool> busy_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::mutex doneMu_;
  std::condition_variable doneCv_;
  std::mutex errMu_;
  uint64_t gen_ = 0;
  void (*taskFn_)(void*, size_t, size_t, size_t) = nullptr;
  void* taskCtx_ = nullptr;
  size_t taskN_ = 0, taskChunk_ = 0, taskActiveWorkers_ = 0;
  std::exception_ptr* taskErr_ = nullptr;
  std::atomic<size_t> remaining_{0};
  std::vector<std::thread> workers_;
};

template <class Fn>
inline void parallelFor(size_t n, size_t minPerThread, Fn&& fn) {
  if (n == 0) return;
  const size_t maxThreads = maxParallelThreads();
  size_t threads = n / std::max<size_t>(1, minPerThread);
  if (threads < 1) threads = 1;
  if (threads > maxThreads) threads = maxThreads;
  if (threads == 1) {
    fn(size_t(0), n, size_t(0));
    return;
  }
  if (!ParallelPool::instance().tryRun(n, threads, fn)) {
    fn(size_t(0), n, size_t(0));
  }
}

}  // namespace detail
}  // namespace lf
