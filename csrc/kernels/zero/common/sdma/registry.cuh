/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The gfx1250 queue registry (Zero research notes 06 §3): one per process and GPU. It owns the SDMA
// queues and lends them out in leases: a lease holds its queues alone until it is destroyed, so
// two users never write one ring (the ring cursors live with the user, Zero research notes 06
// §2.3).
//
// Lanes (06 §3.2): a process runs at most 16 SDMA queues with packets pending at once, blocked
// ones included; one more waits until one of them goes idle, or up to ~2.57 ms (Zero research notes
// 04 R1). Every lease is on a lane; posts on one lane run in post order across streams, and the
// queues of one launch fit the lane. With the users' rule that one call's queues fit the lane and
// the ones that may wait are joined before the call returns (a collective call posts on a send and
// a receive or gated poster and joins them; ZeroEP's queues only copy and signal, and go idle on
// their own), a lane has at most its size in queues that may wait, and the lanes of a process add
// up to the budget. As a post waits for the lane's earlier ones, the ranks of a group post on a
// lane in one order, as on one communicator: two ops that each wait for the other ranks, posted in
// opposite orders on two ranks, would never finish. Which lane: PRIMUS_TURBO_ZERO_SDMA_LANES,
// "name:queues,..." (default "main:16"), the ZeroEP leases on "ep" and the collective ones on
// "collective" if those exist, everything else on "main". PRIMUS_TURBO_ZERO_SDMA_ACTIVE_QUEUES
// (default and at most 16) is the budget: less leaves room for another SDMA user on the GPU, whose
// next queue waits too while this process has 16 active. At most
// PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE queues (default 4, KFD allows 6) are leased on one
// engine; which engine a queue runs on matters little (R3, E08).
//
// Queues are created on first use and kept for the next lease (creating one takes ~7 ms); a lease
// gives its queues back drained (rptr == wptr) or destroys them. PRIMUS_TURBO_ZERO_SDMA_WATCHDOG=s
// reports every leased queue whose engine has not moved for s seconds with the packet it stopped
// at (debugging only: a thread polls the queues' pointers).
#pragma once

#include "kernels/zero/common/sdma/sdma_queue.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace primus_turbo::sdma {

// Active queues a process may have at once (Zero research notes 04 R1).
constexpr int kActiveQueues = 16;

inline int env_int(const char *name, int dflt) {
    const char *v = std::getenv(name);
    if (v == nullptr || *v == 0)
        return dflt;
    char      *end;
    const long n = std::strtol(v, &end, 10);
    PRIMUS_TURBO_CHECK(*end == 0 && n >= 0, name, "=", v, ": must be a non-negative integer");
    return (int) n;
}

struct LeaseRequest {
    std::string      owner;   // for errors and watchdog reports; picks the lane
    std::vector<int> engines; // queue i runs on engines[i]
    uint64_t         ring_bytes;
};

class Registry;

class Lane {
public:
    Lane(std::string name, int size) : name(std::move(name)), size(size) {}
    Lane(const Lane &)            = delete;
    Lane &operator=(const Lane &) = delete;

    // Call before posting on `stream`. Posts on one lane run in post order; a post on another
    // stream than the last waits for the last stream's work so far (not while capturing a graph:
    // the capture fixes the order). The last stream must outlive the switch.
    void order(hipStream_t stream) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!posted_) {
            stream_ = stream, posted_ = true;
            return;
        }
        if (stream == stream_)
            return;
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        PRIMUS_TURBO_CHECK_HIP(hipStreamIsCapturing(stream, &capture));
        if (capture == hipStreamCaptureStatusNone) {
            if (event_ == nullptr)
                PRIMUS_TURBO_CHECK_HIP(hipEventCreateWithFlags(&event_, hipEventDisableTiming));
            PRIMUS_TURBO_CHECK_HIP(hipEventRecord(event_, stream_));
            PRIMUS_TURBO_CHECK_HIP(hipStreamWaitEvent(stream, event_, 0));
        }
        stream_ = stream;
    }

    const std::string name;
    const int         size; // queues active at once at most

private:
    std::mutex  mu_;
    bool        posted_ = false;
    hipStream_t stream_ = nullptr;
    hipEvent_t  event_  = nullptr;
};

class Lease {
public:
    ~Lease();
    Lease(const Lease &)            = delete;
    Lease &operator=(const Lease &) = delete;

    // Call before posting on `stream` (Lane::order).
    void order(hipStream_t stream) { lane.order(stream); }

    const std::string        owner;
    Lane                    &lane;
    const std::vector<int>   engines;
    const uint64_t           ring_bytes; // requested; the queues' rings may be larger
    std::vector<SdmaQueue *> queues;
    DeviceQueue             *dq = nullptr; // device memory, one per queue

private:
    friend class Registry;
    Lease(Registry &registry, Lane &lane, const LeaseRequest &r)
        : owner(r.owner), lane(lane), engines(r.engines), ring_bytes(r.ring_bytes),
          registry_(registry) {}

    Registry           &registry_;
    std::vector<size_t> slots_;
};

class Registry {
public:
    // Never destroyed: leases held by Python objects may outlive static destruction.
    static Registry &of(int device) {
        static std::mutex                mu;
        static std::map<int, Registry *> registries;
        std::lock_guard<std::mutex>      lock(mu);
        Registry                       *&r = registries[device];
        if (r == nullptr)
            r = new Registry(device);
        return *r;
    }

    int num_engines() const { return engines_; }

    // The lane of `owner`'s leases.
    Lane &lane_of(const std::string &owner) {
        Lane *l = nullptr;
        if (owner.rfind("zero_ep/", 0) == 0)
            l = lane("ep");
        else if (owner.rfind("zero_collective", 0) == 0)
            l = lane("collective");
        if (l == nullptr)
            l = lane("main");
        PRIMUS_TURBO_CHECK(
            l != nullptr, owner, ": no lane; PRIMUS_TURBO_ZERO_SDMA_LANES=", lanes_spec_,
            " needs a \"main\" lane (\"ep\" for ZeroEP, \"collective\" ", "for the collectives)");
        return *l;
    }

    std::shared_ptr<Lease> lease(const LeaseRequest &r) {
        std::lock_guard<std::mutex> lock(mu_);
        PRIMUS_TURBO_CHECK(!r.engines.empty(), r.owner, ": a lease of no queues");
        Lane     &lane = lane_of(r.owner);
        const int n    = (int) r.engines.size();
        PRIMUS_TURBO_CHECK(n <= lane.size, r.owner, ": ", n, " queues exceed lane ", lane.name,
                           " (", lane.size, " queues; PRIMUS_TURBO_ZERO_SDMA_LANES=", lanes_spec_,
                           ")");
        std::vector<int> wanted(engines_, 0);
        for (int e : r.engines) {
            PRIMUS_TURBO_CHECK(e >= 0 && e < engines_, r.owner, ": SDMA engine ", e, " of ",
                               engines_);
            wanted[e]++;
        }
        for (int e = 0; e < engines_; e++)
            PRIMUS_TURBO_CHECK(users_[e] + wanted[e] <= per_engine_, r.owner, ": ", wanted[e],
                               " more queues on SDMA engine ", e, " (", owners_on(e),
                               ") exceed PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE=", per_engine_);

        std::unique_ptr<Lease> l(new Lease(*this, lane, r));
        try {
            for (int e : r.engines) {
                const size_t s = take(e, r.ring_bytes);
                l->slots_.push_back(s);
                l->queues.push_back(slots_[s].q.get());
            }
            std::vector<DeviceQueue> dq;
            for (SdmaQueue *q : l->queues)
                dq.push_back(q->device_queue());
            PRIMUS_TURBO_CHECK_HIP(hipMalloc(&l->dq, n * sizeof(DeviceQueue)));
            PRIMUS_TURBO_CHECK_HIP(
                hipMemcpy(l->dq, dq.data(), n * sizeof(DeviceQueue), hipMemcpyHostToDevice));
        } catch (...) {
            for (size_t s : l->slots_)
                slots_[s].leased = false;
            if (l->dq != nullptr)
                (void) hipFree(l->dq);
            l->slots_.clear(); // nothing for ~Lease to give back
            throw;
        }
        for (int e : r.engines)
            users_[e]++;
        live_.push_back(l.get());
        return std::shared_ptr<Lease>(l.release());
    }

    // One lease for every user of a context (owner and engines), who must post in one stream
    // order: the ZeroEP engines of a process group, say. Its rings are the first user's.
    std::shared_ptr<Lease> shared(const LeaseRequest &r) {
        std::lock_guard<std::mutex> lock(shared_mu_);
        std::weak_ptr<Lease>       &slot = shared_[{r.owner, r.engines}];
        if (auto l = slot.lock()) {
            PRIMUS_TURBO_CHECK(l->ring_bytes >= r.ring_bytes, "the ", r.owner,
                               " SDMA queues of device ", device_, " have ", l->ring_bytes,
                               "-byte rings, ", r.ring_bytes, " needed");
            return l;
        }
        auto l = lease(r);
        slot   = l;
        return l;
    }

private:
    friend class Lease;

    struct Slot {
        std::unique_ptr<SdmaQueue> q;
        int                        engine;
        bool                       leased = false;
    };

    explicit Registry(int device)
        : device_(device), node_(kfd_node_of(device)), engines_((int) sdma::num_engines(node_)),
          per_engine_(std::min(env_int("PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE", 4), 6)),
          budget_(std::min(env_int("PRIMUS_TURBO_ZERO_SDMA_ACTIVE_QUEUES", kActiveQueues),
                           kActiveQueues)),
          users_(engines_) {
        add_lanes();
        const int watchdog = env_int("PRIMUS_TURBO_ZERO_SDMA_WATCHDOG", 0);
        if (watchdog > 0)
            std::thread([this, watchdog] { watch(watchdog); }).detach();
    }

    void add_lanes() {
        const char *raw         = std::getenv("PRIMUS_TURBO_ZERO_SDMA_LANES");
        lanes_spec_             = raw != nullptr && *raw ? raw : "main:" + std::to_string(budget_);
        const std::string  what = "PRIMUS_TURBO_ZERO_SDMA_LANES=" + lanes_spec_;
        std::istringstream in(lanes_spec_);
        std::string        item;
        int                total = 0;
        while (std::getline(in, item, ',')) {
            const size_t colon = item.find(':');
            const char  *size  = colon == std::string::npos ? "" : item.c_str() + colon + 1;
            char        *end;
            const long   n    = std::strtol(size, &end, 10);
            const auto   name = item.substr(0, colon);
            PRIMUS_TURBO_CHECK(!name.empty() && *size != 0 && *end == 0 && n >= 1 &&
                                   lane(name) == nullptr,
                               what, ": lanes are name:queues, names distinct, queues >= 1");
            lanes_.push_back(std::make_unique<Lane>(name, (int) n));
            total += (int) n;
        }
        PRIMUS_TURBO_CHECK(!lanes_.empty() && total <= budget_, what, ": ", total,
                           " queues exceed the ", budget_, " a process may have active ",
                           "(PRIMUS_TURBO_ZERO_SDMA_ACTIVE_QUEUES, at most ", kActiveQueues, ")");
    }

    Lane *lane(const std::string &name) {
        for (auto &l : lanes_)
            if (l->name == name)
                return l.get();
        return nullptr;
    }

    // A free queue on `engine` with a ring of at least `ring_bytes`, created if there is none.
    size_t take(int engine, uint64_t ring_bytes) {
        size_t small = slots_.size();
        for (size_t s = 0; s < slots_.size(); s++) {
            Slot &sl = slots_[s];
            if (sl.engine != engine || sl.leased)
                continue;
            if (sl.q && sl.q->ring_bytes() >= ring_bytes) {
                sl.leased = true;
                return s;
            }
            small = s;
        }
        size_t s = small;
        if (s == slots_.size())
            slots_.push_back({nullptr, engine});
        slots_[s].q.reset(); // KFD's count is per engine: give the small ring back first
        try {
            slots_[s].q = std::make_unique<SdmaQueue>(node_, (uint32_t) engine, ring_bytes);
        } catch (const std::exception &err) {
            if (!created_)
                throw std::runtime_error(
                    std::string(err.what()) +
                    "\nThis process has no Zero SDMA queue yet: once ROCr has created its own SDMA "
                    "queues (any hipMemcpy with HSA_ENABLE_SDMA unset), KFD may have none left for "
                    "Zero (Zero research notes 04 E06). Run with HSA_ENABLE_SDMA=0.");
            throw;
        }
        created_         = true;
        slots_[s].leased = true;
        return s;
    }

    void give_back(Lease &l) {
        int current = device_;
        (void) hipGetDevice(&current);
        (void) hipSetDevice(device_);
        (void) hipDeviceSynchronize();
        (void) hipSetDevice(current);
        std::lock_guard<std::mutex> lock(mu_);
        for (size_t s : l.slots_) {
            Slot      &sl = slots_[s];
            const auto t0 = std::chrono::steady_clock::now();
            while (sl.q->rptr() != sl.q->wptr() &&
                   std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2))
                std::this_thread::yield();
            if (sl.q->rptr() != sl.q->wptr()) {
                std::fprintf(
                    stderr,
                    "[primus_turbo zero] %s: the SDMA queue on engine %d did not drain (rptr "
                    "%llu, wptr %llu); destroying it\n",
                    l.owner.c_str(), sl.engine, (unsigned long long) sl.q->rptr(),
                    (unsigned long long) sl.q->wptr());
                sl.q.reset();
            }
            sl.leased = false;
            users_[sl.engine]--;
        }
        live_.erase(std::find(live_.begin(), live_.end(), &l));
        (void) hipFree(l.dq);
    }

    std::string owners_on(int engine) const {
        std::ostringstream out;
        const char        *sep = "";
        for (const Lease *l : live_)
            for (int e : l->engines)
                if (e == engine) {
                    out << sep << l->owner;
                    sep = ", ";
                    break;
                }
        return out.str();
    }

    // Bytes [at, at + n) of the ring, through a side stream (the ring is device memory).
    static bool read(const void *src, void *dst, size_t n, hipStream_t side) {
        if (hipMemcpyAsync(dst, src, n, hipMemcpyDefault, side) != hipSuccess)
            return false;
        const auto t0 = std::chrono::steady_clock::now();
        while (hipStreamQuery(side) == hipErrorNotReady)
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(1))
                return false;
        return true;
    }

    static std::string describe(const uint32_t *pkt, hipStream_t side) {
        std::ostringstream out;
        const uint32_t     op = pkt[0] & 0xff, sub = (pkt[0] >> 8) & 0xff;
        auto               func = [](uint32_t f) -> std::string {
            return f == 3 ? "==" : f == 5 ? ">=" : "func " + std::to_string(f);
        };
        char buf[160];
        if (op == 8 && (pkt[0] >> 31)) { // POLL_REGMEM on memory
            const uint64_t addr = pkt[1] | (uint64_t) pkt[2] << 32;
            uint32_t       now  = 0;
            const bool     ok   = read((const void *) addr, &now, 4, side);
            std::snprintf(buf, sizeof(buf),
                          "POLL_REGMEM until (u32 at 0x%llx & 0x%x) %s %u, now %s",
                          (unsigned long long) addr, pkt[4], func((pkt[0] >> 28) & 7).c_str(),
                          pkt[3], ok ? std::to_string(now).c_str() : "unreadable");
        } else if (op == 1 && (pkt[0] >> 30 & 1)) { // COPY with wait
            const uint64_t addr = pkt[2] | (uint64_t) pkt[3] << 32;
            const uint64_t ref  = pkt[4] | (uint64_t) pkt[5] << 32;
            uint64_t       now  = 0;
            const bool     ok   = read((const void *) addr, &now, 8, side);
            std::snprintf(buf, sizeof(buf), "COPY waiting until (u64 at 0x%llx) %s %llu, now %s",
                          (unsigned long long) addr, func(pkt[1] & 7).c_str(),
                          (unsigned long long) ref,
                          ok ? std::to_string(now).c_str() : "unreadable");
        } else {
            std::snprintf(buf, sizeof(buf), "op %u sub-op %u: %08x %08x %08x %08x", op, sub, pkt[0],
                          pkt[1], pkt[2], pkt[3]);
        }
        out << buf;
        return out.str();
    }

    void watch(int seconds) {
        try {
            PRIMUS_TURBO_CHECK_HIP(hipSetDevice(device_));
            hipStream_t side;
            PRIMUS_TURBO_CHECK_HIP(hipStreamCreateWithFlags(&side, hipStreamNonBlocking));
            struct Seen {
                uint64_t                              rptr = ~0ull;
                std::chrono::steady_clock::time_point since;
                bool                                  told = false;
            };
            std::vector<Seen> seen;
            for (;;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                std::lock_guard<std::mutex> lock(mu_);
                const auto                  now = std::chrono::steady_clock::now();
                seen.resize(slots_.size());
                for (const Lease *l : live_)
                    for (size_t k = 0; k < l->slots_.size(); k++) {
                        const Slot    &sl = slots_[l->slots_[k]];
                        const uint64_t rp = sl.q->rptr(), wp = sl.q->wptr();
                        Seen          &x = seen[l->slots_[k]];
                        if (rp == wp || rp != x.rptr) {
                            x = {rp, now, false};
                            continue;
                        }
                        if (x.told || now - x.since < std::chrono::seconds(seconds))
                            continue;
                        x.told                = true;
                        uint32_t       pkt[8] = {};
                        const uint64_t ring = sl.q->ring_bytes(), at = rp % ring;
                        const size_t   first = std::min<uint64_t>(sizeof(pkt), ring - at);
                        const bool     ok =
                            read((const char *) sl.q->ring() + at, pkt, first, side) &&
                            (first == sizeof(pkt) ||
                             read(sl.q->ring(), (char *) pkt + first, sizeof(pkt) - first, side));
                        std::fprintf(
                            stderr,
                            "[primus_turbo zero watchdog] GPU %d, %s queue %zu (SDMA engine %d): "
                            "no progress for %d s, rptr %llu, wptr %llu; at rptr: %s\n",
                            device_, l->owner.c_str(), k, sl.engine, seconds,
                            (unsigned long long) rp, (unsigned long long) wp,
                            ok ? describe(pkt, side).c_str() : "(ring unreadable)");
                    }
            }
        } catch (const std::exception &err) {
            std::fprintf(stderr, "[primus_turbo zero watchdog] stopped: %s\n", err.what());
        }
    }

    const int                          device_;
    const uint32_t                     node_;
    const int                          engines_, per_engine_, budget_;
    std::mutex                         mu_, shared_mu_;
    std::vector<std::unique_ptr<Lane>> lanes_;
    std::string                        lanes_spec_;
    std::map<std::pair<std::string, std::vector<int>>, std::weak_ptr<Lease>> shared_;
    std::vector<Slot>                                                        slots_;
    std::vector<Lease *>                                                     live_;
    std::vector<int>                users_; // leased queues per engine
    static inline std::atomic<bool> created_{false};
};

inline Lease::~Lease() {
    if (!slots_.empty())
        registry_.give_back(*this);
}

// Posting order for code shared with gfx950, whose pools carry no stream.
inline void order(Lease &l, hipStream_t stream) {
    l.order(stream);
}
inline void order(QueuePool &, hipStream_t) {}

// Two leases one launch posts on: their queues are active together.
inline void check_together(const Lease &a, const Lease &b) {
    const size_t n = a.queues.size() + b.queues.size();
    PRIMUS_TURBO_CHECK(&a.lane != &b.lane || n <= (size_t) a.lane.size, a.owner, " and ", b.owner,
                       ": ", n, " queues in one launch exceed lane ", a.lane.name, " (",
                       a.lane.size, " queues)");
}
inline void check_together(const QueuePool &, const QueuePool &) {}

} // namespace primus_turbo::sdma
