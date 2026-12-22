// lanes/nc_cpu_lane.cpp - the persistent CPU expert lane (see nc_cpu_lane.hpp). Linux.
#include "lanes/nc_cpu_lane.hpp"

#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace nc;
using clk = std::chrono::steady_clock;

inline double us_since(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

void futex_wait(std::atomic<uint32_t>* a, uint32_t v) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(a), FUTEX_WAIT_PRIVATE, v, nullptr, nullptr, 0);
}
void futex_wake_all(std::atomic<uint32_t>* a) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(a), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
}

std::vector<int> parse_cpus(const char* s) {
    std::vector<int> out;
    if (!s || !*s) return out;
    std::string str(s);
    size_t i = 0;
    while (i < str.size()) {
        size_t j = str.find(',', i);
        if (j == std::string::npos) j = str.size();
        const std::string tok = str.substr(i, j - i);
        const size_t d = tok.find('-');
        if (d == std::string::npos) out.push_back(std::atoi(tok.c_str()));
        else
            for (int c = std::atoi(tok.substr(0, d).c_str()); c <= std::atoi(tok.substr(d + 1).c_str()); ++c) out.push_back(c);
        i = j + 1;
    }
    return out;
}

constexpr int kCombineTasks = 8;   // 96 rows each

}  // namespace

struct nc_cpu_lane {
    nc_cpu_lane_cfg cfg;
    std::vector<int> cpus;
    std::vector<std::thread> th;
    std::atomic<bool> quit{false};
    std::atomic<uint32_t> gen{0};         // published window generation (futex word for parked workers)
    std::atomic<uint32_t> completed{0};   // last completed generation (futex word for parked waiters)
    std::atomic<int> in_window{0};
    // the current window
    nc_lane_window win{};
    std::vector<nc_mx_item> items;
    std::vector<uint8_t> scratch_raw;
    uint8_t* scratch = nullptr;
    nc_cpu_mx_ctx ctx{};
    std::atomic<int> prep_claim{0}, prep_done{0};
    std::atomic<int> next[3], done[3];
    int ntask[3] = {0, 0, 0};
    // stats (written by the preparing / completing worker)
    clk::time_point t_submit, t_gate, t_prep, t_p1, t_p2, t_end;
    nc_cpu_lane_stats last{};

    void pin(int idx) {
        if (cpus.empty()) return;
        cpu_set_t set;
        CPU_ZERO(&set);
        if (cfg.pin_each) CPU_SET(cpus[idx % cpus.size()], &set);
        else
            for (int c : cpus) CPU_SET(c, &set);
        pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    }

    // spin for spin_us, then park on the futex word until it differs from `seen`
    template <class F>
    void spin_park(std::atomic<uint32_t>& word, uint32_t seen, F&& stop) {
        const auto t0 = clk::now();
        int k = 0;
        while (word.load(std::memory_order_acquire) == seen && !stop()) {
            _mm_pause();
            if (++k == 256) {
                k = 0;
                if (us_since(t0, clk::now()) > cfg.spin_us) {
                    while (word.load(std::memory_order_acquire) == seen && !stop()) futex_wait(&word, seen);
                    return;
                }
            }
        }
    }

    void prepare() {   // one worker: gate, items, quantization
        if (win.gate) {
            const auto gt0 = clk::now();
            int k = 0;
            while ((int32_t) (*win.gate - win.gate_value) < 0) {
                _mm_pause();
                if (++k > (1 << 16)) {
                    k = 0;
                    if (us_since(gt0, clk::now()) > 2000000.0) break;  // ~2 s timeout: never hang forever
                    sched_yield();
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        t_gate = clk::now();
        items.clear();
        std::memset(win.cov, 0, (size_t) win.T * kMoeTopK);
        for (int t = 0; t < win.T; ++t)
            for (int k = 0; k < kMoeTopK; ++k) {
                const int e = win.ids[t * kMoeTopK + k];
                if (e < 0 || e >= win.n_expert || !win.w1[e]) continue;
                nc_mx_item* f = nullptr;
                for (auto& m : items)
                    if (m.w1 == win.w1[e]) f = &m;
                if (!f) {
                    nc_mx_item m{};
                    m.w1 = win.w1[e];
                    m.w2 = win.w2[e];
                    m.x = win.x;
                    m.yslots = win.Y;
                    m.cov = win.cov;
                    items.push_back(m);
                    f = &items.back();
                }
                f->mask |= 1u << t;
                f->slot[t] = (uint8_t) k;
            }
        if ((int) items.size() > cfg.max_items) std::abort();
        nc_cpu_mx_begin(&ctx, items.data(), (int) items.size(), win.T, scratch);
        ctx.prefetch = cfg.prefetch;
        ntask[0] = nc_cpu_mx_tasks1(&ctx);
        ntask[1] = nc_cpu_mx_tasks2(&ctx);
        ntask[2] = items.empty() ? 0 : kCombineTasks;
        t_prep = clk::now();
    }

    void complete() {
        t_end = clk::now();
        last = {us_since(t_submit, t_gate), us_since(t_gate, t_prep), us_since(t_prep, t_p1), us_since(t_p1, t_p2),
                us_since(t_p2, t_end), us_since(t_submit, t_end), (int) items.size()};
        if (win.done) {
            std::atomic_thread_fence(std::memory_order_release);
            *win.done = win.done_value;
        }
        completed.store(gen.load(std::memory_order_relaxed), std::memory_order_release);
        futex_wake_all(&completed);
    }

    void run_window() {
        if (prep_claim.exchange(1, std::memory_order_acq_rel) == 0) {
            prepare();
            if (ntask[2] == 0) {   // nothing on the CPU this window
                t_p1 = t_p2 = clk::now();
                complete();
            }
            prep_done.store(1, std::memory_order_release);
        } else {
            while (!prep_done.load(std::memory_order_acquire)) _mm_pause();
        }
        for (int p = 0; p < 3; ++p) {
            for (int i; (i = next[p].fetch_add(1, std::memory_order_relaxed)) < ntask[p];) {
                if (p == 0) nc_cpu_mx_run1(&ctx, i);
                else if (p == 1) nc_cpu_mx_run2(&ctx, i);
                else nc_cpu_mx_combine(&ctx, i * (kLatent / kCombineTasks), (i + 1) * (kLatent / kCombineTasks));
                if (done[p].fetch_add(1, std::memory_order_acq_rel) + 1 == ntask[p]) {
                    if (p == 0) t_p1 = clk::now();
                    if (p == 1) t_p2 = clk::now();
                    if (p == 2) complete();
                }
            }
            while (done[p].load(std::memory_order_acquire) < ntask[p]) _mm_pause();
        }
    }

    void worker(int idx) {
        pin(idx);
        uint32_t seen = 0;
        while (true) {
            spin_park(gen, seen, [&] { return quit.load(std::memory_order_relaxed); });
            if (quit.load()) return;
            seen = gen.load(std::memory_order_acquire);
            in_window.fetch_add(1, std::memory_order_acq_rel);
            if (completed.load(std::memory_order_acquire) != seen) run_window();
            in_window.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
};

extern "C" {

nc_cpu_lane* nc_cpu_lane_create(const nc_cpu_lane_cfg* c) {
    auto* L = new nc_cpu_lane;
    L->cfg = c ? *c : nc_cpu_lane_cfg{};
    if (L->cfg.n_workers <= 0) L->cfg.n_workers = 9;
    if (!c || !c->cpus) L->cfg.cpus = "0-15";
    if (L->cfg.spin_us <= 0) L->cfg.spin_us = 2000;
    if (L->cfg.max_items < kMaxT * kMoeTopK) L->cfg.max_items = kMaxT * kMoeTopK;
    L->cpus = parse_cpus(L->cfg.cpus);
    L->cfg.cpus = nullptr;   // not kept
    L->scratch_raw.resize(nc_cpu_mx_scratch_bytes(L->cfg.max_items) + 64);
    L->scratch = (uint8_t*) (((uintptr_t) L->scratch_raw.data() + 63) & ~(uintptr_t) 63);
    std::memset(L->scratch_raw.data(), 0, L->scratch_raw.size());
    L->items.reserve(L->cfg.max_items);
    for (int i = 0; i < 3; ++i) {
        L->next[i] = 0;
        L->done[i] = 0;
    }
    for (int i = 0; i < L->cfg.n_workers; ++i) L->th.emplace_back([L, i] { L->worker(i); });
    return L;
}

void nc_cpu_lane_destroy(nc_cpu_lane* L) {
    if (!L) return;
    L->quit.store(true);
    L->gen.fetch_add(1);
    futex_wake_all(&L->gen);
    for (auto& t : L->th) t.join();
    delete L;
}

uint64_t nc_cpu_lane_submit(nc_cpu_lane* L, const nc_lane_window* w) {
    const uint32_t g = L->gen.load();
    nc_cpu_lane_wait(L, g);                                       // previous window complete
    while (L->in_window.load(std::memory_order_acquire) != 0) _mm_pause();   // every worker has left it
    L->win = *w;
    L->prep_claim.store(0);
    L->prep_done.store(0);
    for (int i = 0; i < 3; ++i) {
        L->next[i].store(0);
        L->done[i].store(0);
        L->ntask[i] = 0;
    }
    L->t_submit = clk::now();
    L->gen.store(g + 1, std::memory_order_release);
    futex_wake_all(&L->gen);
    return g + 1;
}

static inline bool ticket_reached(uint32_t completed, uint64_t ticket) {
    return (int32_t) (completed - (uint32_t) ticket) >= 0;
}

int nc_cpu_lane_done(nc_cpu_lane* L, uint64_t ticket) {
    return ticket_reached(L->completed.load(std::memory_order_acquire), ticket);
}

void nc_cpu_lane_wait(nc_cpu_lane* L, uint64_t ticket) {
    if (ticket_reached(L->completed.load(std::memory_order_acquire), ticket)) return;
    const auto t0 = clk::now();
    int k = 0;
    while (!ticket_reached(L->completed.load(std::memory_order_acquire), ticket)) {
        _mm_pause();
        if (++k == 256) {
            k = 0;
            if (us_since(t0, clk::now()) > L->cfg.spin_us) {
                uint32_t c;
                while (!ticket_reached((c = L->completed.load(std::memory_order_acquire)), ticket)) {
                    futex_wait(&L->completed, c);
                }
                return;
            }
        }
    }
}

void nc_cpu_lane_stats_last(nc_cpu_lane* L, nc_cpu_lane_stats* s) { *s = L->last; }
int nc_cpu_lane_workers(nc_cpu_lane* L) { return L->cfg.n_workers; }

}  // extern "C"
