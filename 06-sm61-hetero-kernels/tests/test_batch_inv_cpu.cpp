// tests/test_batch_inv_cpu.cpp - round 11: batch invariance of the CPU expert lane (AVX2 MXFP4,
// slot mode): every token's 10 slot outputs computed alone (T = 1) == inside windows of T = 2..4 at every position,
// with experts shared across the window's tokens (one item = several tokens).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../include/nc_cpu_kernels.hpp"
#include "nc_test_util.hpp"

using namespace nc;

int main() {
    Rng g(5);
    const int ne = 14, N = 7;
    std::vector<uint8_t> pool((size_t) ne * kExpertBytes);
    for (int e = 0; e < ne; ++e) fill_mx_expert(g, pool.data() + (size_t) e * kExpertBytes);
    std::vector<int> ids((size_t) N * 10);
    for (int t = 0; t < N; ++t) {
        int used = 0;
        while (used < 10) {
            const int e = (int) (g.u32() % ne);
            bool dup = false;
            for (int k = 0; k < used; ++k) dup |= ids[t * 10 + k] == e;
            if (!dup) ids[t * 10 + used++] = e;
        }
    }
    std::vector<float> lat((size_t) N * kLatent);
    for (auto& v : lat) v = g.normal();
    auto run = [&](int s, int T) {   // -> slots [T][10][768]
        std::vector<float> Y((size_t) T * 10 * kLatent, 0.0f);
        std::vector<uint8_t> cov((size_t) T * 10, 0);
        std::vector<nc_mx_item> items;
        std::vector<int> item_of(ne, -1);
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < 10; ++k) {
                const int e = ids[(s + t) * 10 + k];
                if (item_of[e] < 0) {
                    item_of[e] = (int) items.size();
                    nc_mx_item it{};
                    it.w1 = pool.data() + (size_t) e * kExpertBytes;
                    it.w2 = it.w1 + kW1Bytes;
                    it.x = lat.data() + (size_t) s * kLatent;
                    it.yslots = Y.data();
                    it.cov = cov.data();
                    items.push_back(it);
                }
                nc_mx_item& it = items[item_of[e]];
                it.mask |= 1u << t;
                it.slot[t] = (uint8_t) k;
                it.weight[t] = 1.0f;
            }
        std::vector<uint8_t> scr(nc_cpu_mx_scratch_bytes((int) items.size()) + 64);
        void* sp = (void*) (((uintptr_t) scr.data() + 63) & ~(uintptr_t) 63);
        nc_cpu_mx_ctx c{};
        nc_cpu_mx_begin(&c, items.data(), (int) items.size(), T, sp);
        nc_cpu_mx_run(&c, 4);
        return Y;
    };
    std::vector<std::vector<float>> ref(N);
    for (int i = 0; i < N; ++i) ref[i] = run(i, 1);
    int bad = 0, cmp = 0;
    for (int T = 2; T <= 4; ++T)
        for (int s = 0; s + T <= N; ++s) {
            const auto Y = run(s, T);
            for (int t = 0; t < T; ++t, ++cmp)
                if (std::memcmp(Y.data() + (size_t) t * 10 * kLatent, ref[s + t].data(), (size_t) 10 * kLatent * 4)) ++bad;
        }
    std::printf("CPU expert lane (AVX2 MXFP4, slot mode): %s (%d window positions vs alone)\n", bad ? "NOT INVARIANT" : "invariant", cmp);
    return bad != 0;
}
