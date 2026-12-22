// tests/nc_test_util.hpp - synthetic data for the tests
#pragma once
#include "../include/nc_common.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t u32() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t) (s >> 16);
    }
    float uniform() { return (u32() & 0xffffff) / 16777216.0f; }
    float normal() {
        float a = 0;
        for (int i = 0; i < 4; ++i) a += uniform();
        return (a - 2.0f) * 1.7320508f;
    }
};

// a synthetic expert in GGUF layout: random codes, E8M0 scales near 2^-6 .. 2^-4 (weights ~ 0.01 .. 0.2)
inline void fill_mx_expert(Rng& r, uint8_t* w) {
    for (size_t i = 0; i < nc::kExpertBytes; ++i) w[i] = (uint8_t) r.u32();
    for (size_t b = 0; b < nc::kExpertBytes / nc::kMxBlockBytes; ++b) w[b * nc::kMxBlockBytes] = (uint8_t) (120 + r.u32() % 4);
}

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
