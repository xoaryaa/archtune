// ============================================================
// Reference model for dm_cache_tb.sv, called through DPI.
//
// It is cpu_model/cache_sim.hpp itself, with ways = 1, so the RTL is
// checked against the same model that produced the miss counts in the
// README. For every access the testbench asks it: hit, miss, or miss
// that writes a dirty line back first.
//
// An 8-way cache of the same size runs on the side, only to report
// how many of the direct-mapped misses associativity would remove.
// ============================================================

#include <cstdint>
#include <memory>

#include "../../cpu_model/cache_sim.hpp"

namespace {

std::unique_ptr<Cache> dm, assoc;
CacheConfig dm_cfg, assoc_cfg;

}  // namespace

extern "C" void ref_reset(int sets, int words) {
    const std::uint64_t line = 4 * static_cast<std::uint64_t>(words);
    dm_cfg = {sets * line, 1, line};
    assoc_cfg = {sets * line, 8, line};
    dm = std::make_unique<Cache>(dm_cfg);
    assoc = std::make_unique<Cache>(assoc_cfg);
}

// 0 = hit, 1 = miss, 2 = miss that writes back a dirty line first.
extern "C" int ref_access(int addr, int write) {
    const std::uint64_t a = static_cast<std::uint32_t>(addr);
    const std::uint64_t wb = dm->stats().writebacks;
    assoc->access(a, write != 0);
    if (dm->access(a, write != 0) == Cache::Result::hit) return 0;
    return dm->stats().writebacks > wb ? 2 : 1;
}

// 0 misses, 1 of which conflict, 2 write-backs; 3 and 4 the same as
// 0 and 2 for the 8-way cache.
extern "C" long long ref_stat(int which) {
    const CacheStats& s = which < 3 ? dm->stats() : assoc->stats();
    switch (which) {
        case 0: case 3: return static_cast<long long>(s.misses());
        case 1: return static_cast<long long>(s.conflict);
        default: return static_cast<long long>(s.writebacks);
    }
}
