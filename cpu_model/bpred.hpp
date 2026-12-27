#pragma once

#include <cstdint>
#include <vector>


// ============================================================
// Branch direction predictors, to see whether the tiled matmul's
// loop branches cost anything and which tile sizes they favour.
//
//   Bimodal  one 2-bit counter per branch (Smith, 1981). Learns a
//            branch's usual direction, so a loop exit always
//            mispredicts.
//
//   Gshare   2-bit counters indexed by PC xor the last h outcomes
//            of all branches (McFarling, 1993). It can predict a
//            loop exit if the history is long enough to still see
//            the previous exit.
//
//   Tage     a bimodal base plus four tagged tables with history
//            lengths 5, 12, 27 and 64 (Seznec and Michaud, 2006).
//            The longest table whose tag matches gives the
//            prediction, unless that entry is new and still weak.
//            After a mispredict, an entry is allocated in a longer
//            table, so only the branches that need a long history
//            use one.
//
// Each step(pc, taken) predicts, updates, and returns true on a
// mispredict. Counters start weakly not-taken.
//
// Not modelled: time, so no penalty in cycles, no BTB or target
// prediction, no speculative history update (outcomes are known at
// once), and TAGE without the loop predictor and statistical
// corrector of the later designs. Real TAGE learns whether to trust
// a new entry with a counter; this one never does.
// Gshare and TAGE are both 8 KB here, bimodal is 1 KB.
// ============================================================

inline std::uint64_t pc_hash(std::uint64_t pc) {
    return (pc * 0x9E3779B97F4A7C15ull) >> 32;
}

inline void train2(std::uint8_t& c, bool taken) {
    if (taken && c < 3) c++;
    if (!taken && c > 0) c--;
}


class Bimodal {
public:
    explicit Bimodal(unsigned log_entries = 12)
        : mask_((1u << log_entries) - 1), ctr_(1u << log_entries, 1) {}

    bool step(std::uint64_t pc, bool taken) {
        std::uint8_t& c = ctr_[pc_hash(pc) & mask_];
        const bool pred = c >= 2;
        train2(c, taken);
        return pred != taken;
    }

    std::uint64_t storage_bits() const { return 2 * ctr_.size(); }

private:
    std::uint64_t mask_;
    std::vector<std::uint8_t> ctr_;
};


class Gshare {
public:
    // history_bits <= log_entries, so distinct histories of one
    // branch never share a counter.
    explicit Gshare(unsigned log_entries = 15, unsigned history_bits = 15)
        : mask_((1u << log_entries) - 1), hmask_((1ull << history_bits) - 1),
          ctr_(1u << log_entries, 1) {}

    bool step(std::uint64_t pc, bool taken) {
        std::uint8_t& c = ctr_[(pc_hash(pc) ^ (hist_ & hmask_)) & mask_];
        const bool pred = c >= 2;
        train2(c, taken);
        hist_ = (hist_ << 1) | taken;
        return pred != taken;
    }

    std::uint64_t storage_bits() const { return 2 * ctr_.size(); }

private:
    std::uint64_t mask_, hmask_;
    std::uint64_t hist_ = 0;
    std::vector<std::uint8_t> ctr_;
};


class Tage {
public:
    static constexpr int tables = 4;
    static constexpr unsigned log_base = 12, log_entries = 10, tag_bits = 9;
    static constexpr unsigned hist_len[tables] = {5, 12, 27, 64};

    Tage() : base_(1u << log_base, 1) {
        for (auto& t : t_) t.assign(1u << log_entries, Entry{});
    }

    bool step(std::uint64_t pc, bool taken) {
        const std::uint64_t h = pc_hash(pc);
        std::uint64_t idx[tables];
        std::uint16_t tag[tables];
        int provider = -1, alt = -1;
        for (int t = 0; t < tables; t++) {
            idx[t] = (h ^ fold(hist_len[t], log_entries)) & ((1u << log_entries) - 1);
            tag[t] = std::uint16_t(((h >> log_entries) ^ fold(hist_len[t], tag_bits) ^
                                    (fold(hist_len[t], tag_bits - 1) << 1)) &
                                   ((1u << tag_bits) - 1));
            if (t_[t][idx[t]].tag == tag[t]) {
                alt = provider;
                provider = t;
            }
        }

        std::uint8_t& b = base_[h & ((1u << log_base) - 1)];
        const bool base_pred = b >= 2;
        const bool alt_pred = alt >= 0 ? t_[alt][idx[alt]].ctr >= 0 : base_pred;

        // A provider that is weak and not yet useful is usually an entry
        // just allocated for a history that can't tell this branch's
        // outcomes apart. Trust the shorter prediction instead, or such
        // an entry flips on every outcome and is always wrong.
        bool pred = base_pred;
        if (provider >= 0) {
            const Entry& e = t_[provider][idx[provider]];
            const bool weak_new = (e.ctr == 0 || e.ctr == -1) && e.u == 0;
            pred = weak_new ? alt_pred : e.ctr >= 0;
        }
        const bool provider_pred = provider >= 0 ? t_[provider][idx[provider]].ctr >= 0 : base_pred;

        // Train the provider. Its useful bit goes up when it was right
        // and the next shorter prediction would have been wrong.
        if (provider >= 0) {
            Entry& e = t_[provider][idx[provider]];
            if (taken && e.ctr < 3) e.ctr++;
            if (!taken && e.ctr > -4) e.ctr--;
            if (provider_pred != alt_pred) {
                if (provider_pred == taken && e.u < 3) e.u++;
                if (provider_pred != taken && e.u > 0) e.u--;
            }
        } else {
            train2(b, taken);
        }

        // On a mispredict, give the branch an entry with a longer history:
        // the first longer table whose entry isn't marked useful. If all
        // are, age them so one can be taken next time.
        if (pred != taken && provider < tables - 1) {
            bool done = false;
            for (int t = provider + 1; t < tables && !done; t++) {
                Entry& e = t_[t][idx[t]];
                if (e.u == 0) {
                    e = Entry{std::int8_t(taken ? 0 : -1), tag[t], 0};
                    done = true;
                }
            }
            if (!done) {
                for (int t = provider + 1; t < tables; t++) {
                    if (t_[t][idx[t]].u > 0) t_[t][idx[t]].u--;
                }
            }
        }

        // Halve every useful counter now and then, so entries that were
        // useful long ago can be replaced.
        if (++tick_ % (1u << 18) == 0) {
            for (auto& t : t_)
                for (Entry& e : t) e.u >>= 1;
        }

        hist_ = (hist_ << 1) | taken;
        return pred != taken;
    }

    std::uint64_t storage_bits() const {
        return 2 * base_.size() + tables * (1u << log_entries) * (3 + 2 + tag_bits);
    }

private:
    struct Entry {
        std::int8_t ctr = 0;           // 3-bit signed, >= 0 means taken
        std::uint16_t tag = 0xFFFF;    // never matches a 9-bit tag
        std::uint8_t u = 0;            // 2-bit useful counter
    };

    // The last `len` outcomes, xor-folded down to `bits` bits.
    std::uint64_t fold(unsigned len, unsigned bits) const {
        std::uint64_t x = len < 64 ? hist_ & ((1ull << len) - 1) : hist_;
        std::uint64_t r = 0;
        while (x) {
            r ^= x & ((1ull << bits) - 1);
            x >>= bits;
        }
        return r;
    }

    std::vector<std::uint8_t> base_;
    std::vector<Entry> t_[tables];
    std::uint64_t hist_ = 0;
    std::uint64_t tick_ = 0;
};
