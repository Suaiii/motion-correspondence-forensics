#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

struct DSU {
    std::vector<uint32_t> parent, size;
    explicit DSU(size_t n) : parent(n), size(n, 1) {
        std::iota(parent.begin(), parent.end(), 0);
    }
    uint32_t find(uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void join(uint32_t a, uint32_t b) {
        a = find(a); b = find(b);
        if (a == b) return;
        if (size[a] < size[b]) std::swap(a, b);
        parent[b] = a;
        size[a] += size[b];
    }
};

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    std::ifstream input(argv[1]);
    std::ofstream output(argv[2]);
    if (!input || !output) return 3;
    size_t n;
    input >> n;
    std::vector<std::array<uint64_t, 10>> hashes(n);
    for (auto &row : hashes) for (auto &v : row) input >> std::hex >> v >> std::dec;
    DSU dsu(n);

    // Identical native eight-frame RGB hash sequences.
    std::unordered_map<std::string, uint32_t> exact;
    std::string line;
    std::getline(input, line);
    for (uint32_t i = 0; i < n; ++i) {
        std::getline(input, line);
        auto it = exact.find(line);
        if (it == exact.end()) exact.emplace(line, i);
        else dsu.join(i, it->second);
    }
    size_t exact_groups = exact.size();
    exact.clear();
    exact.rehash(0);

    // One of seven disjoint bands must be untouched when two 64-bit hashes
    // differ in at most six bits. This is a complete candidate index for the
    // specified Hamming threshold, not an approximate-nearest-neighbour guess.
    constexpr std::array<unsigned, 7> starts{0,10,19,28,37,46,55};
    constexpr std::array<unsigned, 7> widths{10,9,9,9,9,9,9};
    std::unordered_map<uint64_t, uint16_t> matched_slots;
    uint64_t comparisons = 0, qualifying_frame_pairs = 0;
    for (unsigned region = 0; region < 2; ++region) {
        for (unsigned slot = 0; slot < 5; ++slot) {
            uint16_t bit = static_cast<uint16_t>(1u << (region * 5 + slot));
            for (unsigned band = 0; band < 7; ++band) {
                const uint64_t mask = (uint64_t(1) << widths[band]) - 1;
                std::array<std::vector<uint32_t>, 1024> buckets;
                const unsigned field = slot * 2 + region;
                for (uint32_t i = 0; i < n; ++i) {
                    const unsigned key = (hashes[i][field] >> starts[band]) & mask;
                    buckets[key].push_back(i);
                }
                for (const auto &bucket : buckets) {
                    if (bucket.size() > 12000) {
                        std::cerr << "STOP_BROAD_BUCKET region=" << region
                                  << " slot=" << slot << " band=" << band
                                  << " n=" << bucket.size() << "\n";
                        return 10;
                    }
                    for (size_t a = 0; a < bucket.size(); ++a) {
                        uint32_t i = bucket[a];
                        for (size_t b = a + 1; b < bucket.size(); ++b) {
                            uint32_t j = bucket[b];
                            uint64_t key = (uint64_t(i) << 32) | j;
                            auto found = matched_slots.find(key);
                            if (found != matched_slots.end() && (found->second & bit)) continue;
                            ++comparisons;
                            if (__builtin_popcountll(hashes[i][field] ^ hashes[j][field]) > 6)
                                continue;
                            ++qualifying_frame_pairs;
                            uint16_t &slots = matched_slots[key];
                            if (slots & bit) continue;
                            slots |= bit;
                            uint16_t region_mask = region == 0 ? 0x001f : 0x03e0;
                            if (__builtin_popcount(static_cast<unsigned>(slots & region_mask)) == 3)
                                dsu.join(i, j);
                        }
                    }
                }
            }
        }
    }
    output << n << "\n";
    for (uint32_t i = 0; i < n; ++i) output << dsu.find(i) << "\n";
    std::cerr << "n=" << n << " exact_sequence_groups=" << exact_groups
              << " pair_slot_checks=" << comparisons
              << " qualifying_frame_pairs=" << qualifying_frame_pairs
              << " candidate_pairs=" << matched_slots.size() << "\n";
    return 0;
}
