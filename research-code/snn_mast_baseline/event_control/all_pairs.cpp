// Independent exhaustive recheck of all five time points in two image regions.
// Input: ten hexadecimal DCT fingerprints plus one eight-frame sequence ID per row.
#include <array>
#include <cstdint>
#include <iostream>
#include <unordered_map>
#include <vector>
#include <string>

using FrameSet = std::array<std::uint64_t,10>;

static bool near(const FrameSet &a, const FrameSet &b) {
    for (int region=0; region<2; ++region) {
        int yes=0, no=0;
        for (int t=region; t<10; t+=2) {
            if (__builtin_popcountll(a[t]^b[t]) <= 6) {
                if (++yes >= 3) return true;
            } else if (++no >= 3) break;
        }
    }
    return false;
}

int main() {
    std::size_t n;
    if (!(std::cin>>n) || n>28044) return 1;
    std::vector<FrameSet> rows(n);
    std::vector<unsigned char> excluded(n,0);
    std::unordered_map<std::string,std::size_t> first;
    std::cin>>std::hex;
    for (std::size_t i=0; i<n; ++i) {
        for (auto &x : rows[i]) if (!(std::cin>>x)) return 2;
        std::string key;
        if (!(std::cin>>key)) return 3;
        auto entry=first.emplace(key,i);
        if (!entry.second) excluded[i]=excluded[entry.first->second]=1;
    }
    for (std::size_t i=1; i<n; ++i)
        for (std::size_t j=0; j<i; ++j)
            if (near(rows[i],rows[j])) excluded[i]=excluded[j]=1;
    for (std::size_t i=0; i<n; ++i) if (excluded[i]) std::cout<<i<<"\n";
}
