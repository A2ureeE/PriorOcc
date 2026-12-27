// One-ring extension of motion observations, with a deterministic winner.
#include <array>
#include <cmath>
#include <cstdint>

extern "C" int halo(const int64_t *site, const double *rate, const uint16_t *packet,
                    int n, int64_t *destination, int64_t *donor) {
    constexpr int side = 200, count = side * side;
    if (n < 0 || n > count) return -1;
    std::array<int, count> best;
    best.fill(-1);
    for (int j = 0; j < n; ++j) {
        if (site[j] < 0 || site[j] >= count || (j && site[j] <= site[j-1])
            || !std::isfinite(rate[j]) || rate[j] < 0.0 || rate[j] > 1.0) return -1;
        best[site[j]] = j;
    }
    for (int j = 0; j < n; ++j) {
        if (rate[j] == 0.0) continue;
        const int x = site[j] / side, y = site[j] % side;
        for (int a = x - 1; a <= x + 1; ++a) {
            if (a < 0 || a >= side) continue;
            for (int b = y - 1; b <= y + 1; ++b) {
                if (b < 0 || b >= side) continue;
                const int k = a * side + b, prev = best[k];
                if ((packet[k * 25] & 0x7fff) != 0 || (prev >= 0 && site[prev] == k)) continue;
                if (prev < 0 || rate[j] > rate[prev]) best[k] = j;
            }
        }
    }
    int size = 0;
    for (int k = 0; k < count; ++k) {
        if (best[k] < 0) continue;
        destination[size] = k;
        donor[size++] = best[k];
    }
    return size;
}
