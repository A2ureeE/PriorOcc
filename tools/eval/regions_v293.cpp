// Single-frame helpers for 200 x 200 columns. No persistent scene state.
// The Python boundary checks the length and dtype of every input/output.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <vector>
#ifdef __F16C__
#include <immintrin.h>
#endif

namespace {
constexpr int W = 200;
constexpr int N = W * W;
static_assert(sizeof(float) == 4, "Need IEEE binary32");

inline float positive_half(uint16_t h) {
    // All observations are nonnegative. Subnormals use the binary16 unit.
    if (h < 1024) return float(h) * 0x1p-24f;
    const uint32_t m = (uint32_t(h) << 13) + (112u << 23);
    float result;
    std::memcpy(&result, &m, sizeof(result));
    return result;
}

inline int32_t word(float x) {
    int32_t k;
    std::memcpy(&k, &x, 4);
    return k;
}
}  // namespace

// A single pass gathers active sites and the original eight probability
// planes. A flood fill then visits only those sites, in row-major order.
// The final stable counting sort gives the order of 8 separate label calls.
extern "C" int segments(const uint16_t *in, float *image, int32_t *owner,
                        int32_t *indices, int32_t *codes, int32_t *active) noexcept {
    try {
        int m = 0;
        for (int p = 0; p < N; ++p) {
            const auto *src = in + 25*p;
            if (src[0] > 0x4800) return -1;
            const float k = positive_half(src[0]);
            if (k != int(k)) return -1;
            owner[p] = -1 - int(k);
            if (k != 0) indices[m++] = p;
#ifdef __F16C__
            auto w = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src+1));
            _mm256_storeu_ps(image + 8*p, _mm256_cvtph_ps(w));
#else
            for (int i=0; i<8; ++i) image[8*p+i] = positive_half(src[1+i]);
#endif
        }
        *active = m;
        std::vector<int> work(m), label;
        std::array<int, 8> counts{};
        for (int a=0; a<m; ++a) {
            int src = indices[a], code = owner[src];
            if (code >= 0) continue;
            const int group = int(label.size()), type = -2 - code;
            if (type < 0 || type >= 8) return -2;
            label.push_back(type);
            counts[type]++;
            int first=0, last=0;
            owner[src] = group;
            work[last++] = src;
            while (first < last) {
                const int p = work[first++];
                const int x = p/W, y = p%W;
                for (int i=std::max(0,x-1); i<=std::min(W-1,x+1); ++i) {
                    for (int j=std::max(0,y-1); j<=std::min(W-1,y+1); ++j) {
                        const int v = i*W+j;
                        if (owner[v] == code) {
                            owner[v] = group;
                            work[last++] = v;
                        }
                    }
                }
            }
        }
        std::array<int,8> pos{};
        for (int i=1; i<8; ++i) pos[i] = pos[i-1] + counts[i-1];
        for (int j=0; j<int(label.size()); ++j) {
            const int type = label[j];
            const int id = pos[type]++;
            codes[id] = type;
            work[j] = id;
        }
        for (int a=0; a<m; ++a) owner[indices[a]] = work[owner[indices[a]]];
        return int(label.size());
    } catch (...) { return -3; }
}

// Output is an array of four-word records. First, one record per affected
// (horizon, destination): site, first edge, departing fraction, last edge.
// Then one record per arrival: source, bilinear weight, fraction, next edge.
// Linked lists retain the input summation order. There is no fan-in cap.
extern "C" int scatter_plan(const int64_t *site, const double *offset,
                            const double *motion, const double *rate,
                            int n, int past, int32_t *words, int capacity,
                            int32_t *edge_count) noexcept {
    try {
        if (n < 0 || n > N || (past!=0 && past!=1)) return -1;
        const int steps = 4+past;
        const int limit = std::min(N,5*n)*steps;
        if (capacity < limit+4*n*steps) return -2;
        *edge_count = 0;
        if (!n) return 0;
        for (int i=0; i<n; ++i) {
            if (site[i]<0 || site[i]>=N || (i && site[i]<=site[i-1]) ||
                !(rate[i]>0 && rate[i]<=1)) return -3;
            for (int d=0; d<2; ++d) {
                if (!std::isfinite(motion[2*i+d]) || !std::isfinite(offset[2*i+d])
                    || (!past && offset[2*i+d]!=0)) return -4;
            }
        }
        std::vector<int> remap(N,-1);
        int rows=0, edges=0;
        auto *links = words+4*limit;
        for (int k=0; k<steps; ++k) {
            const int start = rows;
            auto address = [&](int p) -> int32_t* {
                int &ix = remap[p];
                if (ix<start) {
                    ix = rows++;
                    int32_t *h = words + ix*4;
                    h[0] = k*N+p; h[1] = -1; h[2] = 0; h[3] = -1;
                }
                return words+ix*4;
            };
            for (int i=0; i<n; ++i) {
                const int p = int(site[i]);
                const int32_t fraction = word(float(rate[i]));
                address(p)[2] = fraction;
                const double a = p/W + offset[2*i]/.4 + (k+1-past)*(motion[2*i]*1.25);
                const double b = p%W + offset[2*i+1]/.4 + (k+1-past)*(motion[2*i+1]*1.25);
                if (!(a>-1. && a<W && b>-1. && b<W)) continue;
                const int x = int(std::floor(a)), y = int(std::floor(b));
                for (int u=x; u<=x+1; ++u) for (int v=y; v<=y+1; ++v) {
                    const double alpha = (1.-std::abs(a-u))*(1.-std::abs(b-v));
                    if (u<0 || u>=W || v<0 || v>=W || alpha<=0.) continue;
                    int32_t *h = address(u*W+v);
                    int32_t *r = links+4*edges;
                    r[0]=p; r[1]=word(float(alpha)); r[2]=fraction; r[3]=-1;
                    if (h[1]<0) h[1]=edges;
                    else links[4*h[3]+3]=edges;
                    h[3] = edges++;
                }
            }
        }
        std::memmove(words+4*rows,links,4*edges*sizeof(int32_t));
        *edge_count = edges;
        return rows;
    } catch (...) { return -5; }
}
