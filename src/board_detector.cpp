#include "board_detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

namespace chess_vision {
namespace {

struct RGBf {
    float r = 0, g = 0, b = 0;
};

inline float color_dist(const RGBf& a, const RGBf& b) {
    float dr = a.r - b.r;
    float dg = a.g - b.g;
    float db = a.b - b.b;
    return std::sqrt(dr * dr + dg * dg + db * db);
}

inline RGBf sample_rgb(const uint8_t* rgb, int w, int h, int x, int y) {
    x = std::clamp(x, 0, w - 1);
    y = std::clamp(y, 0, h - 1);
    const uint8_t* p = rgb + (static_cast<size_t>(y) * w + x) * 3;
    return {static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2])};
}

// Fast area-average downscale to max_dim keeping aspect ratio.
std::vector<uint8_t> downscale_rgb(
    const uint8_t* src, int sw, int sh, int max_dim, int& dw, int& dh, float& scale) {
    int m = std::max(sw, sh);
    if (m <= max_dim) {
        dw = sw;
        dh = sh;
        scale = 1.0f;
        return std::vector<uint8_t>(src, src + static_cast<size_t>(sw) * sh * 3);
    }
    scale = static_cast<float>(max_dim) / static_cast<float>(m);
    dw = std::max(16, static_cast<int>(std::round(sw * scale)));
    dh = std::max(16, static_cast<int>(std::round(sh * scale)));
    std::vector<uint8_t> dst(static_cast<size_t>(dw) * dh * 3);
    for (int y = 0; y < dh; ++y) {
        int sy0 = static_cast<int>(std::floor(y / scale));
        int sy1 = std::min(sh, static_cast<int>(std::ceil((y + 1) / scale)));
        if (sy1 <= sy0) sy1 = std::min(sh, sy0 + 1);
        for (int x = 0; x < dw; ++x) {
            int sx0 = static_cast<int>(std::floor(x / scale));
            int sx1 = std::min(sw, static_cast<int>(std::ceil((x + 1) / scale)));
            if (sx1 <= sx0) sx1 = std::min(sw, sx0 + 1);
            float r = 0, g = 0, b = 0;
            int cnt = 0;
            for (int sy = sy0; sy < sy1; ++sy) {
                for (int sx = sx0; sx < sx1; ++sx) {
                    const uint8_t* p = src + (static_cast<size_t>(sy) * sw + sx) * 3;
                    r += p[0];
                    g += p[1];
                    b += p[2];
                    ++cnt;
                }
            }
            uint8_t* q = dst.data() + (static_cast<size_t>(y) * dw + x) * 3;
            q[0] = static_cast<uint8_t>(r / cnt);
            q[1] = static_cast<uint8_t>(g / cnt);
            q[2] = static_cast<uint8_t>(b / cnt);
        }
    }
    return dst;
}

// Compute robust median RGB of a list of samples (handles pieces / coordinates / highlights).
RGBf median_rgb(std::vector<RGBf>& samples) {
    if (samples.empty()) return {};
    size_t mid = samples.size() / 2;
    std::vector<float> rs, gs, bs;
    rs.reserve(samples.size());
    gs.reserve(samples.size());
    bs.reserve(samples.size());
    for (const auto& s : samples) {
        rs.push_back(s.r);
        gs.push_back(s.g);
        bs.push_back(s.b);
    }
    std::nth_element(rs.begin(), rs.begin() + mid, rs.end());
    std::nth_element(gs.begin(), gs.begin() + mid, gs.end());
    std::nth_element(bs.begin(), bs.begin() + mid, bs.end());
    return {rs[mid], gs[mid], bs[mid]};
}

// Scores a candidate chessboard rectangle by:
// 1. Corner-color checkerboard alternation (pieces sit in the middle, corners show square color!)
// 2. Internal 7x7 grid edge alignment (sharp color transitions on square boundaries)
// Returns ~[0..1] (higher is better).
float score_candidate(
    const uint8_t* rgb,
    int w,
    int h,
    float x0,
    float y0,
    float bw,
    float bh,
    float* out_checker_consistency = nullptr) {
    if (bw < 64 || bh < 64) return 0.0f;
    if (x0 < -4 || y0 < -4 || x0 + bw > w + 4 || y0 + bh > h + 4) return 0.0f;

    float cw = bw / 8.0f;
    float ch = bh / 8.0f;

    // 1. Corner colors of each of the 64 squares (parity 0 vs parity 1)
    std::vector<RGBf> parity[2];
    parity[0].reserve(32);
    parity[1].reserve(32);

    // 4 small corner probes per square (offset 14% inside, away from borders and piece center)
    const float fx[4] = {0.14f, 0.86f, 0.14f, 0.86f};
    const float fy[4] = {0.14f, 0.14f, 0.86f, 0.86f};

    std::vector<RGBf> cell_colors[2];
    cell_colors[0].reserve(32);
    cell_colors[1].reserve(32);

    std::vector<RGBf> corner_samples;
    corner_samples.reserve(4);
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            corner_samples.clear();
            for (int k = 0; k < 4; ++k) {
                int px = static_cast<int>(std::round(x0 + (c + fx[k]) * cw));
                int py = static_cast<int>(std::round(y0 + (r + fy[k]) * ch));
                corner_samples.push_back(sample_rgb(rgb, w, h, px, py));
            }
            // Also include side mid-top left/right? Only corners are safest with large pieces.
            RGBf cell_med = median_rgb(corner_samples);
            cell_colors[(r + c) & 1].push_back(cell_med);
        }
    }

    RGBf mean0 = median_rgb(cell_colors[0]);
    RGBf mean1 = median_rgb(cell_colors[1]);
    float sep = color_dist(mean0, mean1);
    if (sep < 16.0f) return 0.0f; // not alternating colors

    // Fraction of squares whose corner color matches their parity better than the opposite parity
    // AND is reasonably close to their parity mean (allows move highlights / coords on a few squares).
    int good_cells = 0;
    float tight_sum = 0.0f;
    for (int p = 0; p < 2; ++p) {
        const RGBf& same = (p == 0) ? mean0 : mean1;
        const RGBf& opp = (p == 0) ? mean1 : mean0;
        for (const auto& col : cell_colors[p]) {
            float d_same = color_dist(col, same);
            float d_opp = color_dist(col, opp);
            if (d_same < d_opp * 0.78f && d_same < sep * 0.65f) {
                ++good_cells;
                tight_sum += std::max(0.0f, 1.0f - d_same / std::max(1.0f, sep));
            }
        }
    }
    float consistency = static_cast<float>(good_cells) / 64.0f;
    float tightness = (good_cells > 0) ? (tight_sum / 64.0f) : 0.0f;
    if (out_checker_consistency) *out_checker_consistency = consistency;
    if (consistency < 0.65f) return 0.0f;

    // 2. Color contrast across the 7 internal vertical & 7 internal horizontal boundaries
    // Sample pairs just across each internal boundary at 4 points inside each adjacent square pair
    // (at 0.16 and 0.84 along the edge to avoid piece silhouettes crossing the middle of edges).
    float edge_match = 0.0f;
    int edge_tests = 0;
    const float along[2] = {0.16f, 0.84f};
    int delta = std::max(1, static_cast<int>(std::round(std::min(cw, ch) * 0.06f)));

    // Vertical internal boundaries k = 1..7
    for (int k = 1; k < 8; ++k) {
        int bx = static_cast<int>(std::round(x0 + k * cw));
        for (int r = 0; r < 8; ++r) {
            for (float a : along) {
                int py = static_cast<int>(std::round(y0 + (r + a) * ch));
                RGBf left = sample_rgb(rgb, w, h, bx - delta, py);
                RGBf right = sample_rgb(rgb, w, h, bx + delta, py);
                float d = color_dist(left, right);
                float err_exp =
                    std::min(
                        color_dist(left, (r + k - 1) & 1 ? mean1 : mean0) +
                            color_dist(right, (r + k) & 1 ? mean1 : mean0),
                        sep * 2.0f) /
                    (sep * 2.0f);
                edge_match += std::clamp(d / (sep * 0.9f), 0.0f, 1.0f) * (1.0f - 0.5f * err_exp);
                ++edge_tests;
            }
        }
    }
    // Horizontal internal boundaries k = 1..7
    for (int k = 1; k < 8; ++k) {
        int by = static_cast<int>(std::round(y0 + k * ch));
        for (int c = 0; c < 8; ++c) {
            for (float a : along) {
                int px = static_cast<int>(std::round(x0 + (c + a) * cw));
                RGBf top = sample_rgb(rgb, w, h, px, by - delta);
                RGBf bot = sample_rgb(rgb, w, h, px, by + delta);
                float d = color_dist(top, bot);
                float err_exp =
                    std::min(
                        color_dist(top, (k - 1 + c) & 1 ? mean1 : mean0) +
                            color_dist(bot, (k + c) & 1 ? mean1 : mean0),
                        sep * 2.0f) /
                    (sep * 2.0f);
                edge_match += std::clamp(d / (sep * 0.9f), 0.0f, 1.0f) * (1.0f - 0.5f * err_exp);
                ++edge_tests;
            }
        }
    }
    float edge_score = (edge_tests > 0) ? (edge_match / edge_tests) : 0.0f;

    // 3. Outer border transition bonus: colors just OUTSIDE the board should NOT continue the checkerboard.
    float outer_bonus = 0.0f;
    int outer_tests = 0;
    int od = std::max(2, static_cast<int>(std::round(std::min(cw, ch) * 0.14f)));
    for (int i = 0; i < 8; ++i) {
        // top edge
        if (y0 - od >= 0) {
            int px = static_cast<int>(std::round(x0 + (i + 0.18f) * cw));
            RGBf inside = sample_rgb(rgb, w, h, px, static_cast<int>(y0 + od));
            RGBf outside = sample_rgb(rgb, w, h, px, static_cast<int>(y0 - od));
            const RGBf& opp = (i & 1) ? mean0 : mean1;
            if (color_dist(outside, opp) > sep * 0.45f) outer_bonus += 1.0f;
            (void)inside;
            ++outer_tests;
        } else {
            outer_bonus += 0.85f;
            ++outer_tests;
        }
        // bottom edge
        if (y0 + bh + od < h) {
            int px = static_cast<int>(std::round(x0 + (i + 0.18f) * cw));
            RGBf outside = sample_rgb(rgb, w, h, px, static_cast<int>(y0 + bh + od));
            const RGBf& opp = ((7 + i) & 1) ? mean0 : mean1;
            if (color_dist(outside, opp) > sep * 0.45f) outer_bonus += 1.0f;
            ++outer_tests;
        } else {
            outer_bonus += 0.85f;
            ++outer_tests;
        }
        // left edge
        if (x0 - od >= 0) {
            int py = static_cast<int>(std::round(y0 + (i + 0.18f) * ch));
            RGBf outside = sample_rgb(rgb, w, h, static_cast<int>(x0 - od), py);
            const RGBf& opp = (i & 1) ? mean0 : mean1;
            if (color_dist(outside, opp) > sep * 0.45f) outer_bonus += 1.0f;
            ++outer_tests;
        } else {
            outer_bonus += 0.85f;
            ++outer_tests;
        }
        // right edge
        if (x0 + bw + od < w) {
            int py = static_cast<int>(std::round(y0 + (i + 0.18f) * ch));
            RGBf outside = sample_rgb(rgb, w, h, static_cast<int>(x0 + bw + od), py);
            const RGBf& opp = ((i + 7) & 1) ? mean0 : mean1;
            if (color_dist(outside, opp) > sep * 0.45f) outer_bonus += 1.0f;
            ++outer_tests;
        } else {
            outer_bonus += 0.85f;
            ++outer_tests;
        }
    }
    float outer_score = (outer_tests > 0) ? (outer_bonus / outer_tests) : 0.8f;

    // Check edge rows and columns individually: every outer row/col must itself match the checkerboard
    // (prevents 1-cell shift into flat UI background where 7x8=56/64 interior cells still match!).
    int border_bad = 0;
    auto check_cell_ok = [&](int r, int c) -> bool {
        corner_samples.clear();
        for (int k = 0; k < 4; ++k) {
            int px = static_cast<int>(std::round(x0 + (c + fx[k]) * cw));
            int py = static_cast<int>(std::round(y0 + (r + fy[k]) * ch));
            corner_samples.push_back(sample_rgb(rgb, w, h, px, py));
        }
        RGBf col = median_rgb(corner_samples);
        const RGBf& same = ((r + c) & 1) ? mean1 : mean0;
        const RGBf& opp = ((r + c) & 1) ? mean0 : mean1;
        float d_same = color_dist(col, same);
        float d_opp = color_dist(col, opp);
        return (d_same < d_opp * 0.78f && d_same < sep * 0.65f);
    };
    for (int i = 0; i < 8; ++i) {
        if (!check_cell_ok(0, i)) ++border_bad;
        if (!check_cell_ok(7, i)) ++border_bad;
        if (!check_cell_ok(i, 0)) ++border_bad;
        if (!check_cell_ok(i, 7)) ++border_bad;
    }
    float border_pen = (border_bad > 4) ? std::max(0.4f, 1.0f - (border_bad - 4) * 0.06f) : 1.0f;

    float sep_factor = std::clamp(sep / 50.0f, 0.3f, 1.0f);
    return (0.42f * consistency + 0.23f * tightness + 0.25f * edge_score + 0.10f * outer_score) *
           sep_factor * border_pen;
}

// Compute 1D gradient energy along rows/cols to find strong straight grid lines quickly.
void compute_edge_profiles(
    const uint8_t* rgb, int w, int h, std::vector<float>& grad_x, std::vector<float>& grad_y) {
    grad_x.assign(w, 0.0f);
    grad_y.assign(h, 0.0f);
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = rgb + static_cast<size_t>(y) * w * 3;
        for (int x = 1; x < w - 1; ++x) {
            int dr = std::abs(int(row[(x + 1) * 3 + 0]) - int(row[(x - 1) * 3 + 0]));
            int dg = std::abs(int(row[(x + 1) * 3 + 1]) - int(row[(x - 1) * 3 + 1]));
            int db = std::abs(int(row[(x + 1) * 3 + 2]) - int(row[(x - 1) * 3 + 2]));
            int d = dr + dg + db;
            if (d > 28) grad_x[x] += static_cast<float>(std::min(d, 200));
        }
    }
    for (int y = 1; y < h - 1; ++y) {
        const uint8_t* prev = rgb + static_cast<size_t>(y - 1) * w * 3;
        const uint8_t* next = rgb + static_cast<size_t>(y + 1) * w * 3;
        for (int x = 0; x < w; ++x) {
            int dr = std::abs(int(next[x * 3 + 0]) - int(prev[x * 3 + 0]));
            int dg = std::abs(int(next[x * 3 + 1]) - int(prev[x * 3 + 1]));
            int db = std::abs(int(next[x * 3 + 2]) - int(prev[x * 3 + 2]));
            int d = dr + dg + db;
            if (d > 28) grad_y[y] += static_cast<float>(std::min(d, 200));
        }
    }
}

// Evaluate a single pixel's alternating sign score to snap grid boundaries to exact sharp transitions.
float refine_boundary_axis(
    const uint8_t* rgb, int w, int h, float x0, float y0, float bw, float bh, bool is_x, float span) {
    float best_pos = is_x ? x0 : y0;
    float best_score = score_candidate(rgb, w, h, x0, y0, bw, bh);
    int steps = 12;
    for (int i = -steps; i <= steps; ++i) {
        float off = (static_cast<float>(i) / steps) * span;
        float tx = is_x ? (x0 + off) : x0;
        float ty = is_x ? y0 : (y0 + off);
        float s = score_candidate(rgb, w, h, tx, ty, bw, bh);
        if (s > best_score) {
            best_score = s;
            best_pos = is_x ? tx : ty;
        }
    }
    return best_pos;
}

float refine_size(
    const uint8_t* rgb, int w, int h, float x0, float y0, float bw, float bh, float span) {
    float best_bw = bw;
    float best_score = score_candidate(rgb, w, h, x0, y0, bw, bh);
    float aspect = bh / bw;
    int steps = 12;
    for (int i = -steps; i <= steps; ++i) {
        float d = (static_cast<float>(i) / steps) * span;
        float nbw = bw + d;
        float nbh = nbw * aspect;
        float s = score_candidate(rgb, w, h, x0 - d * 0.5f, y0 - (nbh - bh) * 0.5f, nbw, nbh);
        if (s > best_score) {
            best_score = s;
            best_bw = nbw;
        }
    }
    return best_bw;
}

} // namespace

BoardRect detect_chessboard_rgb(const uint8_t* rgb, int width, int height) {
    BoardRect result;
    if (!rgb || width < 64 || height < 64) return result;

    // 1. Downscale for fast global search
    int dw = 0, dh = 0;
    float scale = 1.0f;
    std::vector<uint8_t> small = downscale_rgb(rgb, width, height, 360, dw, dh, scale);

    // 2. Fast-path check: image is already nearly a square chessboard
    float best_score = 0.0f;
    float best_x = 0.0f, best_y = 0.0f, best_bw = 0.0f, best_bh = 0.0f;

    float min_dim = static_cast<float>(std::min(dw, dh));
    float aspect = static_cast<float>(dw) / static_cast<float>(dh);

    if (aspect >= 0.78f && aspect <= 1.28f) {
        // Test full-image and slightly inset centered squares (handles thin border / UI bar / coords strip)
        for (float frac : {1.00f, 0.96f, 0.92f, 0.88f, 0.84f}) {
            float s = min_dim * frac;
            float cx_off[] = {0.0f, (dw - s) * 0.5f, (dw - s)};
            float cy_off[] = {0.0f, (dh - s) * 0.5f, (dh - s)};
            for (float ox : cx_off) {
                for (float oy : cy_off) {
                    if (ox < 0 || oy < 0 || ox + s > dw || oy + s > dh) continue;
                    float sc = score_candidate(small.data(), dw, dh, ox, oy, s, s);
                    if (sc > best_score) {
                        best_score = sc;
                        best_x = ox;
                        best_y = oy;
                        best_bw = s;
                        best_bh = s;
                    }
                }
            }
        }
        // Also test exact full stretch (slightly non-square cropped boards)
        float sc_full = score_candidate(small.data(), dw, dh, 0, 0, float(dw), float(dh));
        if (sc_full > best_score) {
            best_score = sc_full;
            best_x = 0;
            best_y = 0;
            best_bw = float(dw);
            best_bh = float(dh);
        }
    }

    // 3. General screenshot search using 1D periodic gradient combs + checkerboard scoring
    if (best_score < 0.72f) {
        std::vector<float> gx, gy;
        compute_edge_profiles(small.data(), dw, dh, gx, gy);

        auto comb_score = [](const std::vector<float>& g, float start, float size) -> float {
            float cell = size / 8.0f;
            float sum = 0.0f;
            int n = static_cast<int>(g.size());
            // Weight the 7 internal grid lines strongly + outer 2 moderately
            for (int k = 0; k <= 8; ++k) {
                int p = static_cast<int>(std::round(start + k * cell));
                if (p < 0 || p >= n) continue;
                float peak = g[p];
                if (p > 0) peak = std::max(peak, g[p - 1]);
                if (p + 1 < n) peak = std::max(peak, g[p + 1]);
                float w = (k == 0 || k == 8) ? 0.5f : 1.0f;
                sum += w * peak;
            }
            return sum;
        };

        struct Cand1D {
            float start;
            float score;
        };

        int min_board = std::max(80, static_cast<int>(min_dim * 0.25f));
        int max_board = static_cast<int>(min_dim * 1.00f);

        for (int s = max_board; s >= min_board; s -= std::max(6, s / 18)) {
            int step = std::max(3, s / 36);
            std::vector<Cand1D> top_x, top_y;

            for (int x = 0; x + s <= dw; x += step) {
                top_x.push_back({static_cast<float>(x), comb_score(gx, float(x), float(s))});
            }
            for (int y = 0; y + s <= dh; y += step) {
                top_y.push_back({static_cast<float>(y), comb_score(gy, float(y), float(s))});
            }

            auto cmp = [](const Cand1D& a, const Cand1D& b) { return a.score > b.score; };
            size_t kx = std::min<size_t>(6, top_x.size());
            size_t ky = std::min<size_t>(6, top_y.size());
            std::partial_sort(top_x.begin(), top_x.begin() + kx, top_x.end(), cmp);
            std::partial_sort(top_y.begin(), top_y.begin() + ky, top_y.end(), cmp);

            for (size_t i = 0; i < kx; ++i) {
                for (size_t j = 0; j < ky; ++j) {
                    float sc = score_candidate(
                        small.data(), dw, dh, top_x[i].start, top_y[j].start, float(s), float(s));
                    if (sc > best_score) {
                        best_score = sc;
                        best_x = top_x[i].start;
                        best_y = top_y[j].start;
                        best_bw = float(s);
                        best_bh = float(s);
                    }
                }
            }
        }
    }

    if (best_score < 0.35f) {
        return result;
    }

    // Map back to original resolution and check +/-1 cell shifts first (prevents off-by-1 grid lock)
    float fx = best_x / scale;
    float fy = best_y / scale;
    float fbw = best_bw / scale;
    float fbh = best_bh / scale;

    {
        float cw = fbw / 8.0f;
        float ch = fbh / 8.0f;
        float sx = fx, sy = fy;
        float s0 = score_candidate(rgb, width, height, fx, fy, fbw, fbh);
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue;
                float tx = fx + dc * cw;
                float ty = fy + dr * ch;
                float sc = score_candidate(rgb, width, height, tx, ty, fbw, fbh);
                if (sc > s0) {
                    s0 = sc;
                    sx = tx;
                    sy = ty;
                }
            }
        }
        fx = sx;
        fy = sy;
    }

    // Refine position and size on full-resolution image (2 passes)
    for (int pass = 0; pass < 2; ++pass) {
        float cell = std::min(fbw, fbh) / 8.0f;
        float pos_span = (pass == 0) ? cell * 0.6f : cell * 0.12f;
        float size_span = (pass == 0) ? cell * 1.0f : cell * 0.20f;

        float nsize = refine_size(rgb, width, height, fx, fy, fbw, fbh, size_span);
        float d = nsize - fbw;
        fx -= d * 0.5f;
        fy -= d * 0.5f;
        fbw = nsize;
        fbh = nsize * (fbh / (nsize - d));

        fx = refine_boundary_axis(rgb, width, height, fx, fy, fbw, fbh, true, pos_span);
        fy = refine_boundary_axis(rgb, width, height, fx, fy, fbw, fbh, false, pos_span);
    }

    // Also allow slight independent width/height adjustment (e.g. stretched screenshots)
    float cell_w = fbw / 8.0f;
    float cell_h = fbh / 8.0f;
    float s_best = score_candidate(rgb, width, height, fx, fy, fbw, fbh);
    for (float dw_adj : {-cell_w * 0.25f, -cell_w * 0.12f, 0.0f, cell_w * 0.12f, cell_w * 0.25f}) {
        float nbw = fbw + dw_adj;
        float sc = score_candidate(rgb, width, height, fx - dw_adj * 0.5f, fy, nbw, fbh);
        if (sc > s_best) {
            s_best = sc;
            fx -= dw_adj * 0.5f;
            fbw = nbw;
        }
    }
    for (float dh_adj : {-cell_h * 0.25f, -cell_h * 0.12f, 0.0f, cell_h * 0.12f, cell_h * 0.25f}) {
        float nbh = fbh + dh_adj;
        float sc = score_candidate(rgb, width, height, fx, fy - dh_adj * 0.5f, fbw, nbh);
        if (sc > s_best) {
            s_best = sc;
            fy -= dh_adj * 0.5f;
            fbh = nbh;
        }
    }

    // Clamp cleanly inside image
    fx = std::clamp(fx, 0.0f, float(width - 1));
    fy = std::clamp(fy, 0.0f, float(height - 1));
    fbw = std::clamp(fbw, 1.0f, float(width) - fx);
    fbh = std::clamp(fbh, 1.0f, float(height) - fy);

    result.x = fx;
    result.y = fy;
    result.width = fbw;
    result.height = fbh;
    result.score = s_best;
    result.found = (s_best >= 0.40f);
    return result;
}

void crop_square_rgb(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    const BoardRect& board,
    int row,
    int col,
    int out_size,
    uint8_t* out_rgb) {
    float cw = board.width / 8.0f;
    float ch = board.height / 8.0f;
    float sx0 = board.x + col * cw;
    float sy0 = board.y + row * ch;

    for (int y = 0; y < out_size; ++y) {
        float v0 = sy0 + (static_cast<float>(y) / out_size) * ch;
        float v1 = sy0 + (static_cast<float>(y + 1) / out_size) * ch;
        int iy0 = std::clamp(static_cast<int>(std::floor(v0)), 0, src_h - 1);
        int iy1 = std::clamp(static_cast<int>(std::ceil(v1)), iy0 + 1, src_h);
        for (int x = 0; x < out_size; ++x) {
            float u0 = sx0 + (static_cast<float>(x) / out_size) * cw;
            float u1 = sx0 + (static_cast<float>(x + 1) / out_size) * cw;
            int ix0 = std::clamp(static_cast<int>(std::floor(u0)), 0, src_w - 1);
            int ix1 = std::clamp(static_cast<int>(std::ceil(u1)), ix0 + 1, src_w);

            // Fast exact area average when cell >= out_size, otherwise bilinear
            if (cw >= out_size * 0.9f && ch >= out_size * 0.9f) {
                float r = 0, g = 0, b = 0;
                int cnt = 0;
                for (int sy = iy0; sy < iy1; ++sy) {
                    const uint8_t* p = src_rgb + (static_cast<size_t>(sy) * src_w + ix0) * 3;
                    for (int sx = ix0; sx < ix1; ++sx, p += 3) {
                        r += p[0];
                        g += p[1];
                        b += p[2];
                        ++cnt;
                    }
                }
                uint8_t* q = out_rgb + (static_cast<size_t>(y) * out_size + x) * 3;
                q[0] = static_cast<uint8_t>(r / cnt);
                q[1] = static_cast<uint8_t>(g / cnt);
                q[2] = static_cast<uint8_t>(b / cnt);
            } else {
                float su = sx0 + (static_cast<float>(x) + 0.5f) / out_size * cw - 0.5f;
                float sv = sy0 + (static_cast<float>(y) + 0.5f) / out_size * ch - 0.5f;
                int x_a = std::clamp(static_cast<int>(std::floor(su)), 0, src_w - 1);
                int y_a = std::clamp(static_cast<int>(std::floor(sv)), 0, src_h - 1);
                int x_b = std::min(x_a + 1, src_w - 1);
                int y_b = std::min(y_a + 1, src_h - 1);
                float fx = std::clamp(su - x_a, 0.0f, 1.0f);
                float fy = std::clamp(sv - y_a, 0.0f, 1.0f);
                const uint8_t* p00 = src_rgb + (static_cast<size_t>(y_a) * src_w + x_a) * 3;
                const uint8_t* p10 = src_rgb + (static_cast<size_t>(y_a) * src_w + x_b) * 3;
                const uint8_t* p01 = src_rgb + (static_cast<size_t>(y_b) * src_w + x_a) * 3;
                const uint8_t* p11 = src_rgb + (static_cast<size_t>(y_b) * src_w + x_b) * 3;
                uint8_t* q = out_rgb + (static_cast<size_t>(y) * out_size + x) * 3;
                for (int c = 0; c < 3; ++c) {
                    float top = p00[c] * (1.0f - fx) + p10[c] * fx;
                    float bot = p01[c] * (1.0f - fx) + p11[c] * fx;
                    q[c] = static_cast<uint8_t>(std::clamp(top * (1.0f - fy) + bot * fy, 0.0f, 255.0f));
                }
            }
        }
    }
}

} // namespace chess_vision
