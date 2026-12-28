#include "piece_classifier.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace chess_vision {
namespace {

bool read_bytes(const uint8_t*& ptr, const uint8_t* end, void* dst, size_t n) {
    if (static_cast<size_t>(end - ptr) < n) return false;
    std::memcpy(dst, ptr, n);
    ptr += n;
    return true;
}

bool read_vec(const uint8_t*& ptr, const uint8_t* end, std::vector<float>& v, size_t count) {
    size_t bytes = count * sizeof(float);
    if (static_cast<size_t>(end - ptr) < bytes) return false;
    v.resize(count);
    std::memcpy(v.data(), ptr, bytes);
    ptr += bytes;
    return true;
}

// Conv2d 3x3 stride=1 pad=1 + Bias + ReLU (CHW layout)
void conv3x3_relu(
    const float* in,
    int in_c,
    int h,
    int w,
    const float* weight,
    const float* bias,
    int out_c,
    float* out) {
    const int hw = h * w;
    for (int oc = 0; oc < out_c; ++oc) {
        float* oplane = out + oc * hw;
        const float b = bias[oc];
        for (int i = 0; i < hw; ++i) oplane[i] = b;

        const float* w_oc = weight + oc * in_c * 9;
        for (int ic = 0; ic < in_c; ++ic) {
            const float* iplane = in + ic * hw;
            const float* wk = w_oc + ic * 9;
            for (int y = 0; y < h; ++y) {
                float* orow = oplane + y * w;
                for (int ky = -1; ky <= 1; ++ky) {
                    int iy = y + ky;
                    if (iy < 0 || iy >= h) continue;
                    const float* irow = iplane + iy * w;
                    const float* wrow = wk + (ky + 1) * 3;
                    const float w0 = wrow[0];
                    const float w1 = wrow[1];
                    const float w2 = wrow[2];
                    for (int x = 0; x < w; ++x) {
                        float acc = w1 * irow[x];
                        if (x > 0) acc += w0 * irow[x - 1];
                        if (x + 1 < w) acc += w2 * irow[x + 1];
                        orow[x] += acc;
                    }
                }
            }
        }
        for (int i = 0; i < hw; ++i) {
            if (oplane[i] < 0.0f) oplane[i] = 0.0f;
        }
    }
}

void maxpool2x2(const float* in, int c, int h, int w, float* out) {
    const int oh = h / 2;
    const int ow = w / 2;
    for (int ch = 0; ch < c; ++ch) {
        const float* ip = in + ch * h * w;
        float* op = out + ch * oh * ow;
        for (int y = 0; y < oh; ++y) {
            const float* r0 = ip + (y * 2) * w;
            const float* r1 = r0 + w;
            float* orow = op + y * ow;
            for (int x = 0; x < ow; ++x) {
                int x2 = x * 2;
                float m0 = std::max(r0[x2], r0[x2 + 1]);
                float m1 = std::max(r1[x2], r1[x2 + 1]);
                orow[x] = std::max(m0, m1);
            }
        }
    }
}

void linear_layer(
    const float* in, int in_dim, const float* w, const float* b, int out_dim, float* out, bool relu) {
    for (int o = 0; o < out_dim; ++o) {
        const float* wr = w + o * in_dim;
        float sum = b[o];
        for (int i = 0; i < in_dim; ++i) sum += wr[i] * in[i];
        out[o] = (relu && sum < 0.0f) ? 0.0f : sum;
    }
}

} // namespace

bool PieceClassifier::load_from_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamsize sz = ifs.tellg();
    if (sz <= 16) return false;
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return false;
    return load_from_memory(buf.data(), buf.size());
}

bool PieceClassifier::load_from_memory(const uint8_t* data, size_t size) {
    loaded_ = false;
    if (!data || size < 16) return false;
    const uint8_t* ptr = data;
    const uint8_t* end = data + size;

    char magic[4];
    uint32_t version = 0, img_sz = 0, n_cls = 0;
    if (!read_bytes(ptr, end, magic, 4)) return false;
    if (std::memcmp(magic, "CHSS", 4) != 0) return false;
    if (!read_bytes(ptr, end, &version, 4) ||
        !read_bytes(ptr, end, &img_sz, 4) ||
        !read_bytes(ptr, end, &n_cls, 4)) {
        return false;
    }
    if (version != 1 || img_sz != 48 || n_cls != 13) return false;

    img_size_ = static_cast<int>(img_sz);
    num_classes_ = static_cast<int>(n_cls);

    bool ok =
        read_vec(ptr, end, c1_w_, 32 * 3 * 3 * 3) &&
        read_vec(ptr, end, c1_b_, 32) &&
        read_vec(ptr, end, c2_w_, 64 * 32 * 3 * 3) &&
        read_vec(ptr, end, c2_b_, 64) &&
        read_vec(ptr, end, c3_w_, 96 * 64 * 3 * 3) &&
        read_vec(ptr, end, c3_b_, 96) &&
        read_vec(ptr, end, c4_w_, 128 * 96 * 3 * 3) &&
        read_vec(ptr, end, c4_b_, 128) &&
        read_vec(ptr, end, fc1_w_, 96 * 256) &&
        read_vec(ptr, end, fc1_b_, 96) &&
        read_vec(ptr, end, fc2_w_, 13 * 96) &&
        read_vec(ptr, end, fc2_b_, 13);

    loaded_ = ok;
    return ok;
}

Prediction PieceClassifier::predict_rgb(const uint8_t* rgb) const {
    Prediction pred;
    if (!loaded_ || !rgb) return pred;

    const int S = img_size_; // 48
    const int hw = S * S;

    // Fast geometric sanity check: if the inner 56%x56% center of the square is completely flat
    // (no piece silhouette, only uniform square color — e.g. empty square with corner coordinate a-h/1-8),
    // it is guaranteed Empty. This eliminates corner-label false positives on rank 1 / file a.
    {
        const int m0 = static_cast<int>(S * 0.22f);
        const int m1 = static_cast<int>(S * 0.78f);
        float mr = 0, mg = 0, mb = 0;
        int cnt = 0;
        for (int y = m0; y < m1; ++y) {
            for (int x = m0; x < m1; ++x) {
                const uint8_t* p = rgb + (y * S + x) * 3;
                mr += p[0];
                mg += p[1];
                mb += p[2];
                ++cnt;
            }
        }
        mr /= cnt;
        mg /= cnt;
        mb /= cnt;
        int outliers = 0;
        for (int y = m0; y < m1; ++y) {
            for (int x = m0; x < m1; ++x) {
                const uint8_t* p = rgb + (y * S + x) * 3;
                float dr = p[0] - mr;
                float dg = p[1] - mg;
                float db = p[2] - mb;
                if (dr * dr + dg * dg + db * db > 22.0f * 22.0f) {
                    ++outliers;
                }
            }
        }
        // Less than 1.5% contrasting pixels in the entire center box => empty square!
        if (outliers < cnt * 0.015f) {
            pred.probs.fill(0.0f);
            pred.probs[0] = 0.999f;
            pred.cls = PieceClass::Empty;
            pred.confidence = 0.999f;
            return pred;
        }
    }

    std::vector<float> x0(3 * hw);
    for (int i = 0; i < hw; ++i) {
        x0[0 * hw + i] = (rgb[i * 3 + 0] / 255.0f - 0.5f) * 2.0f;
        x0[1 * hw + i] = (rgb[i * 3 + 1] / 255.0f - 0.5f) * 2.0f;
        x0[2 * hw + i] = (rgb[i * 3 + 2] / 255.0f - 0.5f) * 2.0f;
    }

    // Conv1 (3->32, 48x48) + Pool (24x24)
    std::vector<float> b1(32 * 48 * 48);
    conv3x3_relu(x0.data(), 3, 48, 48, c1_w_.data(), c1_b_.data(), 32, b1.data());
    std::vector<float> p1(32 * 24 * 24);
    maxpool2x2(b1.data(), 32, 48, 48, p1.data());

    // Conv2 (32->64, 24x24) + Pool (12x12)
    std::vector<float> b2(64 * 24 * 24);
    conv3x3_relu(p1.data(), 32, 24, 24, c2_w_.data(), c2_b_.data(), 64, b2.data());
    std::vector<float> p2(64 * 12 * 12);
    maxpool2x2(b2.data(), 64, 24, 24, p2.data());

    // Conv3 (64->96, 12x12) + Pool (6x6)
    std::vector<float> b3(96 * 12 * 12);
    conv3x3_relu(p2.data(), 64, 12, 12, c3_w_.data(), c3_b_.data(), 96, b3.data());
    std::vector<float> p3(96 * 6 * 6);
    maxpool2x2(b3.data(), 96, 12, 12, p3.data());

    // Conv4 (96->128, 6x6)
    std::vector<float> b4(128 * 6 * 6);
    conv3x3_relu(p3.data(), 96, 6, 6, c4_w_.data(), c4_b_.data(), 128, b4.data());

    // GlobalAvgPool + GlobalMaxPool => 256
    float feat[256];
    for (int ch = 0; ch < 128; ++ch) {
        const float* plane = b4.data() + ch * 36;
        float sum = 0.0f;
        float mx = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < 36; ++i) {
            sum += plane[i];
            if (plane[i] > mx) mx = plane[i];
        }
        feat[ch] = sum / 36.0f;
        feat[128 + ch] = mx;
    }

    float h1[96];
    linear_layer(feat, 256, fc1_w_.data(), fc1_b_.data(), 96, h1, true);
    float logits[13];
    linear_layer(h1, 96, fc2_w_.data(), fc2_b_.data(), 13, logits, false);

    // Softmax
    float max_l = logits[0];
    for (int i = 1; i < 13; ++i) max_l = std::max(max_l, logits[i]);
    float sum_e = 0.0f;
    for (int i = 0; i < 13; ++i) {
        pred.probs[i] = std::exp(logits[i] - max_l);
        sum_e += pred.probs[i];
    }
    int best = 0;
    for (int i = 0; i < 13; ++i) {
        pred.probs[i] /= sum_e;
        if (pred.probs[i] > pred.probs[best]) best = i;
    }
    pred.cls = static_cast<PieceClass>(best);
    pred.confidence = pred.probs[best];
    return pred;
}

std::string grid_to_fen_placement(const std::array<PieceClass, 64>& grid, bool flip) {
    std::ostringstream oss;
    for (int r = 0; r < 8; ++r) {
        int rr = flip ? (7 - r) : r;
        int empty = 0;
        for (int c = 0; c < 8; ++c) {
            int cc = flip ? (7 - c) : c;
            PieceClass pc = grid[rr * 8 + cc];
            if (pc == PieceClass::Empty) {
                ++empty;
            } else {
                if (empty > 0) {
                    oss << empty;
                    empty = 0;
                }
                oss << piece_class_to_fen(pc);
            }
        }
        if (empty > 0) oss << empty;
        if (r < 7) oss << '/';
    }
    return oss.str();
}

} // namespace chess_vision
