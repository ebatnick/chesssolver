#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace chess_vision {

// Class indices:
// 0: empty
// 1..6:  wP, wN, wB, wR, wQ, wK
// 7..12: bP, bN, bB, bR, bQ, bK
enum class PieceClass : int {
    Empty = 0,
    WP = 1, WN = 2, WB = 3, WR = 4, WQ = 5, WK = 6,
    BP = 7, BN = 8, BB = 9, BR = 10, BQ = 11, BK = 12
};

inline char piece_class_to_fen(PieceClass c) {
    static const char* lut = ".PNBRQKpnbrqk";
    int idx = static_cast<int>(c);
    return (idx >= 0 && idx < 13) ? lut[idx] : '.';
}

struct Prediction {
    PieceClass cls = PieceClass::Empty;
    float confidence = 0.0f;
    std::array<float, 13> probs{};
};

class PieceClassifier {
public:
    bool load_from_file(const std::string& path);
    bool load_from_memory(const uint8_t* data, size_t size);
    bool is_loaded() const { return loaded_; }
    int input_size() const { return img_size_; }

    // Input: img_size x img_size RGB uint8 image (row-major, HWC, stride = img_size * 3).
    Prediction predict_rgb(const uint8_t* rgb) const;

private:
    bool loaded_ = false;
    int img_size_ = 48;
    int num_classes_ = 13;

    // Fused Conv2d + Bias weights (NCHW layout: out_c, in_c, 3, 3)
    std::vector<float> c1_w_, c1_b_; // 32, 3, 3, 3
    std::vector<float> c2_w_, c2_b_; // 64, 32, 3, 3
    std::vector<float> c3_w_, c3_b_; // 96, 64, 3, 3
    std::vector<float> c4_w_, c4_b_; // 128, 96, 3, 3
    std::vector<float> fc1_w_, fc1_b_; // 96, 256
    std::vector<float> fc2_w_, fc2_b_; // 13, 96
};

// Build FEN piece placement string (rows 0..7 top-to-bottom).
// If flip is true, reverses both rows and columns (for black-at-bottom boards).
std::string grid_to_fen_placement(const std::array<PieceClass, 64>& grid, bool flip = false);

} // namespace chess_vision
