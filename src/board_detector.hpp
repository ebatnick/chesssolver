#pragma once

#include <cstdint>

namespace chess_vision {

struct BoardRect {
    float x = 0.0f;      // top-left x in source image pixels
    float y = 0.0f;      // top-left y in source image pixels
    float width = 0.0f;  // board width in pixels
    float height = 0.0f; // board height in pixels
    float score = 0.0f;  // confidence score [0..1] (approx)
    bool found = false;
};

// Detects a 2D 8x8 chessboard in an RGB image (stride = width * 3).
// Works for arbitrary square colors (green, blue, brown, gray, wood, etc.)
// and handles both cropped boards and full screenshots with UI around them.
BoardRect detect_chessboard_rgb(const uint8_t* rgb, int width, int height);

// Extracts a single square (row 0..7 top-to-bottom, col 0..7 left-to-right)
// resized with bilinear/area sampling to out_size x out_size RGB (float [0,1] or uint8).
void crop_square_rgb(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    const BoardRect& board,
    int row,
    int col,
    int out_size,
    uint8_t* out_rgb);

} // namespace chess_vision
