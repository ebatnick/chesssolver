#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "board_detector.hpp"

#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("Usage: %s <image_path>\n", argv[0]);
        return 1;
    }
    int w = 0, h = 0, ch = 0;
    uint8_t* img = stbi_load(argv[1], &w, &h, &ch, 3);
    if (!img) {
        std::printf("Failed to load image: %s\n", argv[1]);
        return 1;
    }
    auto rect = chess_vision::detect_chessboard_rgb(img, w, h);
    std::printf(
        "Image: %dx%d | found=%d | score=%.3f | rect=(x=%.1f, y=%.1f, w=%.1f, h=%.1f) | cell=(%.2f x %.2f)\n",
        w, h, rect.found ? 1 : 0, rect.score,
        rect.x, rect.y, rect.width, rect.height,
        rect.width / 8.0f, rect.height / 8.0f);
    stbi_image_free(img);
    return rect.found ? 0 : 2;
}
