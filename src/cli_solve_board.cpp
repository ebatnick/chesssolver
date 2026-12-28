#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "board_detector.hpp"
#include "piece_classifier.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("Usage: %s <model_weights.bin> <image_path> [--flip]\n", argv[0]);
        return 1;
    }
    const char* model_path = argv[1];
    const char* image_path = argv[2];
    bool flip = (argc >= 4 && std::strcmp(argv[3], "--flip") == 0);

    chess_vision::PieceClassifier clf;
    if (!clf.load_from_file(model_path)) {
        std::printf("ERROR: failed to load model from %s\n", model_path);
        return 1;
    }

    int w = 0, h = 0, ch = 0;
    uint8_t* img = stbi_load(image_path, &w, &h, &ch, 3);
    if (!img) {
        std::printf("ERROR: failed to load image %s\n", image_path);
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto rect = chess_vision::detect_chessboard_rgb(img, w, h);
    auto t1 = std::chrono::steady_clock::now();

    if (!rect.found) {
        std::printf("No chessboard found (score=%.3f)\n", rect.score);
        stbi_image_free(img);
        return 2;
    }

    const int S = clf.input_size();
    std::vector<uint8_t> tile(static_cast<size_t>(S) * S * 3);
    std::array<chess_vision::PieceClass, 64> grid{};
    float min_conf = 1.0f;
    float sum_conf = 0.0f;
    int min_r = 0, min_c = 0;

    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            chess_vision::crop_square_rgb(img, w, h, rect, r, c, S, tile.data());
            auto pred = clf.predict_rgb(tile.data());
            grid[r * 8 + c] = pred.cls;
            sum_conf += pred.confidence;
            if (pred.confidence < min_conf) {
                min_conf = pred.confidence;
                min_r = r;
                min_c = c;
            }
        }
    }
    auto t2 = std::chrono::steady_clock::now();

    double det_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double cls_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    std::printf("Board: (x=%.1f, y=%.1f, w=%.1f, h=%.1f) score=%.3f\n",
                rect.x, rect.y, rect.width, rect.height, rect.score);
    std::printf("Timing: detect=%.1f ms | classify(64)=%.1f ms | total=%.1f ms\n",
                det_ms, cls_ms, det_ms + cls_ms);
    std::printf("Confidence: mean=%.2f%% | min=%.2f%% (at row=%d col=%d)\n\n",
                (sum_conf / 64.0f) * 100.0f, min_conf * 100.0f, min_r, min_c);

    for (int r = 0; r < 8; ++r) {
        std::printf("%d  ", flip ? (r + 1) : (8 - r));
        for (int c = 0; c < 8; ++c) {
            int rr = flip ? (7 - r) : r;
            int cc = flip ? (7 - c) : c;
            std::printf("%c ", chess_vision::piece_class_to_fen(grid[rr * 8 + cc]));
        }
        std::printf("\n");
    }
    std::printf("   a b c d e f g h\n\n");
    std::string fen = chess_vision::grid_to_fen_placement(grid, flip);
    std::printf("FEN: %s w KQkq - 0 1\n", fen.c_str());

    stbi_image_free(img);
    return 0;
}
