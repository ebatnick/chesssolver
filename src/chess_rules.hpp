#pragma once

#include "piece_classifier.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace chess_rules {

using chess_vision::PieceClass;

inline bool is_white(PieceClass p) {
    int v = static_cast<int>(p);
    return v >= 1 && v <= 6;
}

inline bool is_black(PieceClass p) {
    int v = static_cast<int>(p);
    return v >= 7 && v <= 12;
}

inline bool is_color(PieceClass p, bool white) {
    return white ? is_white(p) : is_black(p);
}

inline int piece_type(PieceClass p) {
    int v = static_cast<int>(p);
    if (v == 0) return 0; // empty
    return ((v - 1) % 6) + 1; // 1=P, 2=N, 3=B, 4=R, 5=Q, 6=K
}

inline int find_king(const std::array<PieceClass, 64>& g, bool white) {
    PieceClass target = white ? PieceClass::WK : PieceClass::BK;
    for (int i = 0; i < 64; ++i) {
        if (g[i] == target) return i;
    }
    return -1;
}

inline bool is_path_clear(const std::array<PieceClass, 64>& g, int r1, int c1, int r2, int c2) {
    int dr = (r2 > r1) ? 1 : (r2 < r1 ? -1 : 0);
    int dc = (c2 > c1) ? 1 : (c2 < c1 ? -1 : 0);
    int r = r1 + dr;
    int c = c1 + dc;
    while (r != r2 || c != c2) {
        if (g[r * 8 + c] != PieceClass::Empty) return false;
        r += dr;
        c += dc;
    }
    return true;
}

inline bool is_square_attacked(const std::array<PieceClass, 64>& g, int sq, bool by_white) {
    int tr = sq / 8;
    int tc = sq % 8;

    // Pawns
    int pawn_row = by_white ? (tr + 1) : (tr - 1);
    PieceClass ep = by_white ? PieceClass::WP : PieceClass::BP;
    if (pawn_row >= 0 && pawn_row < 8) {
        if (tc > 0 && g[pawn_row * 8 + tc - 1] == ep) return true;
        if (tc < 7 && g[pawn_row * 8 + tc + 1] == ep) return true;
    }

    // Knights
    static const int kdr[8] = {-2, -2, -1, -1, 1, 1, 2, 2};
    static const int kdc[8] = {-1, 1, -2, 2, -2, 2, -1, 1};
    PieceClass en = by_white ? PieceClass::WN : PieceClass::BN;
    for (int i = 0; i < 8; ++i) {
        int r = tr + kdr[i];
        int c = tc + kdc[i];
        if (r >= 0 && r < 8 && c >= 0 && c < 8 && g[r * 8 + c] == en) return true;
    }

    // Kings
    PieceClass ek = by_white ? PieceClass::WK : PieceClass::BK;
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) continue;
            int r = tr + dr;
            int c = tc + dc;
            if (r >= 0 && r < 8 && c >= 0 && c < 8 && g[r * 8 + c] == ek) return true;
        }
    }

    // Rook / Queen straight rays
    static const int sdr[4] = {-1, 1, 0, 0};
    static const int sdc[4] = {0, 0, -1, 1};
    PieceClass er = by_white ? PieceClass::WR : PieceClass::BR;
    PieceClass eq = by_white ? PieceClass::WQ : PieceClass::BQ;
    for (int d = 0; d < 4; ++d) {
        int r = tr + sdr[d], c = tc + sdc[d];
        while (r >= 0 && r < 8 && c >= 0 && c < 8) {
            PieceClass p = g[r * 8 + c];
            if (p != PieceClass::Empty) {
                if (p == er || p == eq) return true;
                break;
            }
            r += sdr[d];
            c += sdc[d];
        }
    }

    // Bishop / Queen diagonal rays
    static const int ddr[4] = {-1, -1, 1, 1};
    static const int ddc[4] = {-1, 1, -1, 1};
    PieceClass eb = by_white ? PieceClass::WB : PieceClass::BB;
    for (int d = 0; d < 4; ++d) {
        int r = tr + ddr[d], c = tc + ddc[d];
        while (r >= 0 && r < 8 && c >= 0 && c < 8) {
            PieceClass p = g[r * 8 + c];
            if (p != PieceClass::Empty) {
                if (p == eb || p == eq) return true;
                break;
            }
            r += ddr[d];
            c += ddc[d];
        }
    }
    return false;
}

inline bool is_in_check(const std::array<PieceClass, 64>& g, bool white) {
    int ksq = find_king(g, white);
    if (ksq < 0) return false;
    return is_square_attacked(g, ksq, !white);
}

inline void apply_move_raw(std::array<PieceClass, 64>& g, int from, int to) {
    PieceClass p = g[from];
    g[to] = p;
    g[from] = PieceClass::Empty;
    // Castling rook hop
    if (p == PieceClass::WK && from == 60 && to == 62) { g[61] = PieceClass::WR; g[63] = PieceClass::Empty; }
    else if (p == PieceClass::WK && from == 60 && to == 58) { g[59] = PieceClass::WR; g[56] = PieceClass::Empty; }
    else if (p == PieceClass::BK && from == 4 && to == 6) { g[5] = PieceClass::BR; g[7] = PieceClass::Empty; }
    else if (p == PieceClass::BK && from == 4 && to == 2) { g[3] = PieceClass::BR; g[0] = PieceClass::Empty; }
    // Auto-promote to Queen
    if (p == PieceClass::WP && (to / 8) == 0) g[to] = PieceClass::WQ;
    else if (p == PieceClass::BP && (to / 8) == 7) g[to] = PieceClass::BQ;
}

inline bool is_move_legal(
    const std::array<PieceClass, 64>& g,
    int from,
    int to,
    bool white_turn,
    bool cK,
    bool cQ,
    bool ck,
    bool cq) {
    if (from == to || from < 0 || from >= 64 || to < 0 || to >= 64) return false;
    PieceClass p = g[from];
    PieceClass dst = g[to];
    if (!is_color(p, white_turn)) return false;
    if (is_color(dst, white_turn)) return false;

    int r1 = from / 8, c1 = from % 8;
    int r2 = to / 8, c2 = to % 8;
    int dr = r2 - r1;
    int dc = c2 - c1;
    int adr = std::abs(dr);
    int adc = std::abs(dc);
    int pt = piece_type(p);
    bool ok_shape = false;

    if (pt == 1) { // Pawn
        int dir = white_turn ? -1 : 1;
        int start_row = white_turn ? 6 : 1;
        if (dc == 0 && dr == dir && dst == PieceClass::Empty) {
            ok_shape = true;
        } else if (dc == 0 && dr == 2 * dir && r1 == start_row &&
                   g[(r1 + dir) * 8 + c1] == PieceClass::Empty && dst == PieceClass::Empty) {
            ok_shape = true;
        } else if (adc == 1 && dr == dir && is_color(dst, !white_turn)) {
            ok_shape = true;
        }
    } else if (pt == 2) { // Knight
        ok_shape = (adr == 2 && adc == 1) || (adr == 1 && adc == 2);
    } else if (pt == 3) { // Bishop
        ok_shape = (adr == adc && adr > 0 && is_path_clear(g, r1, c1, r2, c2));
    } else if (pt == 4) { // Rook
        ok_shape = ((dr == 0 || dc == 0) && is_path_clear(g, r1, c1, r2, c2));
    } else if (pt == 5) { // Queen
        ok_shape = ((dr == 0 || dc == 0 || adr == adc) && is_path_clear(g, r1, c1, r2, c2));
    } else if (pt == 6) { // King
        if (adr <= 1 && adc <= 1) {
            ok_shape = true;
        } else if (dr == 0 && adc == 2 && !is_in_check(g, white_turn)) {
            // Castling
            if (white_turn && from == 60 && to == 62 && cK && g[63] == PieceClass::WR &&
                g[61] == PieceClass::Empty && g[62] == PieceClass::Empty &&
                !is_square_attacked(g, 61, false) && !is_square_attacked(g, 62, false)) {
                ok_shape = true;
            } else if (white_turn && from == 60 && to == 58 && cQ && g[56] == PieceClass::WR &&
                       g[57] == PieceClass::Empty && g[58] == PieceClass::Empty && g[59] == PieceClass::Empty &&
                       !is_square_attacked(g, 59, false) && !is_square_attacked(g, 58, false)) {
                ok_shape = true;
            } else if (!white_turn && from == 4 && to == 6 && ck && g[7] == PieceClass::BR &&
                       g[5] == PieceClass::Empty && g[6] == PieceClass::Empty &&
                       !is_square_attacked(g, 5, true) && !is_square_attacked(g, 6, true)) {
                ok_shape = true;
            } else if (!white_turn && from == 4 && to == 2 && cq && g[0] == PieceClass::BR &&
                       g[1] == PieceClass::Empty && g[2] == PieceClass::Empty && g[3] == PieceClass::Empty &&
                       !is_square_attacked(g, 3, true) && !is_square_attacked(g, 2, true)) {
                ok_shape = true;
            }
        }
    }

    if (!ok_shape) return false;
    auto tmp = g;
    apply_move_raw(tmp, from, to);
    return !is_in_check(tmp, white_turn);
}

inline std::vector<int> legal_targets(
    const std::array<PieceClass, 64>& g,
    int from,
    bool white_turn,
    bool cK,
    bool cQ,
    bool ck,
    bool cq) {
    std::vector<int> out;
    for (int to = 0; to < 64; ++to) {
        if (is_move_legal(g, from, to, white_turn, cK, cQ, ck, cq)) out.push_back(to);
    }
    return out;
}

inline bool has_any_legal_move(
    const std::array<PieceClass, 64>& g,
    bool white_turn,
    bool cK,
    bool cQ,
    bool ck,
    bool cq) {
    for (int from = 0; from < 64; ++from) {
        if (!is_color(g[from], white_turn)) continue;
        for (int to = 0; to < 64; ++to) {
            if (is_move_legal(g, from, to, white_turn, cK, cQ, ck, cq)) return true;
        }
    }
    return false;
}

} // namespace chess_rules
