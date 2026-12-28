#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "board_detector.hpp"
#include "chess_rules.hpp"
#include "piece_classifier.hpp"
#include "resources.h"
#include "stockfish_engine.hpp"

#include "imgui.h"
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <commdlg.h>
#include <d3d11.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <shlobj.h>
#include <tchar.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

using chess_vision::BoardRect;
using chess_vision::PieceClass;
using chess_vision::PieceClassifier;

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

// ---------------- DirectX 11 globals ----------------
static ID3D11Device* g_pd3dDevice = nullptr;
static ID3D11DeviceContext* g_pd3dDeviceContext = nullptr;
static IDXGISwapChain* g_pSwapChain = nullptr;
static ID3D11RenderTargetView* g_mainRenderTargetView = nullptr;
static HWND g_hwnd = nullptr;

// ---------------- Helpers ----------------
static std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), &w[0], n);
    return w;
}

static std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

static bool load_rcdata(int res_id, const uint8_t*& out_ptr, size_t& out_size) {
    HRSRC hRes = FindResourceW(nullptr, MAKEINTRESOURCEW(res_id), MAKEINTRESOURCEW(10) /*RT_RCDATA*/);
    if (!hRes) return false;
    HGLOBAL hData = LoadResource(nullptr, hRes);
    if (!hData) return false;
    out_ptr = static_cast<const uint8_t*>(LockResource(hData));
    out_size = static_cast<size_t>(SizeofResource(nullptr, hRes));
    return out_ptr && out_size > 0;
}

static ID3D11ShaderResourceView* create_texture_rgba(const uint8_t* rgba, int w, int h) {
    if (!rgba || w <= 0 || h <= 0 || !g_pd3dDevice) return nullptr;
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = w;
    desc.Height = h;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;

    D3D11_SUBRESOURCE_DATA init{};
    init.pSysMem = rgba;
    init.SysMemPitch = w * 4;

    ID3D11Texture2D* tex = nullptr;
    if (FAILED(g_pd3dDevice->CreateTexture2D(&desc, &init, &tex))) return nullptr;
    D3D11_SHADER_RESOURCE_VIEW_DESC srv_desc{};
    srv_desc.Format = desc.Format;
    srv_desc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    srv_desc.Texture2D.MipLevels = 1;

    ID3D11ShaderResourceView* srv = nullptr;
    g_pd3dDevice->CreateShaderResourceView(tex, &srv_desc, &srv);
    tex->Release();
    return srv;
}

static std::string open_file_dialog(const wchar_t* filter, const wchar_t* title) {
    wchar_t path[MAX_PATH] = {};
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = g_hwnd;
    ofn.lpstrFilter = filter;
    ofn.lpstrFile = path;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrTitle = title;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameW(&ofn)) return wide_to_utf8(path);
    return {};
}

static std::string pick_folder_dialog(const wchar_t* title) {
    BROWSEINFOW bi{};
    bi.hwndOwner = g_hwnd;
    bi.lpszTitle = title;
    bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
    PIDLIST_ABSOLUTE pidl = SHBrowseForFolderW(&bi);
    if (!pidl) return {};
    wchar_t path[MAX_PATH] = {};
    BOOL ok = SHGetPathFromIDListW(pidl, path);
    CoTaskMemFree(pidl);
    return ok ? wide_to_utf8(path) : std::string{};
}

static bool load_clipboard_rgb(std::vector<uint8_t>& out_rgb, int& out_w, int& out_h) {
    if (!OpenClipboard(g_hwnd)) return false;
    bool ok = false;
    HANDLE hDib = GetClipboardData(CF_DIB);
    if (hDib) {
        const uint8_t* ptr = static_cast<const uint8_t*>(GlobalLock(hDib));
        if (ptr) {
            const auto* bih = reinterpret_cast<const BITMAPINFOHEADER*>(ptr);
            if (bih->biSize >= sizeof(BITMAPINFOHEADER) &&
                bih->biWidth > 0 && std::abs(bih->biHeight) > 0 &&
                (bih->biBitCount == 24 || bih->biBitCount == 32) &&
                (bih->biCompression == BI_RGB || bih->biCompression == BI_BITFIELDS)) {
                int w = bih->biWidth;
                int h = std::abs(bih->biHeight);
                bool bottom_up = (bih->biHeight > 0);
                int bpp = bih->biBitCount / 8;
                size_t stride = ((static_cast<size_t>(w) * bpp + 3) / 4) * 4;
                size_t offset = bih->biSize + (bih->biCompression == BI_BITFIELDS ? 12 : 0);
                if (bih->biClrUsed > 0) offset += bih->biClrUsed * 4;
                const uint8_t* pixels = ptr + offset;

                out_rgb.resize(static_cast<size_t>(w) * h * 3);
                for (int y = 0; y < h; ++y) {
                    int sy = bottom_up ? (h - 1 - y) : y;
                    const uint8_t* src = pixels + sy * stride;
                    uint8_t* dst = out_rgb.data() + static_cast<size_t>(y) * w * 3;
                    for (int x = 0; x < w; ++x) {
                        dst[x * 3 + 0] = src[x * bpp + 2]; // R
                        dst[x * 3 + 1] = src[x * bpp + 1]; // G
                        dst[x * 3 + 2] = src[x * bpp + 0]; // B
                    }
                }
                out_w = w;
                out_h = h;
                ok = true;
            }
            GlobalUnlock(hDib);
        }
    }
    CloseClipboard();
    return ok;
}

// ---------------- App State ----------------
enum class TabPage { Board, Import, Settings };

struct AppState {
    TabPage tab = TabPage::Board;
    AppSettings settings;
    StockfishEngine engine;
    PieceClassifier classifier;

    // Textures
    std::array<ID3D11ShaderResourceView*, 13> piece_tex{};
    ID3D11ShaderResourceView* screenshot_tex = nullptr;
    std::vector<uint8_t> screenshot_rgb;
    int screenshot_w = 0;
    int screenshot_h = 0;
    BoardRect crop_rect{};
    std::string import_status = "Paste (Ctrl+V), drop a PNG/JPG, or open a screenshot.";
    float scan_mean_conf = 0.0f;
    float scan_min_conf = 0.0f;
    bool has_scan_conf = false;

    // Board state (row 0 = rank 8 when white at bottom)
    std::array<PieceClass, 64> grid{};
    std::array<float, 64> cell_conf{};
    bool flip_board = false;
    bool white_to_move = true;
    bool castle_K = true, castle_Q = true, castle_k = true, castle_q = true;
    int selected_palette = -1; // -1=drag/move mode, 0=erase, 1..12=paint piece
    int dragging_from = -1;
    PieceClass dragging_piece = PieceClass::Empty;
    int last_from = -1;
    int last_to = -1;
    bool open_import_modal = false;
    bool show_reply_arrow = true;
    bool strict_rules = true;
    std::vector<int> drag_legal_targets;
    char fen_buf[160] = {};
    char sf_path_buf[512] = {};
    char engine_dir_buf[512] = {};
    std::string toast_msg;
    double toast_until = 0.0;

    // Dragging crop handles in Import tab
    int crop_drag_mode = 0; // 0=none, 1=move, 2=tl, 3=tr, 4=bl, 5=br
    ImVec2 crop_drag_anchor{};
    BoardRect crop_drag_start{};

    // Smooth eval bar
    float eval_bar_display = 0.5f;

    ImFont* font_regular = nullptr;
    ImFont* font_bold = nullptr;
    ImFont* font_mono = nullptr;
    ImFont* font_eval = nullptr;

    void set_toast(const std::string& msg, double secs = 3.0) {
        toast_msg = msg;
        toast_until = ImGui::GetTime() + secs;
    }

    void reset_start_position() {
        apply_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    }

    void clear_board() {
        grid.fill(PieceClass::Empty);
        cell_conf.fill(1.0f);
        has_scan_conf = false;
        last_from = -1;
        last_to = -1;
        sync_fen_buf();
        on_position_changed();
    }

    std::string build_fen() const {
        std::string placement = chess_vision::grid_to_fen_placement(grid, false);
        std::string c;
        // Auto-sanitize castling flags so invalid KQkq never confuses or crashes Stockfish
        if (castle_K && grid[60] == PieceClass::WK && grid[63] == PieceClass::WR) c += 'K';
        if (castle_Q && grid[60] == PieceClass::WK && grid[56] == PieceClass::WR) c += 'Q';
        if (castle_k && grid[4] == PieceClass::BK && grid[7] == PieceClass::BR) c += 'k';
        if (castle_q && grid[4] == PieceClass::BK && grid[0] == PieceClass::BR) c += 'q';
        if (c.empty()) c = "-";
        return placement + (white_to_move ? " w " : " b ") + c + " - 0 1";
    }

    bool has_both_kings() const {
        bool wk = false, bk = false;
        for (auto pc : grid) {
            if (pc == PieceClass::WK) wk = true;
            else if (pc == PieceClass::BK) bk = true;
        }
        return wk && bk;
    }

    void sync_fen_buf() {
        std::string f = build_fen();
        std::snprintf(fen_buf, sizeof(fen_buf), "%s", f.c_str());
    }

    bool apply_fen(const std::string& fen) {
        std::istringstream iss(fen);
        std::string placement, turn, castle;
        if (!(iss >> placement)) return false;
        std::array<PieceClass, 64> tmp{};
        int r = 0, c = 0;
        for (char ch : placement) {
            if (ch == '/') {
                if (c != 8) return false;
                ++r;
                c = 0;
            } else if (ch >= '1' && ch <= '8') {
                c += (ch - '0');
            } else {
                PieceClass pc = PieceClass::Empty;
                switch (ch) {
                    case 'P': pc = PieceClass::WP; break;
                    case 'N': pc = PieceClass::WN; break;
                    case 'B': pc = PieceClass::WB; break;
                    case 'R': pc = PieceClass::WR; break;
                    case 'Q': pc = PieceClass::WQ; break;
                    case 'K': pc = PieceClass::WK; break;
                    case 'p': pc = PieceClass::BP; break;
                    case 'n': pc = PieceClass::BN; break;
                    case 'b': pc = PieceClass::BB; break;
                    case 'r': pc = PieceClass::BR; break;
                    case 'q': pc = PieceClass::BQ; break;
                    case 'k': pc = PieceClass::BK; break;
                    default: return false;
                }
                if (r >= 8 || c >= 8) return false;
                tmp[r * 8 + c] = pc;
                ++c;
            }
        }
        if (r != 7 || c != 8) return false;
        grid = tmp;
        cell_conf.fill(1.0f);
        has_scan_conf = false;
        last_from = -1;
        last_to = -1;
        if (iss >> turn) white_to_move = (turn != "b");
        if (iss >> castle) {
            castle_K = (castle.find('K') != std::string::npos);
            castle_Q = (castle.find('Q') != std::string::npos);
            castle_k = (castle.find('k') != std::string::npos);
            castle_q = (castle.find('q') != std::string::npos);
        }
        sync_fen_buf();
        on_position_changed();
        return true;
    }

    void on_position_changed() {
        if (!has_both_kings()) {
            engine.stop_analysis();
            set_toast("Need both kings on board to analyze", 2.0);
            return;
        }
        if (settings.auto_analyze && (engine.is_running() || !settings.stockfish_path.empty())) {
            engine.analyze_fen(build_fen(), settings);
        }
    }

    void run_classifier_on_crop(bool switch_to_board) {
        if (screenshot_rgb.empty() || !classifier.is_loaded()) return;
        const int S = classifier.input_size();
        std::vector<uint8_t> tile(static_cast<size_t>(S) * S * 3);
        float sum_c = 0.0f, min_c = 1.0f;
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                chess_vision::crop_square_rgb(
                    screenshot_rgb.data(), screenshot_w, screenshot_h, crop_rect, r, c, S, tile.data());
                auto pred = classifier.predict_rgb(tile.data());
                int dst_idx = flip_board ? ((7 - r) * 8 + (7 - c)) : (r * 8 + c);
                grid[dst_idx] = pred.cls;
                cell_conf[dst_idx] = pred.confidence;
                sum_c += pred.confidence;
                if (pred.confidence < min_c) min_c = pred.confidence;
            }
        }
        scan_mean_conf = sum_c / 64.0f;
        scan_min_conf = min_c;
        has_scan_conf = true;
        char buf[160];
        std::snprintf(buf, sizeof(buf), "Scanned! Mean conf %.1f%% (min %.1f%%)",
                      scan_mean_conf * 100.0f, scan_min_conf * 100.0f);
        import_status = buf;
        set_toast(buf);
        sync_fen_buf();
        on_position_changed();
        if (switch_to_board) {
            tab = TabPage::Board;
            open_import_modal = true; // ask user "Who plays next?" right after scan!
        }
    }

    void set_screenshot_rgb(std::vector<uint8_t> rgb, int w, int h, const std::string& label) {
        if (screenshot_tex) {
            screenshot_tex->Release();
            screenshot_tex = nullptr;
        }
        screenshot_rgb = std::move(rgb);
        screenshot_w = w;
        screenshot_h = h;

        std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4);
        for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
            rgba[i * 4 + 0] = screenshot_rgb[i * 3 + 0];
            rgba[i * 4 + 1] = screenshot_rgb[i * 3 + 1];
            rgba[i * 4 + 2] = screenshot_rgb[i * 3 + 2];
            rgba[i * 4 + 3] = 255;
        }
        screenshot_tex = create_texture_rgba(rgba.data(), w, h);

        crop_rect = chess_vision::detect_chessboard_rgb(screenshot_rgb.data(), w, h);
        if (crop_rect.found) {
            run_classifier_on_crop(true);
        } else {
            // Fallback centered square for manual crop
            float s = static_cast<float>(std::min(w, h)) * 0.8f;
            crop_rect.x = (w - s) * 0.5f;
            crop_rect.y = (h - s) * 0.5f;
            crop_rect.width = s;
            crop_rect.height = s;
            crop_rect.score = 0.0f;
            crop_rect.found = false;
            import_status = "Auto-detect uncertain for " + label + " — drag the green box and click Re-Scan.";
            tab = TabPage::Import;
            set_toast("Adjust crop box manually");
        }
    }

    void import_image_file(const std::string& path) {
        int w = 0, h = 0, ch = 0;
        uint8_t* data = stbi_load(path.c_str(), &w, &h, &ch, 3);
        if (!data) {
            set_toast("Failed to load image file");
            return;
        }
        std::vector<uint8_t> rgb(data, data + static_cast<size_t>(w) * h * 3);
        stbi_image_free(data);
        set_screenshot_rgb(std::move(rgb), w, h, std::filesystem::u8path(path).filename().u8string());
    }
};

static AppState g_app;

// ---------------- shadcn/ui Theme ----------------
static void apply_shadcn_theme() {
    ImGuiStyle& s = ImGui::GetStyle();
    s.WindowRounding = 0.0f;
    s.ChildRounding = 10.0f;
    s.FrameRounding = 7.0f;
    s.PopupRounding = 8.0f;
    s.GrabRounding = 6.0f;
    s.TabRounding = 6.0f;
    s.ScrollbarRounding = 6.0f;

    s.WindowBorderSize = 0.0f;
    s.ChildBorderSize = 1.0f;
    s.FrameBorderSize = 1.0f;
    s.PopupBorderSize = 1.0f;

    s.WindowPadding = ImVec2(18, 16);
    s.FramePadding = ImVec2(10, 7);
    s.ItemSpacing = ImVec2(8, 8);
    s.ItemInnerSpacing = ImVec2(6, 4);
    s.ScrollbarSize = 10.0f;

    ImVec4* c = s.Colors;
    c[ImGuiCol_WindowBg] = ImVec4(0.035f, 0.035f, 0.043f, 1.00f);       // #09090b
    c[ImGuiCol_ChildBg] = ImVec4(0.067f, 0.067f, 0.078f, 1.00f);        // #111114
    c[ImGuiCol_PopupBg] = ImVec4(0.067f, 0.067f, 0.078f, 1.00f);
    c[ImGuiCol_Border] = ImVec4(0.153f, 0.153f, 0.165f, 1.00f);         // #27272a
    c[ImGuiCol_BorderShadow] = ImVec4(0, 0, 0, 0);

    c[ImGuiCol_Text] = ImVec4(0.980f, 0.980f, 0.980f, 1.00f);           // #fafafa
    c[ImGuiCol_TextDisabled] = ImVec4(0.631f, 0.631f, 0.667f, 1.00f);   // #a1a1aa

    c[ImGuiCol_FrameBg] = ImVec4(0.094f, 0.094f, 0.106f, 1.00f);        // #18181b
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.130f, 0.130f, 0.145f, 1.00f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.160f, 0.160f, 0.180f, 1.00f);

    c[ImGuiCol_Button] = ImVec4(0.094f, 0.094f, 0.106f, 1.00f);         // secondary #18181b
    c[ImGuiCol_ButtonHovered] = ImVec4(0.153f, 0.153f, 0.165f, 1.00f);  // #27272a
    c[ImGuiCol_ButtonActive] = ImVec4(0.200f, 0.200f, 0.220f, 1.00f);

    c[ImGuiCol_CheckMark] = ImVec4(0.980f, 0.980f, 0.980f, 1.00f);
    c[ImGuiCol_SliderGrab] = ImVec4(0.980f, 0.980f, 0.980f, 1.00f);
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.85f, 0.85f, 0.88f, 1.00f);

    c[ImGuiCol_Header] = ImVec4(0.153f, 0.153f, 0.165f, 1.00f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.200f, 0.200f, 0.220f, 1.00f);
    c[ImGuiCol_HeaderActive] = ImVec4(0.240f, 0.240f, 0.260f, 1.00f);
    c[ImGuiCol_Separator] = ImVec4(0.153f, 0.153f, 0.165f, 1.00f);
}

static bool primary_button(const char* label, const ImVec2& size = ImVec2(0, 0)) {
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.98f, 0.98f, 0.98f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.88f, 0.88f, 0.90f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.78f, 0.78f, 0.81f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.035f, 0.035f, 0.043f, 1.0f));
    bool clicked = ImGui::Button(label, size);
    ImGui::PopStyleColor(4);
    return clicked;
}

static void draw_arrow(ImDrawList* dl, ImVec2 a, ImVec2 b, ImU32 color, float thickness) {
    ImVec2 dir(b.x - a.x, b.y - a.y);
    float len = std::sqrt(dir.x * dir.x + dir.y * dir.y);
    if (len < 12.0f) return;
    dir.x /= len;
    dir.y /= len;
    ImVec2 perp(-dir.y, dir.x);
    float head_len = thickness * 2.7f;
    float head_w = thickness * 1.45f;
    ImVec2 shaft_end(b.x - dir.x * head_len * 0.75f, b.y - dir.y * head_len * 0.75f);
    dl->AddLine(a, shaft_end, color, thickness);
    ImVec2 p1 = b;
    ImVec2 p2(shaft_end.x + perp.x * head_w, shaft_end.y + perp.y * head_w);
    ImVec2 p3(shaft_end.x - perp.x * head_w, shaft_end.y - perp.y * head_w);
    dl->AddTriangleFilled(p1, p2, p3, color);
}

static bool uci_to_coords(const std::string& uci, int& r1, int& c1, int& r2, int& c2) {
    if (uci.size() < 4) return false;
    c1 = uci[0] - 'a';
    r1 = 8 - (uci[1] - '0');
    c2 = uci[2] - 'a';
    r2 = 8 - (uci[3] - '0');
    return c1 >= 0 && c1 < 8 && r1 >= 0 && r1 < 8 && c2 >= 0 && c2 < 8 && r2 >= 0 && r2 < 8;
}

static std::string format_eval(const PVLine& pv) {
    if (pv.is_mate) {
        return (pv.mate_in >= 0 ? "M" : "-M") + std::to_string(std::abs(pv.mate_in));
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%+.2f", pv.score_cp / 100.0f);
    return buf;
}

// ---------------- Rendering Tabs ----------------
static void draw_top_bar() {
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18, 10));
    ImGui::BeginChild("##topbar", ImVec2(0, 52), true, ImGuiWindowFlags_NoScrollbar);

    if (g_app.font_bold) ImGui::PushFont(g_app.font_bold);
    ImGui::AlignTextToFramePadding();
    ImGui::Text("Chess Solver");
    if (g_app.font_bold) ImGui::PopFont();

    ImGui::SameLine(0, 26);
    auto nav_btn = [&](const char* label, TabPage page) {
        bool active = (g_app.tab == page);
        if (active) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.16f, 0.18f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.98f, 0.98f, 0.98f, 1.0f));
        } else {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
            ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0, 0, 0, 0));
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.63f, 0.63f, 0.67f, 1.0f));
        }
        if (ImGui::Button(label, ImVec2(0, 30))) g_app.tab = page;
        ImGui::PopStyleColor(active ? 2 : 3);
        ImGui::SameLine(0, 6);
    };
    nav_btn("Board", TabPage::Board);
    nav_btn("Import / Crop", TabPage::Import);
    nav_btn("Settings", TabPage::Settings);

    ImGui::SameLine(0, 12);
    if (primary_button("Buy me a Coffee", ImVec2(0, 30))) {
        ShellExecuteW(nullptr, L"open", L"https://www.donationalerts.com/r/batnick", nullptr, nullptr, SW_SHOWNORMAL);
    }

    // Right status pill
    auto snap = g_app.engine.get_snapshot();
    std::string pill = snap.running
        ? (snap.analyzing ? "Stockfish · Analyzing" : "Stockfish Ready")
        : "No Engine";
    float pw = ImGui::CalcTextSize(pill.c_str()).x + 30.0f;
    ImGui::SameLine(std::max(380.0f, ImGui::GetWindowWidth() - pw - 20.0f));
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImVec2 p1(p0.x + pw, p0.y + 30);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, p1, IM_COL32(24, 24, 27, 255), 15.0f);
    dl->AddRect(p0, p1, IM_COL32(39, 39, 42, 255), 15.0f);
    ImU32 dot_col = snap.running ? IM_COL32(34, 197, 94, 255) : IM_COL32(245, 158, 11, 255);
    dl->AddCircleFilled(ImVec2(p0.x + 13, p0.y + 15), 4.0f, dot_col);
    dl->AddText(ImVec2(p0.x + 23, p0.y + 6.5f), IM_COL32(244, 244, 245, 255), pill.c_str());
    ImGui::Dummy(ImVec2(pw, 30));

    ImGui::EndChild();
    ImGui::PopStyleVar();
}

static void draw_board_tab(const EngineSnapshot& snap) {
    ImVec2 avail = ImGui::GetContentRegionAvail();
    float right_w = std::clamp(avail.x * 0.34f, 340.0f, 410.0f);
    float eval_w = 34.0f;
    float board_px = std::floor(std::min(avail.y - 12.0f, avail.x - right_w - eval_w - 34.0f));
    board_px = std::max(340.0f, board_px);
    float cell = board_px / 8.0f;

    // 1. Evaluation Bar (sleek rounded shadcn track)
    {
        float target = 0.5f;
        std::string eval_lbl = "0.0";
        if (g_app.has_both_kings() &&
            !chess_rules::has_any_legal_move(g_app.grid, g_app.white_to_move,
                                              g_app.castle_K, g_app.castle_Q,
                                              g_app.castle_k, g_app.castle_q)) {
            if (chess_rules::is_in_check(g_app.grid, g_app.white_to_move)) {
                eval_lbl = g_app.white_to_move ? "0-1" : "1-0";
                target = g_app.white_to_move ? 0.0f : 1.0f;
            } else {
                eval_lbl = "1/2";
                target = 0.5f;
            }
        } else if (!snap.lines.empty()) {
            const auto& pv = snap.lines[0];
            if (pv.is_mate) {
                eval_lbl = (pv.mate_in >= 0 ? "M" : "-M") + std::to_string(std::abs(pv.mate_in));
                target = pv.mate_in >= 0 ? 0.98f : 0.02f;
            } else {
                char buf[16];
                std::snprintf(buf, sizeof(buf), "%.1f", std::abs(pv.score_cp) / 100.0f);
                eval_lbl = buf;
                float x = pv.score_cp / 400.0f;
                target = 1.0f / (1.0f + std::exp(-x));
                target = std::clamp(target, 0.03f, 0.97f);
            }
        }
        g_app.eval_bar_display += (target - g_app.eval_bar_display) * 0.18f;

        ImVec2 bp = ImGui::GetCursorScreenPos();
        ImDrawList* dl = ImGui::GetWindowDrawList();
        float r = 7.0f;
        dl->AddRectFilled(bp, ImVec2(bp.x + eval_w, bp.y + board_px), IM_COL32(28, 28, 32, 255), r);
        float white_h = board_px * g_app.eval_bar_display;
        dl->AddRectFilled(ImVec2(bp.x, bp.y + board_px - white_h),
                          ImVec2(bp.x + eval_w, bp.y + board_px),
                          IM_COL32(244, 244, 245, 255), r);
        dl->AddRect(bp, ImVec2(bp.x + eval_w, bp.y + board_px), IM_COL32(39, 39, 42, 255), r, 0, 1.0f);

        ImVec2 tsz = ImGui::CalcTextSize(eval_lbl.c_str());
        bool white_dom = (g_app.eval_bar_display >= 0.5f);
        ImU32 tcol = white_dom ? IM_COL32(18, 18, 22, 255) : IM_COL32(244, 244, 245, 255);
        float ty = white_dom ? (bp.y + board_px - tsz.y - 8) : (bp.y + 8);
        dl->AddText(ImVec2(bp.x + (eval_w - tsz.x) * 0.5f, ty), tcol, eval_lbl.c_str());
        ImGui::Dummy(ImVec2(eval_w, board_px));
    }

    ImGui::SameLine(0, 12);

    // Precompute check / checkmate / stalemate state for both the board and analysis card
    int checked_king_sq = -1;
    bool in_check = false;
    bool is_mate = false;
    bool is_stalemate = false;
    if (g_app.has_both_kings()) {
        in_check = chess_rules::is_in_check(g_app.grid, g_app.white_to_move);
        if (in_check) checked_king_sq = chess_rules::find_king(g_app.grid, g_app.white_to_move);
        if (!chess_rules::has_any_legal_move(g_app.grid, g_app.white_to_move,
                                              g_app.castle_K, g_app.castle_Q,
                                              g_app.castle_k, g_app.castle_q)) {
            is_mate = in_check;
            is_stalemate = !in_check;
        }
    }

    // 2. Green Chess.com-style Interactive 8x8 Board
    {
        ImVec2 origin = ImGui::GetCursorScreenPos();
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImU32 col_light = IM_COL32(238, 238, 210, 255); // #eeeed2
        const ImU32 col_dark = IM_COL32(118, 150, 86, 255);   // #769656

        for (int dr = 0; dr < 8; ++dr) {
            for (int dc = 0; dc < 8; ++dc) {
                int r = g_app.flip_board ? (7 - dr) : dr;
                int c = g_app.flip_board ? (7 - dc) : dc;
                int idx = r * 8 + c;
                ImVec2 s0(origin.x + dc * cell, origin.y + dr * cell);
                ImVec2 s1(s0.x + cell, s0.y + cell);
                bool is_light = ((r + c) % 2 == 0);
                dl->AddRectFilled(s0, s1, is_light ? col_light : col_dark);

                // Subtle Chess.com last-move highlight
                if (idx == g_app.last_from || idx == g_app.last_to) {
                    dl->AddRectFilled(s0, s1, is_light ? IM_COL32(246, 246, 105, 130) : IM_COL32(186, 202, 68, 145));
                }

                // Red highlight on king in check / checkmate
                if (idx == checked_king_sq) {
                    dl->AddRectFilled(s0, s1, IM_COL32(239, 68, 68, 140));
                    dl->AddRect(ImVec2(s0.x + 1.5f, s0.y + 1.5f), ImVec2(s1.x - 1.5f, s1.y - 1.5f),
                                IM_COL32(239, 68, 68, 255), 0.0f, 0, 3.0f);
                }

                // Legal-move dots / capture rings while dragging
                if (g_app.dragging_from >= 0 && g_app.strict_rules) {
                    if (std::find(g_app.drag_legal_targets.begin(), g_app.drag_legal_targets.end(), idx) !=
                        g_app.drag_legal_targets.end()) {
                        ImVec2 ctr(s0.x + cell * 0.5f, s0.y + cell * 0.5f);
                        if (g_app.grid[idx] == PieceClass::Empty) {
                            dl->AddCircleFilled(ctr, cell * 0.16f, IM_COL32(0, 0, 0, 62));
                        } else {
                            dl->AddCircle(ctr, cell * 0.44f, IM_COL32(0, 0, 0, 72), 32, std::max(3.5f, cell * 0.07f));
                        }
                    }
                }

                // Low-confidence highlight from screenshot scan
                if (g_app.has_scan_conf && g_app.cell_conf[idx] < 0.78f) {
                    dl->AddRect(ImVec2(s0.x + 2, s0.y + 2), ImVec2(s1.x - 2, s1.y - 2),
                                IM_COL32(245, 158, 11, 220), 0.0f, 0, 3.0f);
                }

                // Inside corner coordinates (a-h / 1-8)
                ImU32 coord_col = is_light ? col_dark : col_light;
                if (dc == 0) {
                    char rk[2] = {char('8' - r), 0};
                    dl->AddText(ImVec2(s0.x + 4, s0.y + 3), coord_col, rk);
                }
                if (dr == 7) {
                    char fl[2] = {char('a' + c), 0};
                    ImVec2 fsz = ImGui::CalcTextSize(fl);
                    dl->AddText(ImVec2(s1.x - fsz.x - 4, s1.y - fsz.y - 2), coord_col, fl);
                }

                // Piece sprite
                PieceClass pc = g_app.grid[idx];
                if (pc != PieceClass::Empty && g_app.dragging_from != idx) {
                    auto* tex = g_app.piece_tex[static_cast<int>(pc)];
                    if (tex) {
                        float pad = cell * 0.04f;
                        dl->AddImage((ImTextureID)(uintptr_t)tex,
                                     ImVec2(s0.x + pad, s0.y + pad),
                                     ImVec2(s1.x - pad, s1.y - pad));
                    }
                }
            }
        }
        dl->AddRect(origin, ImVec2(origin.x + board_px, origin.y + board_px),
                    is_mate ? IM_COL32(239, 68, 68, 255)
                            : (is_stalemate ? IM_COL32(245, 158, 11, 255) : IM_COL32(39, 39, 42, 255)),
                    0.0f, 0, (is_mate || is_stalemate) ? 3.5f : 1.5f);

        // Draw '#' badge on the corner of the checkmated king square (Chess.com style)
        if (is_mate && checked_king_sq >= 0) {
            int kr = checked_king_sq / 8;
            int kc = checked_king_sq % 8;
            int kdr = g_app.flip_board ? (7 - kr) : kr;
            int kdc = g_app.flip_board ? (7 - kc) : kc;
            ImVec2 badge_ctr(origin.x + (kdc + 0.84f) * cell, origin.y + (kdr + 0.16f) * cell);
            float br = std::max(10.0f, cell * 0.17f);
            dl->AddCircleFilled(badge_ctr, br, IM_COL32(220, 38, 38, 255));
            dl->AddCircle(badge_ctr, br, IM_COL32(255, 255, 255, 220), 24, 1.5f);
            ImVec2 hsz = ImGui::CalcTextSize("#");
            dl->AddText(ImVec2(badge_ctr.x - hsz.x * 0.5f, badge_ctr.y - hsz.y * 0.5f),
                        IM_COL32(255, 255, 255, 255), "#");
        }

        // Draw BOTH sides' best move arrows from PV line #1 (skip on checkmate / stalemate!)
        if (!is_mate && !is_stalemate && !snap.lines.empty()) {
            const auto& top = snap.lines[0];
            if (g_app.show_reply_arrow && !top.reply_uci.empty()) {
                int r1, c1, r2, c2;
                if (uci_to_coords(top.reply_uci, r1, c1, r2, c2)) {
                    int dr1 = g_app.flip_board ? (7 - r1) : r1;
                    int dc1 = g_app.flip_board ? (7 - c1) : c1;
                    int dr2 = g_app.flip_board ? (7 - r2) : r2;
                    int dc2 = g_app.flip_board ? (7 - c2) : c2;
                    ImVec2 a(origin.x + (dc1 + 0.5f) * cell, origin.y + (dr1 + 0.5f) * cell);
                    ImVec2 b(origin.x + (dc2 + 0.5f) * cell, origin.y + (dr2 + 0.5f) * cell);
                    draw_arrow(dl, a, b, IM_COL32(56, 189, 248, 195), std::max(6.0f, cell * 0.10f));
                }
            }
            {
                int r1, c1, r2, c2;
                if (uci_to_coords(top.best_uci, r1, c1, r2, c2)) {
                    int dr1 = g_app.flip_board ? (7 - r1) : r1;
                    int dc1 = g_app.flip_board ? (7 - c1) : c1;
                    int dr2 = g_app.flip_board ? (7 - r2) : r2;
                    int dc2 = g_app.flip_board ? (7 - c2) : c2;
                    ImVec2 a(origin.x + (dc1 + 0.5f) * cell, origin.y + (dr1 + 0.5f) * cell);
                    ImVec2 b(origin.x + (dc2 + 0.5f) * cell, origin.y + (dr2 + 0.5f) * cell);
                    draw_arrow(dl, a, b, IM_COL32(34, 197, 94, 225), std::max(8.0f, cell * 0.135f));
                }
            }
        }

        // Sleek floating game-over banner centered over the board (shadcn/ui pill)
        if (is_mate || is_stalemate) {
            const char* banner = is_mate
                ? (g_app.white_to_move ? "CHECKMATE  ·  Black wins (0-1)" : "CHECKMATE  ·  White wins (1-0)")
                : "STALEMATE  ·  Draw (1/2 - 1/2)";
            if (g_app.font_bold) ImGui::PushFont(g_app.font_bold);
            ImVec2 bsz = ImGui::CalcTextSize(banner);
            float pad_x = 24.0f, pad_y = 11.0f;
            ImVec2 bc(origin.x + board_px * 0.5f, origin.y + 42.0f);
            ImVec2 b0(bc.x - bsz.x * 0.5f - pad_x, bc.y - bsz.y * 0.5f - pad_y);
            ImVec2 b1(bc.x + bsz.x * 0.5f + pad_x, bc.y + bsz.y * 0.5f + pad_y);
            ImU32 border_c = is_mate ? IM_COL32(239, 68, 68, 255) : IM_COL32(245, 158, 11, 255);
            dl->AddRectFilled(ImVec2(b0.x + 2, b0.y + 4), ImVec2(b1.x + 2, b1.y + 4), IM_COL32(0, 0, 0, 140), 22.0f);
            dl->AddRectFilled(b0, b1, IM_COL32(15, 15, 18, 240), 22.0f);
            dl->AddRect(b0, b1, border_c, 22.0f, 0, 2.0f);
            dl->AddText(ImVec2(bc.x - bsz.x * 0.5f, bc.y - bsz.y * 0.5f),
                        is_mate ? IM_COL32(254, 202, 202, 255) : IM_COL32(253, 230, 138, 255),
                        banner);
            if (g_app.font_bold) ImGui::PopFont();
        }

        // Handle board mouse interaction
        ImGui::InvisibleButton("##chessboard", ImVec2(board_px, board_px));
        ImVec2 mp = ImGui::GetMousePos();
        int h_dc = static_cast<int>((mp.x - origin.x) / cell);
        int h_dr = static_cast<int>((mp.y - origin.y) / cell);
        bool over = ImGui::IsItemHovered() && h_dc >= 0 && h_dc < 8 && h_dr >= 0 && h_dr < 8;
        int h_idx = -1;
        if (over) {
            int r = g_app.flip_board ? (7 - h_dr) : h_dr;
            int c = g_app.flip_board ? (7 - h_dc) : h_dc;
            h_idx = r * 8 + c;
        }

        if (over && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            g_app.grid[h_idx] = PieceClass::Empty;
            g_app.cell_conf[h_idx] = 1.0f;
            g_app.sync_fen_buf();
            g_app.on_position_changed();
        }

        if (over && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            if (g_app.selected_palette == 0) {
                g_app.grid[h_idx] = PieceClass::Empty;
                g_app.cell_conf[h_idx] = 1.0f;
                g_app.sync_fen_buf();
                g_app.on_position_changed();
            } else if (g_app.selected_palette >= 1 && g_app.selected_palette <= 12) {
                g_app.grid[h_idx] = static_cast<PieceClass>(g_app.selected_palette);
                g_app.cell_conf[h_idx] = 1.0f;
                g_app.sync_fen_buf();
                g_app.on_position_changed();
            } else if (g_app.grid[h_idx] != PieceClass::Empty) {
                if (g_app.strict_rules && g_app.has_both_kings() &&
                    !chess_rules::is_color(g_app.grid[h_idx], g_app.white_to_move)) {
                    g_app.set_toast(g_app.white_to_move ? "White to move" : "Black to move", 1.5);
                } else {
                    g_app.dragging_from = h_idx;
                    g_app.dragging_piece = g_app.grid[h_idx];
                    g_app.drag_legal_targets = g_app.strict_rules
                        ? chess_rules::legal_targets(g_app.grid, h_idx, g_app.white_to_move,
                                                     g_app.castle_K, g_app.castle_Q,
                                                     g_app.castle_k, g_app.castle_q)
                        : std::vector<int>{};
                }
            }
        }

        if (g_app.dragging_from >= 0) {
            auto* tex = g_app.piece_tex[static_cast<int>(g_app.dragging_piece)];
            if (tex) {
                float hs = cell * 0.48f;
                dl->AddImage((ImTextureID)(uintptr_t)tex,
                             ImVec2(mp.x - hs, mp.y - hs),
                             ImVec2(mp.x + hs, mp.y + hs));
            }
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                if (over && h_idx != g_app.dragging_from) {
                    int from = g_app.dragging_from;
                    int to = h_idx;
                    bool legal = !g_app.strict_rules || !g_app.has_both_kings() ||
                                 chess_rules::is_move_legal(g_app.grid, from, to, g_app.white_to_move,
                                                            g_app.castle_K, g_app.castle_Q,
                                                            g_app.castle_k, g_app.castle_q);
                    if (!legal) {
                        g_app.set_toast(chess_rules::is_in_check(g_app.grid, g_app.white_to_move)
                                            ? "Illegal move: King is in check!"
                                            : "Illegal move",
                                        1.8);
                    } else {
                        chess_rules::apply_move_raw(g_app.grid, from, to);
                        g_app.cell_conf[to] = 1.0f;

                        // Highlight last move and AUTO-FLIP turn to opponent!
                        g_app.last_from = from;
                        g_app.last_to = to;
                        g_app.white_to_move = !g_app.white_to_move;
                        g_app.sync_fen_buf();
                        if (g_app.has_both_kings()) {
                            bool now_check = chess_rules::is_in_check(g_app.grid, g_app.white_to_move);
                            bool any_legal = chess_rules::has_any_legal_move(
                                g_app.grid, g_app.white_to_move,
                                g_app.castle_K, g_app.castle_Q,
                                g_app.castle_k, g_app.castle_q);
                            if (!any_legal) {
                                g_app.engine.stop_analysis();
                                g_app.set_toast(now_check ? "Checkmate!" : "Stalemate!", 4.0);
                            } else {
                                g_app.on_position_changed();
                            }
                        } else {
                            g_app.on_position_changed();
                        }
                    }
                } else if (!over && !g_app.strict_rules) {
                    g_app.grid[g_app.dragging_from] = PieceClass::Empty;
                    g_app.sync_fen_buf();
                    g_app.on_position_changed();
                }
                g_app.dragging_from = -1;
                g_app.dragging_piece = PieceClass::Empty;
                g_app.drag_legal_targets.clear();
            }
        }
    }

    ImGui::SameLine(0, 14);

    // 3. Right Sidebar Cards (scrollable fallback, auto-sized cards so NOTHING clips!)
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0, 0, 0, 0));
    ImGui::BeginChild("##right_col", ImVec2(right_w, board_px), false, ImGuiWindowFlags_None);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();

    float cw = ImGui::GetContentRegionAvail().x;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14, 12));

    // Top CTA: Import from Screenshot (prominent shadcn white button)
    if (primary_button("Import from Screenshot", ImVec2(cw, 38))) {
        g_app.open_import_modal = true;
    }
    ImGui::Spacing();

    // Card: Engine Evaluation & Best Moves
    ImGui::BeginChild("##card_engine", ImVec2(cw, 0), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY);
    {
        std::string hero_eval = "0.00";
        ImVec4 eval_col(0.98f, 0.98f, 0.98f, 1.0f);
        if (is_mate) {
            hero_eval = g_app.white_to_move ? "0-1" : "1-0";
            eval_col = ImVec4(0.94f, 0.27f, 0.27f, 1.0f);
        } else if (is_stalemate) {
            hero_eval = "1/2";
            eval_col = ImVec4(0.96f, 0.62f, 0.04f, 1.0f);
        } else if (!snap.lines.empty()) {
            hero_eval = format_eval(snap.lines[0]);
            const auto& pv0 = snap.lines[0];
            eval_col = pv0.is_mate
                ? ImVec4(0.96f, 0.62f, 0.04f, 1.0f)
                : (pv0.score_cp >= 0 ? ImVec4(0.13f, 0.77f, 0.37f, 1.0f) : ImVec4(0.95f, 0.39f, 0.39f, 1.0f));
        }

        if (g_app.font_eval) ImGui::PushFont(g_app.font_eval);
        ImGui::TextColored(eval_col, "%s", hero_eval.c_str());
        if (g_app.font_eval) ImGui::PopFont();

        ImGui::SameLine(0, 12);
        ImGui::BeginGroup();
        if (is_mate) {
            ImGui::TextColored(ImVec4(0.94f, 0.27f, 0.27f, 1.0f),
                               "CHECKMATE! %s wins", g_app.white_to_move ? "Black" : "White");
        } else if (is_stalemate) {
            ImGui::TextColored(ImVec4(0.96f, 0.62f, 0.04f, 1.0f), "STALEMATE (Draw)");
        } else {
            ImGui::Text("%s to move%s", g_app.white_to_move ? "White" : "Black", in_check ? " (Check!)" : "");
        }
        if (snap.current_depth > 0) {
            ImGui::TextDisabled("Depth %d · %s", snap.current_depth, snap.analyzing ? "live" : "done");
        } else {
            ImGui::TextDisabled("%s", snap.status_text.c_str());
        }
        ImGui::EndGroup();

        // Arrow legend pills
        ImGui::Spacing();
        ImVec2 lp = ImGui::GetCursorScreenPos();
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const char* best_lbl = g_app.white_to_move ? "White best" : "Black best";
        const char* reply_lbl = g_app.white_to_move ? "Black reply" : "White reply";
        dl->AddCircleFilled(ImVec2(lp.x + 5, lp.y + 8), 4.5f, IM_COL32(34, 197, 94, 255));
        dl->AddText(ImVec2(lp.x + 15, lp.y), IM_COL32(228, 228, 231, 255), best_lbl);
        if (!snap.lines.empty() && !snap.lines[0].best_uci.empty()) {
            float off = ImGui::CalcTextSize(best_lbl).x + 20;
            dl->AddText(ImVec2(lp.x + off, lp.y), IM_COL32(34, 197, 94, 255), snap.lines[0].best_uci.c_str());
        }
        dl->AddCircleFilled(ImVec2(lp.x + 165, lp.y + 8), 4.5f, IM_COL32(56, 189, 248, 255));
        dl->AddText(ImVec2(lp.x + 175, lp.y), IM_COL32(228, 228, 231, 255), reply_lbl);
        if (!snap.lines.empty() && !snap.lines[0].reply_uci.empty()) {
            float off = 180 + ImGui::CalcTextSize(reply_lbl).x;
            dl->AddText(ImVec2(lp.x + off, lp.y), IM_COL32(56, 189, 248, 255), snap.lines[0].reply_uci.c_str());
        }
        ImGui::Dummy(ImVec2(cw - 28, 20));

        ImGui::Spacing();
        if (snap.running) {
            if (snap.analyzing) {
                if (ImGui::Button("Stop", ImVec2(70, 26))) g_app.engine.stop_analysis();
            } else {
                if (ImGui::Button("Analyze", ImVec2(80, 26))) g_app.engine.analyze_fen(g_app.build_fen(), g_app.settings);
            }
            ImGui::SameLine();
            if (ImGui::Checkbox("Auto", &g_app.settings.auto_analyze)) g_app.settings.save();
            ImGui::SameLine();
            ImGui::Checkbox("Reply arrow", &g_app.show_reply_arrow);
        } else {
            if (ImGui::Button("Setup Stockfish in Settings", ImVec2(-1, 28))) g_app.tab = TabPage::Settings;
        }

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();
        if (snap.lines.empty()) {
            ImGui::TextDisabled("Waiting for engine output...");
        } else {
            for (size_t i = 0; i < snap.lines.size() && i < 3; ++i) {
                const auto& pv = snap.lines[i];
                std::string ev = format_eval(pv);
                ImVec4 c = pv.is_mate
                    ? ImVec4(0.96f, 0.62f, 0.04f, 1.0f)
                    : (pv.score_cp >= 0 ? ImVec4(0.13f, 0.77f, 0.37f, 1.0f) : ImVec4(0.95f, 0.39f, 0.39f, 1.0f));
                if (g_app.font_mono) ImGui::PushFont(g_app.font_mono);
                ImGui::TextColored(c, "%6s", ev.c_str());
                ImGui::SameLine(0, 8);
                ImGui::TextUnformatted(pv.pv_text.c_str());
                if (g_app.font_mono) ImGui::PopFont();
            }
        }
    }
    ImGui::EndChild();

    ImGui::Spacing();

    // Card: Piece Palette (auto-height so BOTH rows are 100% visible!)
    ImGui::BeginChild("##card_palette", ImVec2(cw, 0), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY);
    {
        if (g_app.font_bold) ImGui::PushFont(g_app.font_bold);
        ImGui::Text("Piece Palette");
        if (g_app.font_bold) ImGui::PopFont();
        float p_inner = ImGui::GetContentRegionAvail().x;
        ImGui::SameLine(p_inner - 122);
        bool mv = (g_app.selected_palette == -1);
        if (mv) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.35f, 0.22f, 1.0f));
        if (ImGui::Button("Move", ImVec2(58, 22))) g_app.selected_palette = -1;
        if (mv) ImGui::PopStyleColor();
        ImGui::SameLine(0, 6);
        bool er = (g_app.selected_palette == 0);
        if (er) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.45f, 0.16f, 0.16f, 1.0f));
        if (ImGui::Button("Erase", ImVec2(58, 22))) g_app.selected_palette = 0;
        if (er) ImGui::PopStyleColor();

        ImGui::Spacing();
        float btn_s = std::floor((p_inner - 5 * 6.0f) / 6.0f);
        btn_s = std::clamp(btn_s, 36.0f, 52.0f);
        for (int row = 0; row < 2; ++row) {
            for (int col = 0; col < 6; ++col) {
                int pc = row * 6 + col + 1;
                if (col > 0) ImGui::SameLine(0, 6);
                bool sel = (g_app.selected_palette == pc);
                if (sel) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.35f, 0.22f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.13f, 0.77f, 0.37f, 1.0f));
                }
                ImGui::PushID(pc);
                ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(3, 3));
                auto* tex = g_app.piece_tex[pc];
                if (ImGui::ImageButton("##p", (ImTextureID)(uintptr_t)tex, ImVec2(btn_s - 6, btn_s - 6))) {
                    g_app.selected_palette = sel ? -1 : pc;
                }
                ImGui::PopStyleVar();
                ImGui::PopID();
                if (sel) ImGui::PopStyleColor(2);
            }
        }
    }
    ImGui::EndChild();

    ImGui::Spacing();

    // Card: Position & FEN (auto-height + proper button widths — zero clipping!)
    ImGui::BeginChild("##card_pos", ImVec2(cw, 0), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY);
    {
        if (g_app.font_bold) ImGui::PushFont(g_app.font_bold);
        ImGui::Text("Position & FEN");
        if (g_app.font_bold) ImGui::PopFont();
        ImGui::Spacing();

        float row_w = ImGui::GetContentRegionAvail().x;
        if (ImGui::Button(g_app.white_to_move ? "Turn: White" : "Turn: Black", ImVec2(row_w * 0.36f, 28))) {
            g_app.white_to_move = !g_app.white_to_move;
            g_app.sync_fen_buf();
            g_app.on_position_changed();
        }
        ImGui::SameLine(0, 6);
        float sb = (row_w - row_w * 0.36f - 18.0f) / 3.0f;
        if (ImGui::Button("Flip", ImVec2(sb, 28))) g_app.flip_board = !g_app.flip_board;
        ImGui::SameLine(0, 6);
        if (ImGui::Button("Start", ImVec2(sb, 28))) g_app.reset_start_position();
        ImGui::SameLine(0, 6);
        if (ImGui::Button("Clear", ImVec2(sb, 28))) g_app.clear_board();

        bool c_changed = false;
        c_changed |= ImGui::Checkbox("K", &g_app.castle_K); ImGui::SameLine();
        c_changed |= ImGui::Checkbox("Q", &g_app.castle_Q); ImGui::SameLine();
        c_changed |= ImGui::Checkbox("k", &g_app.castle_k); ImGui::SameLine();
        c_changed |= ImGui::Checkbox("q", &g_app.castle_q); ImGui::SameLine(0, 14);
        ImGui::Checkbox("Strict rules", &g_app.strict_rules);
        if (c_changed) {
            g_app.sync_fen_buf();
            g_app.on_position_changed();
        }

        const float set_w = 46.0f;
        const float copy_w = 54.0f;
        float fen_w = ImGui::GetContentRegionAvail().x - set_w - copy_w - 12.0f;
        if (g_app.font_mono) ImGui::PushFont(g_app.font_mono);
        ImGui::SetNextItemWidth(std::max(100.0f, fen_w));
        ImGui::InputText("##fen", g_app.fen_buf, sizeof(g_app.fen_buf));
        if (g_app.font_mono) ImGui::PopFont();
        ImGui::SameLine(0, 6);
        if (ImGui::Button("Set", ImVec2(set_w, 28))) {
            if (!g_app.apply_fen(g_app.fen_buf)) g_app.set_toast("Invalid FEN string");
        }
        ImGui::SameLine(0, 6);
        if (ImGui::Button("Copy", ImVec2(copy_w, 28))) {
            ImGui::SetClipboardText(g_app.build_fen().c_str());
            g_app.set_toast("FEN copied");
        }
    }
    ImGui::EndChild();

    ImGui::PopStyleVar(); // WindowPadding
    ImGui::EndChild();    // ##right_col
}

static void draw_import_modal() {
    if (g_app.open_import_modal) {
        ImGui::OpenPopup("Import from Screenshot");
        g_app.open_import_modal = false;
    }
    ImGui::SetNextWindowSize(ImVec2(480, 0), ImGuiCond_Always);
    ImVec2 center = ImGui::GetMainViewport()->GetCenter();
    ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("Import from Screenshot", nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove)) {
        ImGui::TextDisabled("Paste or load any 2D chessboard screenshot, then pick who plays next.");
        ImGui::Spacing();

        if (primary_button("Paste from Clipboard (Ctrl+V)", ImVec2(240, 34))) {
            std::vector<uint8_t> rgb;
            int w = 0, h = 0;
            if (load_clipboard_rgb(rgb, w, h)) g_app.set_screenshot_rgb(std::move(rgb), w, h, "clipboard");
            else g_app.set_toast("No image found in clipboard");
        }
        ImGui::SameLine();
        if (ImGui::Button("Open File...", ImVec2(140, 34))) {
            std::string p = open_file_dialog(L"Images (*.png;*.jpg;*.jpeg;*.bmp)\0*.png;*.jpg;*.jpeg;*.bmp\0All Files\0*.*\0",
                                             L"Open Chessboard Screenshot");
            if (!p.empty()) g_app.import_image_file(p);
        }

        if (g_app.has_scan_conf) {
            ImGui::Spacing();
            ImGui::TextColored(ImVec4(0.13f, 0.77f, 0.37f, 1.0f),
                               "Detected! Mean confidence: %.1f%% (min %.1f%%)",
                               g_app.scan_mean_conf * 100.0f, g_app.scan_min_conf * 100.0f);
        }

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();

        if (g_app.font_bold) ImGui::PushFont(g_app.font_bold);
        ImGui::Text("Who plays next?");
        if (g_app.font_bold) ImGui::PopFont();
        ImGui::Spacing();

        bool w_turn = g_app.white_to_move;
        if (w_turn) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.96f, 0.96f, 0.97f, 1.0f));
        if (w_turn) ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.05f, 0.05f, 0.07f, 1.0f));
        if (ImGui::Button("White to move", ImVec2(160, 34))) {
            g_app.white_to_move = true;
            g_app.sync_fen_buf();
            g_app.on_position_changed();
        }
        if (w_turn) ImGui::PopStyleColor(2);

        ImGui::SameLine();
        bool b_turn = !g_app.white_to_move;
        if (b_turn) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.96f, 0.96f, 0.97f, 1.0f));
        if (b_turn) ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.05f, 0.05f, 0.07f, 1.0f));
        if (ImGui::Button("Black to move", ImVec2(160, 34))) {
            g_app.white_to_move = false;
            g_app.sync_fen_buf();
            g_app.on_position_changed();
        }
        if (b_turn) ImGui::PopStyleColor(2);

        ImGui::Spacing();
        if (ImGui::Checkbox("Flip board (Black at bottom)", &g_app.flip_board)) {
            if (g_app.screenshot_tex) g_app.run_classifier_on_crop(false);
        }
        if (g_app.screenshot_tex) {
            ImGui::SameLine(0, 20);
            if (ImGui::Button("Adjust Crop Box", ImVec2(130, 26))) {
                g_app.tab = TabPage::Import;
                ImGui::CloseCurrentPopup();
            }
        }

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();
        if (primary_button("Done & Analyze", ImVec2(150, 34))) {
            g_app.sync_fen_buf();
            g_app.on_position_changed();
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(90, 34))) {
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

static void draw_import_tab() {
    ImGui::BeginChild("##import_page", ImVec2(0, 0), true);
    if (g_app.font_bold) ImGui::PushFont(g_app.font_bold);
    ImGui::Text("Board Detection & Manual Crop");
    if (g_app.font_bold) ImGui::PopFont();
    ImGui::SameLine(0, 16);
    if (primary_button("Paste (Ctrl+V)", ImVec2(120, 28))) {
        std::vector<uint8_t> rgb;
        int w = 0, h = 0;
        if (load_clipboard_rgb(rgb, w, h)) g_app.set_screenshot_rgb(std::move(rgb), w, h, "clipboard");
        else g_app.set_toast("No image found in clipboard");
    }
    ImGui::SameLine();
    if (ImGui::Button("Open Image...", ImVec2(110, 28))) {
        std::string p = open_file_dialog(L"Images (*.png;*.jpg;*.jpeg;*.bmp)\0*.png;*.jpg;*.jpeg;*.bmp\0All Files\0*.*\0",
                                         L"Open Chessboard Screenshot");
        if (!p.empty()) g_app.import_image_file(p);
    }
    ImGui::SameLine();
    if (g_app.screenshot_tex && primary_button("Re-Scan & Use Board", ImVec2(150, 28))) {
        g_app.run_classifier_on_crop(true);
    }
    ImGui::SameLine();
    if (g_app.screenshot_tex && ImGui::Button("Auto Detect", ImVec2(96, 28))) {
        g_app.crop_rect = chess_vision::detect_chessboard_rgb(
            g_app.screenshot_rgb.data(), g_app.screenshot_w, g_app.screenshot_h);
    }
    ImGui::TextDisabled("%s  (Drag green box or corners to adjust manually)", g_app.import_status.c_str());
    ImGui::Separator();
    ImGui::Spacing();

    if (!g_app.screenshot_tex) {
        ImGui::TextDisabled("No screenshot loaded yet. Press Ctrl+V, drop a file onto this window, or click Open Image.");
        ImGui::EndChild();
        return;
    }

    ImVec2 avail = ImGui::GetContentRegionAvail();
    float scale = std::min(avail.x / g_app.screenshot_w, avail.y / g_app.screenshot_h);
    scale = std::min(scale, 2.0f);
    float disp_w = g_app.screenshot_w * scale;
    float disp_h = g_app.screenshot_h * scale;
    ImVec2 img_pos = ImGui::GetCursorScreenPos();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddImage((ImTextureID)(uintptr_t)g_app.screenshot_tex, img_pos,
                 ImVec2(img_pos.x + disp_w, img_pos.y + disp_h));

    // Overlay crop rect + 8x8 grid
    ImVec2 r0(img_pos.x + g_app.crop_rect.x * scale, img_pos.y + g_app.crop_rect.y * scale);
    ImVec2 r1(r0.x + g_app.crop_rect.width * scale, r0.y + g_app.crop_rect.height * scale);
    for (int i = 1; i < 8; ++i) {
        float fx = r0.x + (r1.x - r0.x) * (i / 8.0f);
        float fy = r0.y + (r1.y - r0.y) * (i / 8.0f);
        dl->AddLine(ImVec2(fx, r0.y), ImVec2(fx, r1.y), IM_COL32(34, 197, 94, 140), 1.0f);
        dl->AddLine(ImVec2(r0.x, fy), ImVec2(r1.x, fy), IM_COL32(34, 197, 94, 140), 1.0f);
    }
    dl->AddRect(r0, r1, IM_COL32(34, 197, 94, 255), 0.0f, 0, 2.5f);
    ImVec2 corners[4] = {r0, ImVec2(r1.x, r0.y), ImVec2(r0.x, r1.y), r1};
    for (auto& pt : corners) dl->AddCircleFilled(pt, 7.0f, IM_COL32(34, 197, 94, 255));

    ImGui::InvisibleButton("##crop_canvas", ImVec2(disp_w, disp_h));
    ImVec2 mp = ImGui::GetMousePos();
    if (ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        auto dist2 = [](ImVec2 a, ImVec2 b) { return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y); };
        g_app.crop_drag_mode = 0;
        for (int i = 0; i < 4; ++i) {
            if (dist2(mp, corners[i]) < 16.0f * 16.0f) {
                g_app.crop_drag_mode = i + 2;
                break;
            }
        }
        if (g_app.crop_drag_mode == 0 && mp.x >= r0.x && mp.x <= r1.x && mp.y >= r0.y && mp.y <= r1.y) {
            g_app.crop_drag_mode = 1;
        }
        g_app.crop_drag_anchor = mp;
        g_app.crop_drag_start = g_app.crop_rect;
    }
    if (g_app.crop_drag_mode != 0) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            float dx = (mp.x - g_app.crop_drag_anchor.x) / scale;
            float dy = (mp.y - g_app.crop_drag_anchor.y) / scale;
            BoardRect nr = g_app.crop_drag_start;
            if (g_app.crop_drag_mode == 1) {
                nr.x += dx;
                nr.y += dy;
            } else if (g_app.crop_drag_mode == 2) {
                nr.x += dx; nr.y += dy; nr.width -= dx; nr.height -= dy;
            } else if (g_app.crop_drag_mode == 3) {
                nr.y += dy; nr.width += dx; nr.height -= dy;
            } else if (g_app.crop_drag_mode == 4) {
                nr.x += dx; nr.width -= dx; nr.height += dy;
            } else if (g_app.crop_drag_mode == 5) {
                nr.width += dx; nr.height += dy;
            }
            if (nr.width >= 64 && nr.height >= 64) {
                nr.x = std::clamp(nr.x, 0.0f, float(g_app.screenshot_w - 64));
                nr.y = std::clamp(nr.y, 0.0f, float(g_app.screenshot_h - 64));
                nr.width = std::clamp(nr.width, 64.0f, float(g_app.screenshot_w) - nr.x);
                nr.height = std::clamp(nr.height, 64.0f, float(g_app.screenshot_h) - nr.y);
                g_app.crop_rect = nr;
            }
        } else {
            g_app.crop_drag_mode = 0;
        }
    }
    ImGui::EndChild();
}

static void draw_settings_tab() {
    ImGui::BeginChild("##settings_page", ImVec2(0, 0), true);
    if (g_app.font_bold) ImGui::PushFont(g_app.font_bold);
    ImGui::Text("Settings · Stockfish Engine");
    if (g_app.font_bold) ImGui::PopFont();
    ImGui::TextDisabled("Everything runs locally. The 2D piece recognition AI (825 KB) is built into this executable.");
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    ImGui::Text("Detected CPU instruction set: %s", StockfishEngine::detect_cpu_flavor().c_str());
    ImGui::Spacing();

    ImGui::Text("Stockfish executable path:");
    ImGui::SetNextItemWidth(520);
    ImGui::InputText("##sf_path", g_app.sf_path_buf, sizeof(g_app.sf_path_buf));
    ImGui::SameLine();
    if (ImGui::Button("Browse...", ImVec2(90, 28))) {
        std::string p = open_file_dialog(L"Stockfish Executable (*.exe)\0*.exe\0All Files\0*.*\0",
                                         L"Select stockfish.exe");
        if (!p.empty()) {
            std::snprintf(g_app.sf_path_buf, sizeof(g_app.sf_path_buf), "%s", p.c_str());
            g_app.settings.stockfish_path = p;
            g_app.settings.save();
            if (g_app.engine.start(p)) {
                g_app.set_toast("Stockfish started");
                g_app.on_position_changed();
            }
        }
    }

    ImGui::Spacing();
    ImGui::Text("Download directory (for auto-download):");
    ImGui::SetNextItemWidth(520);
    ImGui::InputText("##eng_dir", g_app.engine_dir_buf, sizeof(g_app.engine_dir_buf));
    ImGui::SameLine();
    if (ImGui::Button("Folder...", ImVec2(90, 28))) {
        std::string d = pick_folder_dialog(L"Choose folder to download Stockfish into");
        if (!d.empty()) {
            std::snprintf(g_app.engine_dir_buf, sizeof(g_app.engine_dir_buf), "%s", d.c_str());
            g_app.settings.engine_dir = d;
            g_app.settings.save();
        }
    }

    ImGui::Spacing();
    bool dl = g_app.engine.is_downloading();
    if (dl) {
        ImGui::BeginDisabled();
        primary_button("Downloading...", ImVec2(220, 34));
        ImGui::EndDisabled();
    } else {
        if (primary_button("Download Latest Stockfish", ImVec2(220, 34))) {
            g_app.settings.engine_dir = g_app.engine_dir_buf;
            g_app.settings.save();
            g_app.engine.start_download(g_app.settings.engine_dir);
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Start / Reload Engine", ImVec2(170, 34))) {
        g_app.settings.stockfish_path = g_app.sf_path_buf;
        g_app.settings.save();
        if (g_app.engine.start(g_app.settings.stockfish_path)) {
            g_app.set_toast("Stockfish loaded");
            g_app.on_position_changed();
        } else {
            g_app.set_toast("Failed to start Stockfish");
        }
    }

    std::string dl_st = g_app.engine.get_download_status();
    if (!dl_st.empty()) {
        ImGui::Spacing();
        ImGui::TextColored(dl_st.rfind("Error", 0) == 0 ? ImVec4(0.95f, 0.35f, 0.35f, 1.0f)
                                                         : ImVec4(0.13f, 0.77f, 0.37f, 1.0f),
                           "%s", dl_st.c_str());
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    if (g_app.font_bold) ImGui::PushFont(g_app.font_bold);
    ImGui::Text("Search Parameters");
    if (g_app.font_bold) ImGui::PopFont();
    ImGui::Spacing();

    ImGui::SetNextItemWidth(340);
    ImGui::SliderInt("Search Depth", &g_app.settings.depth, 6, 32);
    ImGui::SetNextItemWidth(340);
    ImGui::SliderInt("Move Time ms (0 = depth)", &g_app.settings.movetime_ms, 0, 15000);
    ImGui::SetNextItemWidth(340);
    ImGui::SliderInt("Threads", &g_app.settings.threads, 1, 16);
    ImGui::SetNextItemWidth(340);
    ImGui::SliderInt("Hash (MB)", &g_app.settings.hash_mb, 16, 2048);
    ImGui::SetNextItemWidth(340);
    ImGui::SliderInt("MultiPV Lines", &g_app.settings.multipv, 1, 5);
    ImGui::Checkbox("Auto-analyze on board change or screenshot scan", &g_app.settings.auto_analyze);
    ImGui::Spacing();
    if (primary_button("Save Settings", ImVec2(140, 32))) {
        g_app.settings.stockfish_path = g_app.sf_path_buf;
        g_app.settings.engine_dir = g_app.engine_dir_buf;
        g_app.settings.save();
        g_app.set_toast("Settings saved");
    }

    ImGui::EndChild();
}

// ---------------- DX11 Boilerplate ----------------
static void CreateRenderTarget() {
    ID3D11Texture2D* pBackBuffer = nullptr;
    g_pSwapChain->GetBuffer(0, IID_PPV_ARGS(&pBackBuffer));
    g_pd3dDevice->CreateRenderTargetView(pBackBuffer, nullptr, &g_mainRenderTargetView);
    pBackBuffer->Release();
}

static void CleanupRenderTarget() {
    if (g_mainRenderTargetView) {
        g_mainRenderTargetView->Release();
        g_mainRenderTargetView = nullptr;
    }
}

static bool CreateDeviceD3D(HWND hWnd) {
    DXGI_SWAP_CHAIN_DESC sd{};
    sd.BufferCount = 2;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferDesc.RefreshRate.Numerator = 60;
    sd.BufferDesc.RefreshRate.Denominator = 1;
    sd.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hWnd;
    sd.SampleDesc.Count = 1;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;

    D3D_FEATURE_LEVEL featureLevel;
    const D3D_FEATURE_LEVEL levels[2] = {D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0};
    HRESULT res = D3D11CreateDeviceAndSwapChain(
        nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, 2, D3D11_SDK_VERSION,
        &sd, &g_pSwapChain, &g_pd3dDevice, &featureLevel, &g_pd3dDeviceContext);
    if (res == DXGI_ERROR_UNSUPPORTED) {
        res = D3D11CreateDeviceAndSwapChain(
            nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, levels, 2, D3D11_SDK_VERSION,
            &sd, &g_pSwapChain, &g_pd3dDevice, &featureLevel, &g_pd3dDeviceContext);
    }
    if (res != S_OK) return false;
    CreateRenderTarget();
    return true;
}

static void CleanupDeviceD3D() {
    CleanupRenderTarget();
    if (g_pSwapChain) { g_pSwapChain->Release(); g_pSwapChain = nullptr; }
    if (g_pd3dDeviceContext) { g_pd3dDeviceContext->Release(); g_pd3dDeviceContext = nullptr; }
    if (g_pd3dDevice) { g_pd3dDevice->Release(); g_pd3dDevice = nullptr; }
}

static LRESULT WINAPI WndProc(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (ImGui_ImplWin32_WndProcHandler(hWnd, msg, wParam, lParam)) return true;
    switch (msg) {
        case WM_DROPFILES: {
            HDROP hDrop = reinterpret_cast<HDROP>(wParam);
            wchar_t path[MAX_PATH] = {};
            if (DragQueryFileW(hDrop, 0, path, MAX_PATH)) {
                g_app.import_image_file(wide_to_utf8(path));
            }
            DragFinish(hDrop);
            return 0;
        }
        case WM_SIZE:
            if (g_pd3dDevice && wParam != SIZE_MINIMIZED) {
                CleanupRenderTarget();
                g_pSwapChain->ResizeBuffers(0, (UINT)LOWORD(lParam), (UINT)HIWORD(lParam), DXGI_FORMAT_UNKNOWN, 0);
                CreateRenderTarget();
            }
            return 0;
        case WM_SYSCOMMAND:
            if ((wParam & 0xfff0) == SC_KEYMENU) return 0;
            break;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hWnd, msg, wParam, lParam);
}

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE, LPSTR, int) {
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_CLASSDC;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInstance;
    wc.lpszClassName = L"ChessSolverWindow";
    RegisterClassExW(&wc);

    g_hwnd = CreateWindowW(wc.lpszClassName, L"Chess Solver", WS_OVERLAPPEDWINDOW,
                           100, 60, 1220, 840, nullptr, nullptr, wc.hInstance, nullptr);
    {
        // Immersive dark Windows titlebar matching shadcn/ui theme
        BOOL dark_mode = TRUE;
        DwmSetWindowAttribute(g_hwnd, 20 /*DWMWA_USE_IMMERSIVE_DARK_MODE*/, &dark_mode, sizeof(dark_mode));
    }
    DragAcceptFiles(g_hwnd, TRUE);

    if (!CreateDeviceD3D(g_hwnd)) {
        CleanupDeviceD3D();
        UnregisterClassW(wc.lpszClassName, wc.hInstance);
        return 1;
    }
    ShowWindow(g_hwnd, SW_SHOWDEFAULT);
    UpdateWindow(g_hwnd);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    apply_shadcn_theme();

    // Load crisp Windows fonts with Cyrillic support
    const ImWchar* cyr = io.Fonts->GetGlyphRangesCyrillic();
    if (std::filesystem::exists(R"(C:\Windows\Fonts\segoeui.ttf)")) {
        g_app.font_regular = io.Fonts->AddFontFromFileTTF(R"(C:\Windows\Fonts\segoeui.ttf)", 16.0f, nullptr, cyr);
    }
    if (std::filesystem::exists(R"(C:\Windows\Fonts\segoeuib.ttf)")) {
        g_app.font_bold = io.Fonts->AddFontFromFileTTF(R"(C:\Windows\Fonts\segoeuib.ttf)", 16.0f, nullptr, cyr);
        g_app.font_eval = io.Fonts->AddFontFromFileTTF(R"(C:\Windows\Fonts\segoeuib.ttf)", 28.0f);
    }
    if (std::filesystem::exists(R"(C:\Windows\Fonts\consola.ttf)")) {
        g_app.font_mono = io.Fonts->AddFontFromFileTTF(R"(C:\Windows\Fonts\consola.ttf)", 14.0f);
    }
    if (!g_app.font_regular) io.Fonts->AddFontDefault();

    ImGui_ImplWin32_Init(g_hwnd);
    ImGui_ImplDX11_Init(g_pd3dDevice, g_pd3dDeviceContext);

    // Load embedded CNN weights straight from EXE resource
    {
        const uint8_t* ptr = nullptr;
        size_t sz = 0;
        if (load_rcdata(IDR_CNN_WEIGHTS, ptr, sz)) {
            g_app.classifier.load_from_memory(ptr, sz);
        }
    }
    // Load embedded 12 piece PNGs straight from EXE resource
    for (int i = 0; i < 12; ++i) {
        const uint8_t* ptr = nullptr;
        size_t sz = 0;
        if (load_rcdata(IDR_PIECE_WP + i, ptr, sz)) {
            int w = 0, h = 0, ch = 0;
            uint8_t* rgba = stbi_load_from_memory(ptr, static_cast<int>(sz), &w, &h, &ch, 4);
            if (rgba) {
                g_app.piece_tex[i + 1] = create_texture_rgba(rgba, w, h);
                stbi_image_free(rgba);
            }
        }
    }

    // Load settings & auto-start Stockfish if configured
    g_app.settings.load();
    std::snprintf(g_app.sf_path_buf, sizeof(g_app.sf_path_buf), "%s", g_app.settings.stockfish_path.c_str());
    std::snprintf(g_app.engine_dir_buf, sizeof(g_app.engine_dir_buf), "%s", g_app.settings.engine_dir.c_str());
    g_app.reset_start_position();
    if (!g_app.settings.stockfish_path.empty()) {
        g_app.engine.start(g_app.settings.stockfish_path);
        g_app.on_position_changed();
    }

    bool done = false;
    while (!done) {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0U, 0U, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (msg.message == WM_QUIT) done = true;
        }
        if (done) break;

        // Check if Stockfish download completed
        std::string downloaded_exe;
        if (g_app.engine.consume_downloaded_path(downloaded_exe)) {
            g_app.settings.stockfish_path = downloaded_exe;
            std::snprintf(g_app.sf_path_buf, sizeof(g_app.sf_path_buf), "%s", downloaded_exe.c_str());
            g_app.settings.save();
            if (g_app.engine.start(downloaded_exe)) {
                g_app.set_toast("Stockfish installed and ready!");
                g_app.on_position_changed();
            }
        }

        ImGui_ImplDX11_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();

        // Global Ctrl+V screenshot paste shortcut (when not typing in a text box)
        if (!io.WantTextInput && io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_V, false)) {
            std::vector<uint8_t> rgb;
            int w = 0, h = 0;
            if (load_clipboard_rgb(rgb, w, h)) {
                g_app.set_screenshot_rgb(std::move(rgb), w, h, "clipboard");
            }
        }

        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::Begin("##main", nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                     ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                     ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollbar);

        draw_top_bar();
        ImGui::Spacing();

        EngineSnapshot snap = g_app.engine.get_snapshot();
        if (g_app.tab == TabPage::Board) draw_board_tab(snap);
        else if (g_app.tab == TabPage::Import) draw_import_tab();
        else draw_settings_tab();

        draw_import_modal();

        // Toast notification (bottom-right)
        if (!g_app.toast_msg.empty() && ImGui::GetTime() < g_app.toast_until) {
            ImVec2 tsz = ImGui::CalcTextSize(g_app.toast_msg.c_str());
            ImVec2 p1(io.DisplaySize.x - 24, io.DisplaySize.y - 22);
            ImVec2 p0(p1.x - tsz.x - 28, p1.y - 36);
            ImDrawList* fdl = ImGui::GetForegroundDrawList();
            fdl->AddRectFilled(p0, p1, IM_COL32(24, 24, 27, 245), 8.0f);
            fdl->AddRect(p0, p1, IM_COL32(63, 63, 70, 255), 8.0f);
            fdl->AddText(ImVec2(p0.x + 14, p0.y + 9), IM_COL32(250, 250, 250, 255), g_app.toast_msg.c_str());
        }

        ImGui::End();

        ImGui::Render();
        const float clear_col[4] = {0.035f, 0.035f, 0.043f, 1.0f};
        g_pd3dDeviceContext->OMSetRenderTargets(1, &g_mainRenderTargetView, nullptr);
        g_pd3dDeviceContext->ClearRenderTargetView(g_mainRenderTargetView, clear_col);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
        g_pSwapChain->Present(1, 0);
    }

    g_app.engine.stop();
    for (auto* t : g_app.piece_tex) if (t) t->Release();
    if (g_app.screenshot_tex) g_app.screenshot_tex->Release();

    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    CleanupDeviceD3D();
    DestroyWindow(g_hwnd);
    UnregisterClassW(wc.lpszClassName, wc.hInstance);
    return 0;
}
