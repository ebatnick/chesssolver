#include "stockfish_engine.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winhttp.h>
#include <shlobj.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace {

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), &w[0], n);
    return w;
}

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

bool winhttp_get_to_string(const std::wstring& url, std::string& out_body) {
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    wchar_t host[256] = {}, path[1024] = {};
    uc.lpszHostName = host;
    uc.dwHostNameLength = 255;
    uc.lpszUrlPath = path;
    uc.dwUrlPathLength = 1023;
    if (!WinHttpCrackUrl(url.c_str(), 0, 0, &uc)) return false;

    HINTERNET hSession = WinHttpOpen(L"ChessSolver/1.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                     WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) return false;
    HINTERNET hConnect = WinHttpConnect(hSession, host, uc.nPort, 0);
    if (!hConnect) {
        WinHttpCloseHandle(hSession);
        return false;
    }
    DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    HINTERNET hRequest = WinHttpOpenRequest(hConnect, L"GET", path, nullptr,
                                            WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!hRequest) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return false;
    }
    DWORD redir = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
    WinHttpSetOption(hRequest, WINHTTP_OPTION_REDIRECT_POLICY, &redir, sizeof(redir));
    std::wstring hdr = L"User-Agent: ChessSolver/1.0\r\nAccept: application/vnd.github+json\r\n";
    BOOL ok = WinHttpSendRequest(hRequest, hdr.c_str(), (DWORD)hdr.size(),
                                 WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
              WinHttpReceiveResponse(hRequest, nullptr);
    out_body.clear();
    if (ok) {
        DWORD status = 0, sz = sizeof(status);
        WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &status, &sz, WINHTTP_NO_HEADER_INDEX);
        if (status >= 200 && status < 300) {
            DWORD avail = 0;
            while (WinHttpQueryDataAvailable(hRequest, &avail) && avail > 0) {
                size_t cur = out_body.size();
                out_body.resize(cur + avail);
                DWORD read = 0;
                if (!WinHttpReadData(hRequest, &out_body[cur], avail, &read)) {
                    ok = FALSE;
                    break;
                }
                out_body.resize(cur + read);
            }
        } else {
            ok = FALSE;
        }
    }
    WinHttpCloseHandle(hRequest);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    return ok == TRUE;
}

template <typename ProgressFn>
bool winhttp_download_file(const std::wstring& url, const std::wstring& dest_path, ProgressFn on_prog) {
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    wchar_t host[256] = {}, path[2048] = {};
    uc.lpszHostName = host;
    uc.dwHostNameLength = 255;
    uc.lpszUrlPath = path;
    uc.dwUrlPathLength = 2047;
    if (!WinHttpCrackUrl(url.c_str(), 0, 0, &uc)) return false;

    HINTERNET hSession = WinHttpOpen(L"ChessSolver/1.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                     WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) return false;
    WinHttpSetTimeouts(hSession, 15000, 15000, 30000, 60000);
    HINTERNET hConnect = WinHttpConnect(hSession, host, uc.nPort, 0);
    if (!hConnect) {
        WinHttpCloseHandle(hSession);
        return false;
    }
    DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    HINTERNET hRequest = WinHttpOpenRequest(hConnect, L"GET", path, nullptr,
                                            WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!hRequest) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return false;
    }
    DWORD redir = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
    WinHttpSetOption(hRequest, WINHTTP_OPTION_REDIRECT_POLICY, &redir, sizeof(redir));
    std::wstring hdr = L"User-Agent: ChessSolver/1.0\r\n";
    bool ok = false;
    if (WinHttpSendRequest(hRequest, hdr.c_str(), (DWORD)hdr.size(), WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
        WinHttpReceiveResponse(hRequest, nullptr)) {
        DWORD status = 0, ssz = sizeof(status);
        WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &status, &ssz, WINHTTP_NO_HEADER_INDEX);
        DWORD total_len = 0, lsz = sizeof(total_len);
        WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_CONTENT_LENGTH | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &total_len, &lsz, WINHTTP_NO_HEADER_INDEX);
        if (status >= 200 && status < 300) {
            HANDLE hFile = CreateFileW(dest_path.c_str(), GENERIC_WRITE, 0, nullptr,
                                       CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (hFile != INVALID_HANDLE_VALUE) {
                std::vector<char> buf(65536);
                uint64_t got = 0;
                ok = true;
                for (;;) {
                    DWORD avail = 0;
                    if (!WinHttpQueryDataAvailable(hRequest, &avail)) {
                        ok = false;
                        break;
                    }
                    if (avail == 0) break;
                    DWORD to_read = std::min<DWORD>(avail, (DWORD)buf.size());
                    DWORD read = 0;
                    if (!WinHttpReadData(hRequest, buf.data(), to_read, &read)) {
                        ok = false;
                        break;
                    }
                    if (read == 0) break;
                    DWORD written = 0;
                    if (!WriteFile(hFile, buf.data(), read, &written, nullptr) || written != read) {
                        ok = false;
                        break;
                    }
                    got += read;
                    on_prog(got, (uint64_t)total_len);
                }
                CloseHandle(hFile);
            }
        }
    }
    WinHttpCloseHandle(hRequest);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    return ok;
}

// Extract "browser_download_url" values from GitHub release JSON (simple, zero-dependency parser).
std::vector<std::string> extract_download_urls(const std::string& json) {
    std::vector<std::string> urls;
    const std::string key = "\"browser_download_url\"";
    size_t pos = 0;
    while ((pos = json.find(key, pos)) != std::string::npos) {
        pos = json.find(':', pos + key.size());
        if (pos == std::string::npos) break;
        size_t q1 = json.find('"', pos + 1);
        if (q1 == std::string::npos) break;
        size_t q2 = json.find('"', q1 + 1);
        if (q2 == std::string::npos) break;
        urls.push_back(json.substr(q1 + 1, q2 - q1 - 1));
        pos = q2 + 1;
    }
    return urls;
}

std::string pick_best_stockfish_url(const std::vector<std::string>& urls, const std::string& cpu_flavor) {
    auto match = [&](const std::string& token) -> std::string {
        for (const auto& u : urls) {
            if (u.find("win") != std::string::npos &&
                u.find(".zip") != std::string::npos &&
                u.find(token) != std::string::npos) {
                return u;
            }
        }
        return {};
    };
    if (cpu_flavor == "avx2") {
        if (auto u = match("x86-64-avx2"); !u.empty()) return u;
    }
    if (cpu_flavor == "avx2" || cpu_flavor == "sse41") {
        if (auto u = match("x86-64-sse41-popcnt"); !u.empty()) return u;
    }
    if (auto u = match("x86-64"); !u.empty()) return u;
    for (const auto& u : urls) {
        if (u.find("windows") != std::string::npos && u.find(".zip") != std::string::npos) return u;
    }
    return {};
}

} // namespace

// ---------------- AppSettings ----------------

std::string AppSettings::default_app_dir() {
    wchar_t path[MAX_PATH] = {};
    if (SUCCEEDED(SHGetFolderPathW(nullptr, CSIDL_APPDATA, nullptr, 0, path))) {
        return wide_to_utf8(std::wstring(path) + L"\\ChessSolver");
    }
    return ".";
}

std::string AppSettings::default_engine_dir() {
    return default_app_dir() + "\\engines";
}

std::string AppSettings::settings_file_path() {
    return default_app_dir() + "\\settings.ini";
}

void AppSettings::load() {
    engine_dir = default_engine_dir();
    std::ifstream ifs(settings_file_path());
    if (!ifs) return;
    std::string line;
    while (std::getline(ifs, line)) {
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq);
        std::string v = line.substr(eq + 1);
        try {
            if (k == "stockfish_path") stockfish_path = v;
            else if (k == "engine_dir" && !v.empty()) engine_dir = v;
            else if (k == "depth") depth = std::clamp(std::stoi(v), 5, 40);
            else if (k == "movetime_ms") movetime_ms = std::clamp(std::stoi(v), 0, 60000);
            else if (k == "threads") threads = std::clamp(std::stoi(v), 1, 32);
            else if (k == "hash_mb") hash_mb = std::clamp(std::stoi(v), 16, 4096);
            else if (k == "multipv") multipv = std::clamp(std::stoi(v), 1, 5);
            else if (k == "auto_analyze") auto_analyze = (v == "1" || v == "true");
        } catch (...) {
        }
    }
}

void AppSettings::save() const {
    fs::create_directories(default_app_dir());
    std::ofstream ofs(settings_file_path(), std::ios::trunc);
    if (!ofs) return;
    ofs << "stockfish_path=" << stockfish_path << "\n";
    ofs << "engine_dir=" << engine_dir << "\n";
    ofs << "depth=" << depth << "\n";
    ofs << "movetime_ms=" << movetime_ms << "\n";
    ofs << "threads=" << threads << "\n";
    ofs << "hash_mb=" << hash_mb << "\n";
    ofs << "multipv=" << multipv << "\n";
    ofs << "auto_analyze=" << (auto_analyze ? 1 : 0) << "\n";
}

// ---------------- StockfishEngine ----------------

std::string StockfishEngine::detect_cpu_flavor() {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) return "avx2";
    if (__builtin_cpu_supports("sse4.1") && __builtin_cpu_supports("popcnt")) return "sse41";
#endif
    return "x86-64";
}

StockfishEngine::StockfishEngine() {
    snap_.status_text = "No engine loaded";
}

StockfishEngine::~StockfishEngine() {
    stop();
    if (dl_thread_.joinable()) dl_thread_.join();
}

bool StockfishEngine::start(const std::string& exe_path) {
    stop();
    if (exe_path.empty() || !fs::exists(fs::u8path(exe_path))) {
        std::lock_guard<std::mutex> lk(mutex_);
        snap_.running = false;
        snap_.status_text = "Engine file not found";
        return false;
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE in_read = nullptr, in_write = nullptr;
    HANDLE out_read = nullptr, out_write = nullptr;
    if (!CreatePipe(&in_read, &in_write, &sa, 0) ||
        !CreatePipe(&out_read, &out_write, &sa, 0)) {
        if (in_read) CloseHandle(in_read);
        if (in_write) CloseHandle(in_write);
        if (out_read) CloseHandle(out_read);
        if (out_write) CloseHandle(out_write);
        return false;
    }
    SetHandleInformation(in_write, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(out_read, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdInput = in_read;
    si.hStdOutput = out_write;
    si.hStdError = out_write;

    PROCESS_INFORMATION pi{};
    std::wstring cmd = L"\"" + utf8_to_wide(exe_path) + L"\"";
    BOOL ok = CreateProcessW(nullptr, &cmd[0], nullptr, nullptr, TRUE,
                             CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(in_read);
    CloseHandle(out_write);
    if (!ok) {
        CloseHandle(in_write);
        CloseHandle(out_read);
        std::lock_guard<std::mutex> lk(mutex_);
        snap_.status_text = "Failed to launch engine";
        return false;
    }
    CloseHandle(pi.hThread);

    proc_handle_ = pi.hProcess;
    stdin_write_ = in_write;
    stdout_read_ = out_read;
    exe_path_ = exe_path;
    last_threads_ = -1;
    last_hash_ = -1;
    last_multipv_ = -1;
    pending_bestmoves_.store(0);
    stopping_.store(false);
    running_.store(true);

    {
        std::lock_guard<std::mutex> lk(mutex_);
        snap_.running = true;
        snap_.analyzing = false;
        snap_.lines.clear();
        snap_.current_depth = 0;
        snap_.engine_name = fs::u8path(exe_path).stem().u8string();
        snap_.status_text = "Ready";
    }

    reader_thread_ = std::thread(&StockfishEngine::reader_loop, this);
    send_line("uci");
    send_line("isready");
    return true;
}

void StockfishEngine::stop() {
    stopping_.store(true);
    if (running_.load()) {
        send_line("quit");
    }
    running_.store(false);
    analyzing_.store(false);
    pending_bestmoves_.store(0);

    if (stdout_read_) {
        CloseHandle((HANDLE)stdout_read_);
        stdout_read_ = nullptr;
    }
    if (stdin_write_) {
        CloseHandle((HANDLE)stdin_write_);
        stdin_write_ = nullptr;
    }
    if (proc_handle_) {
        WaitForSingleObject((HANDLE)proc_handle_, 300);
        TerminateProcess((HANDLE)proc_handle_, 0);
        CloseHandle((HANDLE)proc_handle_);
        proc_handle_ = nullptr;
    }
    if (reader_thread_.joinable()) {
        reader_thread_.join();
    }
    std::lock_guard<std::mutex> lk(mutex_);
    snap_.running = false;
    snap_.analyzing = false;
}

void StockfishEngine::send_line(const std::string& line) {
    if (!stdin_write_) return;
    std::string full = line + "\n";
    DWORD written = 0;
    WriteFile((HANDLE)stdin_write_, full.data(), (DWORD)full.size(), &written, nullptr);
}

void StockfishEngine::stop_analysis() {
    if (!running_.load()) return;
    send_line("stop");
    analyzing_.store(false);
    std::lock_guard<std::mutex> lk(mutex_);
    snap_.analyzing = false;
    if (snap_.running) snap_.status_text = "Ready";
}

void StockfishEngine::analyze_fen(const std::string& fen, const AppSettings& cfg) {
    // Auto-recover if Stockfish exited unexpectedly (e.g. after an illegal sandbox position)
    if (!running_.load()) {
        if (!exe_path_.empty() && fs::exists(fs::u8path(exe_path_))) {
            if (!start(exe_path_)) return;
        } else {
            return;
        }
    }
    if (analyzing_.load()) {
        pending_bestmoves_.fetch_add(1);
        send_line("stop");
    }

    // Determine side to move from FEN field #2
    bool black_turn = false;
    size_t sp = fen.find(' ');
    if (sp != std::string::npos && sp + 1 < fen.size() && fen[sp + 1] == 'b') {
        black_turn = true;
    }
    side_is_black_.store(black_turn);

    {
        std::lock_guard<std::mutex> lk(mutex_);
        snap_.lines.clear();
        snap_.current_depth = 0;
        snap_.analyzed_fen = fen;
        snap_.analyzing = true;
        snap_.status_text = "Analyzing...";
    }
    analyzing_.store(true);

    int req_threads = std::clamp(cfg.threads, 1, 32);
    int req_hash = std::clamp(cfg.hash_mb, 16, 4096);
    int req_mpv = std::clamp(cfg.multipv, 1, 5);
    if (req_threads != last_threads_) {
        send_line("setoption name Threads value " + std::to_string(req_threads));
        last_threads_ = req_threads;
    }
    if (req_hash != last_hash_) {
        send_line("setoption name Hash value " + std::to_string(req_hash));
        last_hash_ = req_hash;
    }
    if (req_mpv != last_multipv_) {
        send_line("setoption name MultiPV value " + std::to_string(req_mpv));
        last_multipv_ = req_mpv;
    }
    send_line("position fen " + fen);
    if (cfg.movetime_ms > 0) {
        send_line("go movetime " + std::to_string(cfg.movetime_ms));
    } else {
        send_line("go depth " + std::to_string(std::clamp(cfg.depth, 5, 40)));
    }
}

void StockfishEngine::reader_loop() {
    std::string pending;
    char buf[4096];
    while (running_.load() && stdout_read_) {
        DWORD read = 0;
        if (!ReadFile((HANDLE)stdout_read_, buf, sizeof(buf) - 1, &read, nullptr) || read == 0) {
            break;
        }
        buf[read] = '\0';
        pending.append(buf, read);
        size_t nl = 0;
        while ((nl = pending.find('\n')) != std::string::npos) {
            std::string line = pending.substr(0, nl);
            pending.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("id name ", 0) == 0) {
                std::lock_guard<std::mutex> lk(mutex_);
                snap_.engine_name = line.substr(8);
            } else if (line.rfind("info ", 0) == 0) {
                parse_info_line(line);
            } else if (line.rfind("bestmove ", 0) == 0) {
                int stale = pending_bestmoves_.load();
                if (stale > 0) {
                    // Ignore bestmove from a previously canceled search
                    pending_bestmoves_.fetch_sub(1);
                } else {
                    analyzing_.store(false);
                    std::lock_guard<std::mutex> lk(mutex_);
                    snap_.analyzing = false;
                    snap_.status_text = (line.find("(none)") != std::string::npos) ? "No legal moves" : "Done";
                }
            }
        }
    }
    // If the engine exited unexpectedly, update state so the UI never stays in a zombie state
    if (!stopping_.load()) {
        running_.store(false);
        analyzing_.store(false);
        std::lock_guard<std::mutex> lk(mutex_);
        snap_.running = false;
        snap_.analyzing = false;
        snap_.status_text = "Engine exited (click Analyze to restart)";
    }
}

void StockfishEngine::parse_info_line(const std::string& line) {
    if (line.find(" pv ") == std::string::npos) return;
    std::istringstream iss(line);
    std::string tok;
    PVLine pv;
    bool has_score = false;
    while (iss >> tok) {
        if (tok == "depth") {
            iss >> pv.depth;
        } else if (tok == "multipv") {
            iss >> pv.multipv;
        } else if (tok == "nodes") {
            iss >> pv.nodes;
        } else if (tok == "nps") {
            iss >> pv.nps;
        } else if (tok == "score") {
            std::string type;
            int val = 0;
            iss >> type >> val;
            if (side_is_black_.load()) val = -val; // normalize to White's perspective
            if (type == "cp") {
                pv.is_mate = false;
                pv.score_cp = val;
                has_score = true;
            } else if (type == "mate") {
                pv.is_mate = true;
                pv.mate_in = val;
                has_score = true;
            }
        } else if (tok == "pv") {
            std::string m;
            std::ostringstream oss;
            int cnt = 0;
            while (iss >> m) {
                if (cnt == 0) pv.best_uci = m;
                else if (cnt == 1) pv.reply_uci = m;
                if (cnt < 8) {
                    if (cnt > 0) oss << ' ';
                    oss << m;
                }
                ++cnt;
            }
            pv.pv_text = oss.str();
            break;
        }
    }
    if (!has_score || pv.best_uci.empty()) return;

    std::lock_guard<std::mutex> lk(mutex_);
    if (pv.depth > snap_.current_depth) snap_.current_depth = pv.depth;
    bool updated = false;
    for (auto& existing : snap_.lines) {
        if (existing.multipv == pv.multipv) {
            existing = pv;
            updated = true;
            break;
        }
    }
    if (!updated) snap_.lines.push_back(pv);
    std::sort(snap_.lines.begin(), snap_.lines.end(),
              [](const PVLine& a, const PVLine& b) { return a.multipv < b.multipv; });
}

EngineSnapshot StockfishEngine::get_snapshot() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return snap_;
}

void StockfishEngine::start_download(const std::string& target_dir) {
    if (downloading_.load()) return;
    if (dl_thread_.joinable()) dl_thread_.join();
    downloading_.store(true);
    {
        std::lock_guard<std::mutex> lk(dl_mutex_);
        dl_status_ = "Checking latest Stockfish release on GitHub...";
        dl_has_result_ = false;
        dl_finished_path_.clear();
    }
    dl_thread_ = std::thread(&StockfishEngine::download_worker, this, target_dir);
}

std::string StockfishEngine::get_download_status() const {
    std::lock_guard<std::mutex> lk(dl_mutex_);
    return dl_status_;
}

bool StockfishEngine::consume_downloaded_path(std::string& out_path) {
    std::lock_guard<std::mutex> lk(dl_mutex_);
    if (!dl_has_result_) return false;
    out_path = dl_finished_path_;
    dl_has_result_ = false;
    return !out_path.empty();
}

void StockfishEngine::download_worker(std::string target_dir) {
    auto set_status = [&](const std::string& s) {
        std::lock_guard<std::mutex> lk(dl_mutex_);
        dl_status_ = s;
    };

    try {
        fs::create_directories(fs::u8path(target_dir));
        std::string json;
        if (!winhttp_get_to_string(L"https://api.github.com/repos/official-stockfish/Stockfish/releases/latest", json)) {
            set_status("Error: could not reach GitHub API.");
            downloading_.store(false);
            return;
        }
        auto urls = extract_download_urls(json);
        std::string flavor = detect_cpu_flavor();
        std::string url = pick_best_stockfish_url(urls, flavor);
        if (url.empty()) {
            set_status("Error: no Windows build found in latest release.");
            downloading_.store(false);
            return;
        }

        std::string zip_path = target_dir + "\\stockfish_download.zip";
        std::string extract_dir = target_dir + "\\latest";
        set_status("Downloading Stockfish (" + flavor + ")...");

        bool dl_ok = winhttp_download_file(
            utf8_to_wide(url), utf8_to_wide(zip_path),
            [&](uint64_t got, uint64_t total) {
                char msg[128];
                if (total > 0) {
                    std::snprintf(msg, sizeof(msg), "Downloading Stockfish (%s): %.1f / %.1f MB (%.0f%%)",
                                  flavor.c_str(), got / 1048576.0, total / 1048576.0,
                                  (double)got * 100.0 / (double)total);
                } else {
                    std::snprintf(msg, sizeof(msg), "Downloading Stockfish (%s): %.1f MB",
                                  flavor.c_str(), got / 1048576.0);
                }
                set_status(msg);
            });

        if (!dl_ok) {
            set_status("Error: download failed.");
            downloading_.store(false);
            return;
        }

        set_status("Extracting archive...");
        std::error_code ec;
        fs::remove_all(fs::u8path(extract_dir), ec);
        fs::create_directories(fs::u8path(extract_dir), ec);

        std::wstring ps_cmd = L"powershell.exe -NoProfile -NonInteractive -Command \"Expand-Archive -Force -Path '" +
                              utf8_to_wide(zip_path) + L"' -DestinationPath '" +
                              utf8_to_wide(extract_dir) + L"'\"";
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_HIDE;
        PROCESS_INFORMATION pi{};
        if (!CreateProcessW(nullptr, &ps_cmd[0], nullptr, nullptr, FALSE,
                            CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
            set_status("Error: failed to extract zip archive.");
            downloading_.store(false);
            return;
        }
        WaitForSingleObject(pi.hProcess, 120000);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        fs::remove(fs::u8path(zip_path), ec);

        // Locate extracted stockfish*.exe
        std::string found_exe;
        for (const auto& entry : fs::recursive_directory_iterator(fs::u8path(extract_dir), ec)) {
            if (!entry.is_regular_file()) continue;
            auto name = entry.path().filename().u8string();
            std::string low = name;
            std::transform(low.begin(), low.end(), low.begin(), ::tolower);
            if (low.find("stockfish") != std::string::npos && entry.path().extension() == ".exe") {
                found_exe = entry.path().u8string();
                break;
            }
        }
        if (found_exe.empty()) {
            set_status("Error: stockfish.exe not found inside archive.");
        } else {
            std::lock_guard<std::mutex> lk(dl_mutex_);
            dl_status_ = "Installed: " + fs::u8path(found_exe).filename().u8string();
            dl_finished_path_ = found_exe;
            dl_has_result_ = true;
        }
    } catch (const std::exception& e) {
        set_status(std::string("Error: ") + e.what());
    }
    downloading_.store(false);
}
