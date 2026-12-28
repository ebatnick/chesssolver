#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct AppSettings {
    std::string stockfish_path;
    std::string engine_dir;
    int depth = 20;
    int movetime_ms = 0; // 0 = use depth
    int threads = 2;
    int hash_mb = 128;
    int multipv = 3;
    bool auto_analyze = true;

    void load();
    void save() const;
    static std::string default_app_dir();
    static std::string default_engine_dir();
    static std::string settings_file_path();
};

struct PVLine {
    int multipv = 1;
    int depth = 0;
    int score_cp = 0;      // centipawns from white's perspective
    bool is_mate = false;
    int mate_in = 0;       // positive = white mates, negative = black mates
    std::string best_uci;  // e.g. "e2e4" (best move for side to move)
    std::string reply_uci; // e.g. "e7e5" (best reply for opponent)
    std::string pv_text;   // e.g. "e2e4 e7e5 g1f3 ..."
    uint64_t nodes = 0;
    uint64_t nps = 0;
};

struct EngineSnapshot {
    bool running = false;
    bool analyzing = false;
    int current_depth = 0;
    std::string engine_name;
    std::string status_text;
    std::vector<PVLine> lines;
    std::string analyzed_fen;
};

class StockfishEngine {
public:
    StockfishEngine();
    ~StockfishEngine();

    bool start(const std::string& exe_path);
    void stop();
    bool is_running() const { return running_.load(); }

    void analyze_fen(const std::string& fen, const AppSettings& cfg);
    void stop_analysis();

    EngineSnapshot get_snapshot() const;

    // Downloads official Stockfish release for Windows into target_dir (runs async).
    void start_download(const std::string& target_dir);
    bool is_downloading() const { return downloading_.load(); }
    std::string get_download_status() const;
    bool consume_downloaded_path(std::string& out_path);

    static std::string detect_cpu_flavor();

private:
    void send_line(const std::string& line);
    void reader_loop();
    void parse_info_line(const std::string& line);
    void download_worker(std::string target_dir);

    void* proc_handle_ = nullptr;   // HANDLE
    void* stdin_write_ = nullptr;   // HANDLE
    void* stdout_read_ = nullptr;   // HANDLE
    std::string exe_path_;

    std::thread reader_thread_;
    std::atomic<bool> running_{false};
    std::atomic<bool> analyzing_{false};
    std::atomic<bool> stopping_{false};
    std::atomic<bool> side_is_black_{false};
    std::atomic<int> pending_bestmoves_{0};
    int last_threads_ = -1;
    int last_hash_ = -1;
    int last_multipv_ = -1;

    mutable std::mutex mutex_;
    EngineSnapshot snap_;

    std::thread dl_thread_;
    std::atomic<bool> downloading_{false};
    mutable std::mutex dl_mutex_;
    std::string dl_status_;
    std::string dl_finished_path_;
    bool dl_has_result_ = false;
};
