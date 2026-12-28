# Chess Solver

<img width="1084" height="720" alt="xDZexW" src="https://github.com/user-attachments/assets/6a7904e5-97b8-4729-84d2-8eb6c95c6201" />

A lightweight, 100% local Windows **C++** desktop app for recognizing **any 2D chessboard screenshot** (any board colors, any standard 2D piece style) and analyzing positions with **Stockfish** — packaged as a single ~5 MB `.exe` with **no Python, Java, OpenCV, or external DLLs required**.

[![Buy me a Coffee](https://img.shields.io/badge/Buy%20me%20a%20Coffee-DonationAlerts-ffffff?style=for-the-badge)](https://www.donationalerts.com/r/batnick)

## Features

- **Single standalone `.exe` (~5 MB):** Embedded 2D board detector, embedded piece recognition CNN (`825 KB`), embedded 2D piece sprites, and sleek dark `shadcn/ui`-inspired interface (Dear ImGui + DirectX 11).
- **Universal 2D Screenshot Recognition:**
  - Click **Import from Screenshot**, press **`Ctrl+V`** to paste from clipboard, open a file, or drag-and-drop PNG/JPG/BMP onto the window.
  - Color-agnostic 8×8 board detector works on green, blue, brown, wood, purple, gray, and dark-theme boards — including full browser screenshots with UI around the board.
  - Manual **Adjust Crop** overlay in case a screenshot needs fine-tuning.
  - Embedded `MiniChessCNN` trained on 34 diverse SVG piece sets (**99.65%** validation accuracy on unseen piece styles).
- **Instant Live Stockfish Analysis:**
  - Vertical evaluation bar + big evaluation readout (`+0.34`, `M11`, etc.).
  - Shows **both arrows** on the board:
    - **Green arrow:** best move for the current side to move.
    - **Blue arrow:** best reply for the opponent.
  - Dragging a piece in **Move** mode highlights the last move, handles castling, **automatically flips the turn**, and updates Stockfish evaluation immediately.
  - Full manual setup palette (12 pieces + Erase), Flip board, castling flags, and FEN `Set` / `Copy`.
- **One-Click Stockfish Setup (Settings):**
  - **Download Latest Stockfish** directly from official GitHub releases (auto-detects `AVX2` / `SSE4.1` / `x86-64` and lets you choose the folder).
  - Or **Browse...** to select any existing local `stockfish.exe`.
  - Settings persist in `%APPDATA%\ChessSolver\settings.ini`.

## Download & Run (Windows)

1. Go to the **Releases** tab and download **`ChessSolver.exe`**.
2. Run it — no installer or runtime needed.
3. Open **Settings** → click **Download Latest Stockfish** (or pick your existing `stockfish.exe`).
4. Click **Import from Screenshot** (`Ctrl+V` or file), choose **White / Black to move**, and start analyzing!

## Build from Source (Windows + MinGW-w64)

Requirements:
- `g++` (MinGW-w64 / [w64devkit](https://github.com/skeeto/w64devkit)) and `windres` on `PATH`
- `git` (used by `build.bat` to clone `Dear ImGui` automatically if not present)

```bat
git clone https://github.com/ebatnick/chesssolver.git
cd chesssolver
build.bat
```

Output: `build\ChessSolver.exe`

## Retraining the Piece Recognition Model (Optional)

The pre-trained fused weights are already included in `assets/piece_cnn_weights.bin`. Python is **not** needed to build or run the app.

If you want to retrain `MiniChessCNN`:
1. Clone piece SVGs from [`lichess-org/lila`](https://github.com/lichess-org/lila) (`public/piece/`) into `ml/assets/lila/public/piece/`.
2. Run `py ml/render_pieces.py` (requires `pillow`, `resvg-py`).
3. Run `py ml/train_piece_cnn.py` (requires `torch`, `numpy`, `pillow`).

## Project Structure

```
src/          Pure C++ app, DX11/ImGui UI, board detector, CNN inference, Stockfish UCI
assets/       Embedded model weights (825 KB) and 2D piece PNGs (caliente)
ml/           Optional Python training & test scripts (not needed to run/build)
build.bat     One-command standalone Windows build script
```

## License & Credits

- Application source code: **MIT License** (see [LICENSE](LICENSE)).
- [Dear ImGui](https://github.com/ocornut/imgui) — MIT License.
- [stb_image.h](https://github.com/nothings/stb) — MIT / Public Domain.
- [Stockfish](https://stockfishchess.org/) — GPLv3 (downloaded separately by the user, not bundled).
- `caliente` piece set — sourced from [`lichess-org/lila`](https://github.com/lichess-org/lila) (please retain original attribution and license terms).
