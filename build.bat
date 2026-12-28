@echo off
setlocal
cd /d "%~dp0"

if not exist third_party\imgui (
    echo [0/2] Cloning Dear ImGui...
    if not exist third_party mkdir third_party
    git clone --depth 1 https://github.com/ocornut/imgui.git third_party\imgui || (
        echo ERROR: Could not clone Dear ImGui. Install Git or place ImGui in third_party\imgui.
        exit /b 1
    )
)

if not exist build mkdir build

echo [1/2] Embedding CNN weights and 2D pieces (windres)...
windres -i src\resources.rc -o build\resources.o || exit /b 1

echo [2/2] Compiling standalone ChessSolver.exe (g++ -O3 -static)...
g++ -O3 -std=c++17 -mwindows -static ^
    -Isrc -Ithird_party\imgui -Ithird_party\imgui\backends ^
    src\main.cpp ^
    src\board_detector.cpp ^
    src\piece_classifier.cpp ^
    src\stockfish_engine.cpp ^
    third_party\imgui\imgui.cpp ^
    third_party\imgui\imgui_draw.cpp ^
    third_party\imgui\imgui_tables.cpp ^
    third_party\imgui\imgui_widgets.cpp ^
    third_party\imgui\backends\imgui_impl_win32.cpp ^
    third_party\imgui\backends\imgui_impl_dx11.cpp ^
    build\resources.o ^
    -ld3d11 -ldxgi -ld3dcompiler -ldwmapi -lwinhttp -lcomdlg32 -lshell32 -lole32 -luuid ^
    -o build\ChessSolver.exe || exit /b 1

echo.
echo Built successfully: build\ChessSolver.exe
dir build\ChessSolver.exe
