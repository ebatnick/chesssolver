"""Generate diverse synthetic full-screenshot 2D chessboards with known FEN for testing."""
import random
from pathlib import Path
from PIL import Image, ImageDraw

ML_DIR = Path(__file__).resolve().parent
OUT_DIR = ML_DIR / "test_boards"
RENDERED_DIR = ML_DIR / "assets" / "rendered"

TEST_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R",
    "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1",
    "8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8",
    "r1b2rk1/ppq2ppp/2nbpn2/2pp4/3P4/2NBPN2/PPQ2PPP/R1B2RK1",
    "3r2k1/1p3ppp/p3p3/3pP3/3P4/P1N1P3/1P3PPP/3R2K1",
]

UNSEEN_SETS = ["maestro", "cardinal", "fresca", "dubrovny"]
PALETTES = [
    ((238, 238, 210), (118, 150, 86), (48, 46, 43)),    # chess.com green dark UI
    ((240, 217, 181), (181, 136, 99), (22, 21, 18)),    # lichess brown dark UI
    ((234, 233, 210), (75, 115, 153), (245, 246, 248)), # blue light UI
    ((222, 227, 230), (140, 162, 173), (30, 34, 42)),   # blue-gray dark UI
    ((240, 241, 240), (132, 118, 186), (25, 23, 35)),   # purple dark UI
    ((242, 225, 195), (168, 121, 82), (240, 236, 228)), # wood light UI
    ((235, 235, 235), (115, 115, 115), (18, 18, 18)),   # mono dark UI
    ((245, 235, 230), (186, 85, 70), (32, 24, 24)),     # coral/red dark UI
]

FEN_TO_CODE = {
    "P": "wP", "N": "wN", "B": "wB", "R": "wR", "Q": "wQ", "K": "wK",
    "p": "bP", "n": "bN", "b": "bB", "r": "bR", "q": "bQ", "k": "bK",
}


def render_board(fen: str, pset_name: str, light, dark, cell: int, rng: random.Random) -> Image.Image:
    size = cell * 8
    img = Image.new("RGB", (size, size), light)
    draw = ImageDraw.Draw(img)
    hl_squares = {(rng.randint(0, 7), rng.randint(0, 7)), (rng.randint(0, 7), rng.randint(0, 7))}
    for r in range(8):
        for c in range(8):
            col = light if (r + c) % 2 == 0 else dark
            if (r, c) in hl_squares:
                col = tuple(int(col[i] * 0.65 + (246, 246, 105)[i] * 0.35) for i in range(3))
            draw.rectangle([c * cell, r * cell, (c + 1) * cell, (r + 1) * cell], fill=col)

    # Corner coordinates
    for r in range(8):
        col = dark if r % 2 == 0 else light
        draw.text((c_x := 3, r * cell + 2), str(8 - r), fill=col)
    for c in range(8):
        col = dark if (7 + c) % 2 == 0 else light
        draw.text(((c + 1) * cell - 10, size - 14), "abcdefgh"[c], fill=col)

    pset_dir = RENDERED_DIR / pset_name
    rows = fen.split("/")
    for r, row_str in enumerate(rows):
        c = 0
        for ch in row_str:
            if ch.isdigit():
                c += int(ch)
            else:
                p_img = Image.open(pset_dir / f"{FEN_TO_CODE[ch]}.png").convert("RGBA")
                p_img = p_img.resize((cell, cell), Image.Resampling.LANCZOS)
                img.paste(p_img, (c * cell, r * cell), p_img)
                c += 1
    return img


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)
    manifest = []
    idx = 0
    for pset in UNSEEN_SETS:
        for k in range(3):
            idx += 1
            fen = TEST_FENS[(idx - 1) % len(TEST_FENS)]
            light, dark, ui_bg = PALETTES[(idx - 1) % len(PALETTES)]
            cell = rng.choice([64, 72, 84, 96])
            board = render_board(fen, pset, light, dark, cell, rng)

            if k == 0:
                # Nearly cropped board with thin margin
                pad = rng.randint(6, 20)
                canvas = Image.new("RGB", (board.width + pad * 2, board.height + pad * 2), ui_bg)
                canvas.paste(board, (pad, pad))
                mode = "cropped"
            else:
                # Full app screenshot with fake header + sidebar UI
                cw = board.width + rng.randint(240, 480)
                ch = board.height + rng.randint(90, 180)
                canvas = Image.new("RGB", (cw, ch), ui_bg)
                draw = ImageDraw.Draw(canvas)
                panel_bg = tuple(max(0, min(255, v + (18 if sum(ui_bg) < 380 else -18))) for v in ui_bg)
                # Top header bar
                draw.rectangle([0, 0, cw, 48], fill=panel_bg)
                # Left slim nav
                bx = rng.randint(56, 110)
                by = rng.randint(58, ch - board.height - 20)
                canvas.paste(board, (bx, by))
                # Right analysis sidebar
                sx = bx + board.width + 24
                draw.rectangle([sx, by, cw - 20, by + board.height], fill=panel_bg)
                for line_y in range(by + 20, by + board.height - 20, 32):
                    draw.rectangle([sx + 16, line_y, cw - 40, line_y + 14], fill=ui_bg)
                mode = "full_ui"

            fname = f"test_{idx:02d}_{pset}_{mode}.png"
            canvas.save(OUT_DIR / fname)
            manifest.append(f"{fname}|{fen}")

    (OUT_DIR / "manifest.txt").write_text("\n".join(manifest), encoding="utf-8")
    print(f"Generated {len(manifest)} unseen-style test screenshots in {OUT_DIR}")


if __name__ == "__main__":
    main()
