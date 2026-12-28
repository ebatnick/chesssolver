"""Render all complete Lichess SVG piece sets to 128x128 RGBA PNGs."""
from pathlib import Path
import io
import re
import resvg_py
from PIL import Image

PIECES = ["wP", "wN", "wB", "wR", "wQ", "wK", "bP", "bN", "bB", "bR", "bQ", "bK"]
SKIP_SETS = {"disguised", "letter", "shapes", "xkcd"}  # ultra-abstract sets that confuse standard recognition
OUT_SIZE = 128

ML_DIR = Path(__file__).resolve().parent
LILA_DIR = ML_DIR / "assets" / "lila" / "public" / "piece"
OUT_DIR = ML_DIR / "assets" / "rendered"


def render_svg_to_png(svg_path: Path, size: int) -> Image.Image:
    svg_text = svg_path.read_text(encoding="utf-8", errors="ignore")
    # Fix SVGs with missing or % width/height (e.g., merida, gioco, spatial)
    m = re.search(r"<svg\b[^>]*>", svg_text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        tag = m.group(0)
        tag_fixed = re.sub(r'\s(width|height)\s*=\s*"[^"]*"', "", tag, flags=re.IGNORECASE)
        vb = re.search(r'viewBox\s*=\s*"([^"]+)"', tag_fixed, flags=re.IGNORECASE)
        if not vb:
            tag_fixed = tag_fixed[:-1] + f' viewBox="0 0 {size} {size}" width="{size}" height="{size}">'
        else:
            tag_fixed = tag_fixed[:-1] + f' width="{size}" height="{size}">'
        svg_text = svg_text[:m.start()] + tag_fixed + svg_text[m.end():]
    png_bytes = resvg_py.svg_to_bytes(
        svg_string=svg_text,
        width=size,
        height=size,
    )
    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.LANCZOS)
    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok_sets = 0
    failed = []
    for set_dir in sorted(LILA_DIR.iterdir()):
        if not set_dir.is_dir():
            continue
        if set_dir.name in SKIP_SETS:
            print(f"SKIP (abstract): {set_dir.name}")
            continue
        svg_files = [set_dir / f"{p}.svg" for p in PIECES]
        if not all(f.exists() for f in svg_files):
            print(f"SKIP (incomplete): {set_dir.name}")
            continue
        out_set = OUT_DIR / set_dir.name
        out_set.mkdir(parents=True, exist_ok=True)
        set_ok = True
        for p, svg_path in zip(PIECES, svg_files):
            try:
                img = render_svg_to_png(svg_path, OUT_SIZE)
                img.save(out_set / f"{p}.png")
            except Exception as e:
                failed.append((set_dir.name, p, str(e)[:80]))
                set_ok = False
                break
        if set_ok:
            ok_sets += 1
            print(f"OK: {set_dir.name}")
    print(f"\nRendered {ok_sets} complete piece sets to {OUT_DIR}")
    if failed:
        print(f"Failed ({len(failed)}):", failed[:5])


if __name__ == "__main__":
    main()
