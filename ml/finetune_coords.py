"""
Fast fine-tuning pass on best_piece_cnn.pt specifically targeting:
- empty squares with high-contrast corner coordinates (a-h / 1-8) in ALL 4 corners
- real bitmap & TrueType fonts (Arial/Segoe/Consolas/PIL default)
- rank 1 / file a edge bleed
- legal-move dots + analysis arrows on empty squares
Exports updated d:/projects/chess-solver/build/piece_cnn_weights.bin.
"""
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from train_piece_cnn import (
    CLASSES,
    IMG_SIZE,
    OUT_BIN,
    OUT_PT,
    PIECES,
    MiniChessCNN,
    BOARD_PALETTES,
    HIGHLIGHT_COLORS,
    evaluate,
    export_fused_bin,
    load_piece_sets,
    random_square_bg,
    synthesize_square,
)

# Load available Windows fonts for realistic corner coordinate diversity
WIN_FONTS = []
for fp in [
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\consola.ttf",
]:
    if Path(fp).exists():
        WIN_FONTS.append(fp)


def make_empty_with_hard_coord(rng: random.Random) -> np.ndarray:
    canvas = 64
    bg = random_square_bg(rng, canvas)
    draw = ImageDraw.Draw(bg)

    # Extract approximate square luminance to pick realistic contrasting label color
    arr = np.asarray(bg, dtype=np.float32)
    base = arr.mean(axis=(0, 1))
    lum = 0.299 * base[0] + 0.587 * base[1] + 0.114 * base[2]
    delta = rng.uniform(55, 160)
    if lum > 130:
        col = tuple(int(max(0, base[i] - delta)) for i in range(3))
    else:
        col = tuple(int(min(255, base[i] + delta)) for i in range(3))

    ch = rng.choice(list("abcdefgh12345678"))
    # Choose between PIL bitmap font (matches tiny crisp screenshots) and TrueType fonts
    if WIN_FONTS and rng.random() < 0.65:
        sz = rng.randint(9, 17)
        font = ImageFont.truetype(rng.choice(WIN_FONTS), sz)
    else:
        font = ImageFont.load_default()

    corner = rng.choice(["tl", "tr", "bl", "br"])
    if corner == "tl":
        pos = (rng.randint(1, 5), rng.randint(1, 4))
    elif corner == "tr":
        pos = (canvas - rng.randint(10, 16), rng.randint(1, 4))
    elif corner == "bl":
        pos = (rng.randint(1, 5), canvas - rng.randint(13, 19))
    else:
        pos = (canvas - rng.randint(10, 16), canvas - rng.randint(13, 19))
    draw.text(pos, ch, fill=col, font=font)

    # Occasionally draw BOTH file and rank (a1 corner!)
    if rng.random() < 0.22:
        ch2 = rng.choice(list("abcdefgh12345678"))
        draw.text((rng.randint(2, 5), rng.randint(1, 4)), ch2, fill=col, font=font)

    # Occasionally add legal-move dot on top
    if rng.random() < 0.15:
        d2 = ImageDraw.Draw(bg, "RGBA")
        r = rng.randint(6, 11)
        cx = canvas // 2 + rng.randint(-2, 2)
        cy = canvas // 2 + rng.randint(-2, 2)
        d2.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rng.choice([(0, 0, 0, 48), (255, 255, 255, 65)]))

    out = bg.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    arr_out = (np.asarray(out, dtype=np.float32) / 255.0 - 0.5) * 2.0
    return arr_out.transpose(2, 0, 1)


class HardCoordDataset(Dataset):
    def __init__(self, piece_sets: dict, num_samples: int, is_train: bool, seed: int = 777):
        self.piece_sets = list(piece_sets.values())
        self.num_samples = num_samples
        self.is_train = is_train
        self.seed = seed

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        rng = random.Random(self.seed + idx if not self.is_train else random.randint(0, 10**9))
        if rng.random() < 0.26:
            label = 0
            if rng.random() < 0.72:
                x = make_empty_with_hard_coord(rng)
            else:
                x = synthesize_square(rng, None, self.is_train)
        else:
            p_idx = rng.randint(0, 11)
            label = p_idx + 1
            pset = rng.choice(self.piece_sets)
            x = synthesize_square(rng, pset[PIECES[p_idx]], self.is_train)
        return torch.from_numpy(x), torch.tensor(label, dtype=torch.long)


def main():
    train_sets, val_sets = load_piece_sets()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Fine-tuning on {device} | fonts={len(WIN_FONTS)}")

    train_ds = HardCoordDataset(train_sets, num_samples=16000, is_train=True, seed=500)
    val_ds = HardCoordDataset(val_sets, num_samples=2600, is_train=False, seed=8888)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)

    model = MiniChessCNN(num_classes=len(CLASSES)).to(device)
    model.load_state_dict(torch.load(OUT_PT, map_location=device))
    before = evaluate(model, val_loader, device)
    print(f"Before fine-tune (hard-coord val): {before*100:.2f}%")

    epochs = 6
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.02)

    best_acc = before
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        acc = evaluate(model, val_loader, device)
        mark = ""
        if acc >= best_acc:
            best_acc = acc
            torch.save(model.state_dict(), OUT_PT)
            mark = " *BEST*"
        print(f"FT Epoch {ep}/{epochs} | loss={total_loss/len(train_loader):.4f} | hard_val={acc*100:.2f}% | {time.time()-t0:.1f}s{mark}")

    model.load_state_dict(torch.load(OUT_PT, map_location="cpu"))
    export_fused_bin(model, OUT_BIN)
    print(f"Done! Best hard-coord val accuracy: {best_acc*100:.2f}%")


if __name__ == "__main__":
    main()
