"""
Train a compact, C++-friendly 13-class 2D chess piece CNN across 38+ distinct SVG styles.
Classes (13):
  0: empty
  1..6:  wP, wN, wB, wR, wQ, wK
  7..12: bP, bN, bB, bR, bQ, bK

Exports:
  - d:/projects/chess-solver/ml/best_piece_cnn.pt
  - d:/projects/chess-solver/build/piece_cnn_weights.bin (BatchNorm-fused FP32 binary for pure C++)
"""
import io
import math
import random
import struct
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

PIECES = ["wP", "wN", "wB", "wR", "wQ", "wK", "bP", "bN", "bB", "bR", "bQ", "bK"]
CLASSES = ["empty"] + PIECES
IMG_SIZE = 48
ML_DIR = Path(__file__).resolve().parent
ROOT_DIR = ML_DIR.parent
RENDERED_DIR = ML_DIR / "assets" / "rendered"
OUT_PT = ML_DIR / "best_piece_cnn.pt"
OUT_BIN = ROOT_DIR / "assets" / "piece_cnn_weights.bin"

# Hold out 4 diverse piece sets strictly to test generalization to unseen 2D styles
VAL_SETS = {"maestro", "cardinal", "fresca", "dubrovny"}

# Popular real-world board palettes (light, dark) + random colors during training
BOARD_PALETTES = [
    ((238, 238, 210), (118, 150, 86)),   # Chess.com green
    ((240, 217, 181), (181, 136, 99)),   # Lichess brown
    ((222, 227, 230), (140, 162, 173)),  # Blue/gray
    ((234, 233, 210), (75, 115, 153)),   # Chess.com blue
    ((235, 235, 208), (119, 149, 86)),   # Classic green
    ((216, 217, 216), (138, 138, 138)),  # Neutral gray
    ((240, 224, 198), (168, 121, 82)),   # Wood
    ((224, 224, 224), (105, 105, 105)),  # Monochrome
    ((240, 241, 240), (132, 118, 186)),  # Purple
    ((238, 216, 192), (171, 122, 101)),  # Walnut
    ((208, 223, 244), (75, 100, 138)),   # Icy blue
    ((245, 245, 245), (186, 85, 70)),    # Coral/red
    ((242, 225, 195), (195, 160, 130)),  # Light sand
    ((100, 110, 120), (50, 56, 64)),     # Dark theme
    ((165, 195, 155), (90, 125, 80)),    # Forest green
    ((248, 248, 248), (110, 110, 110)),  # Tournament gray
]

HIGHLIGHT_COLORS = [
    (246, 246, 105),  # yellow last move (chess.com)
    (186, 202, 68),   # olive last move (chess.com green)
    (205, 210, 106),  # lichess last move
    (100, 180, 220),  # blue selection
    (235, 97, 80),    # red check/arrow
]


def load_piece_sets():
    train_sets = {}
    val_sets = {}
    for d in sorted(RENDERED_DIR.iterdir()):
        if not d.is_dir():
            continue
        imgs = {}
        ok = True
        for p in PIECES:
            fp = d / f"{p}.png"
            if not fp.exists():
                ok = False
                break
            imgs[p] = Image.open(fp).convert("RGBA")
        if not ok:
            continue
        if d.name in VAL_SETS:
            val_sets[d.name] = imgs
        else:
            train_sets[d.name] = imgs
    return train_sets, val_sets


def random_square_bg(rng: random.Random, size: int) -> Image.Image:
    if rng.random() < 0.72:
        pal = rng.choice(BOARD_PALETTES)
        base = np.array(pal[rng.randint(0, 1)], dtype=np.float32)
        base += np.array([rng.uniform(-16, 16) for _ in range(3)], dtype=np.float32)
    else:
        # Completely arbitrary 2D board color
        base = np.array([rng.uniform(35, 250) for _ in range(3)], dtype=np.float32)

    base = np.clip(base, 0, 255)
    arr = np.broadcast_to(base, (size, size, 3)).copy()

    # Optional subtle move highlight tint
    if rng.random() < 0.22:
        hl = np.array(rng.choice(HIGHLIGHT_COLORS), dtype=np.float32)
        alpha = rng.uniform(0.25, 0.55)
        arr = arr * (1.0 - alpha) + hl * alpha

    # Optional subtle gradient or wood-grain texture
    if rng.random() < 0.25:
        if rng.random() < 0.5:
            # Horizontal wood/noise streaks
            streak = np.array([rng.gauss(0, rng.uniform(2, 8)) for _ in range(size)], dtype=np.float32)
            arr += streak[:, None, None]
        else:
            # Mild linear gradient
            g = np.linspace(rng.uniform(-14, 14), rng.uniform(-14, 14), size, dtype=np.float32)
            if rng.random() < 0.5:
                arr += g[:, None, None]
            else:
                arr += g[None, :, None]

    # Optional pixel noise
    if rng.random() < 0.25:
        sigma = rng.uniform(1.0, 4.5)
        arr += np.random.normal(0, sigma, arr.shape).astype(np.float32)

    # Optional 1-2px neighbor square color bleed at border
    if rng.random() < 0.35:
        bleed = np.clip(base + rng.uniform(-65, 65), 0, 255)
        bw = rng.randint(1, 2)
        if rng.random() < 0.5:
            arr[:bw, :, :] = bleed
        if rng.random() < 0.5:
            arr[-bw:, :, :] = bleed
        if rng.random() < 0.5:
            arr[:, :bw, :] = bleed
        if rng.random() < 0.5:
            arr[:, -bw:, :] = bleed

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    # Optional corner coordinate label (a-h / 1-8)
    if rng.random() < 0.35:
        draw = ImageDraw.Draw(img)
        ch = rng.choice(list("abcdefgh12345678"))
        lum = 0.299 * base[0] + 0.587 * base[1] + 0.114 * base[2]
        if lum > 140:
            col = (int(max(0, base[0] - 85)), int(max(0, base[1] - 85)), int(max(0, base[2] - 85)))
        else:
            col = (int(min(255, base[0] + 95)), int(min(255, base[1] + 95)), int(min(255, base[2] + 95)))
        pos = (3, 1) if rng.random() < 0.5 else (size - 12, size - 15)
        draw.text(pos, ch, fill=col)

    return img


def tint_piece(piece: Image.Image, rng: random.Random) -> Image.Image:
    # Mild color/brightness/contrast jitter so cream/ivory/gray/navy pieces generalize
    arr = np.array(piece, dtype=np.float32)
    rgb = arr[..., :3]
    alpha = arr[..., 3:4]

    if rng.random() < 0.55:
        gain = rng.uniform(0.84, 1.16)
        bias = rng.uniform(-16, 16)
        rgb = rgb * gain + bias
    if rng.random() < 0.30:
        # Subtle warm/cool tint
        tint = np.array([rng.uniform(0.90, 1.10) for _ in range(3)], dtype=np.float32)
        rgb = rgb * tint
    if rng.random() < 0.20:
        # Slight opacity variation
        alpha = alpha * rng.uniform(0.88, 1.0)

    out = np.concatenate([np.clip(rgb, 0, 255), np.clip(alpha, 0, 255)], axis=-1).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def synthesize_square(rng: random.Random, piece_img: Image.Image | None, is_train: bool) -> np.ndarray:
    canvas = 64
    bg = random_square_bg(rng, canvas)

    if piece_img is None:
        # Empty square: occasionally add legal-move dot or thin analysis arrow
        if is_train and rng.random() < 0.14:
            draw = ImageDraw.Draw(bg, "RGBA")
            r = rng.randint(6, 11)
            cx = canvas // 2 + rng.randint(-3, 3)
            cy = canvas // 2 + rng.randint(-3, 3)
            shade = rng.choice([(0, 0, 0, 48), (60, 60, 60, 60), (255, 255, 255, 65)])
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=shade)
        if is_train and rng.random() < 0.06:
            draw = ImageDraw.Draw(bg, "RGBA")
            col = rng.choice([(255, 170, 0, 150), (20, 180, 60, 140), (220, 60, 60, 140)])
            draw.line([rng.randint(0, 64), rng.randint(0, 64), rng.randint(0, 64), rng.randint(0, 64)], fill=col, width=rng.randint(3, 6))
    else:
        p = tint_piece(piece_img, rng) if is_train else piece_img
        if is_train:
            scale = rng.uniform(0.72, 1.04)
            shift_x = rng.uniform(-0.09, 0.09)
            shift_y = rng.uniform(-0.09, 0.09)
            if rng.random() < 0.08:
                # Subtle horizontal mirror (helps robustness on knights/bishops across sets)
                p = p.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        else:
            scale = rng.uniform(0.84, 0.98)
            shift_x = rng.uniform(-0.03, 0.03)
            shift_y = rng.uniform(-0.03, 0.03)

        ps = max(24, int(round(canvas * scale)))
        p_resized = p.resize((ps, ps), Image.Resampling.BILINEAR)
        px = int(round((canvas - ps) * 0.5 + shift_x * canvas))
        py = int(round((canvas - ps) * 0.5 + shift_y * canvas))

        # Optional subtle drop shadow
        if is_train and rng.random() < 0.25:
            sh = Image.new("RGBA", (ps, ps), (0, 0, 0, 0))
            sh_alpha = p_resized.split()[3].point(lambda v: int(v * 0.28))
            sh.putalpha(sh_alpha)
            bg.paste(sh, (px + rng.randint(1, 3), py + rng.randint(1, 3)), sh)

        bg.paste(p_resized, (px, py), p_resized)

        # Occasional analysis arrow crossing piece
        if is_train and rng.random() < 0.05:
            draw = ImageDraw.Draw(bg, "RGBA")
            col = rng.choice([(255, 170, 0, 120), (20, 180, 60, 110)])
            draw.line([rng.randint(0, 64), rng.randint(0, 64), rng.randint(0, 64), rng.randint(0, 64)], fill=col, width=rng.randint(2, 5))

    # Resize to model input 48x48
    if is_train and rng.random() < 0.12:
        # Simulate slight blur
        bg = bg.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 0.9)))
    if is_train and rng.random() < 0.10:
        # Simulate JPEG compression
        buf = io.BytesIO()
        bg.save(buf, format="JPEG", quality=rng.randint(55, 88))
        buf.seek(0)
        bg = Image.open(buf).convert("RGB")

    resample = Image.Resampling.NEAREST if (is_train and rng.random() < 0.10) else Image.Resampling.BILINEAR
    out = bg.resize((IMG_SIZE, IMG_SIZE), resample)
    arr = np.asarray(out, dtype=np.float32) / 255.0
    arr = (arr - 0.5) * 2.0  # [-1, 1]
    return arr.transpose(2, 0, 1)  # CHW


class SyntheticChessSquareDataset(Dataset):
    def __init__(self, piece_sets: dict, num_samples: int, is_train: bool, seed: int = 42):
        self.piece_sets = list(piece_sets.values())
        self.num_samples = num_samples
        self.is_train = is_train
        self.seed = seed

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        rng = random.Random(self.seed + idx if not self.is_train else random.randint(0, 10**9))
        # Balanced sampling: ~14% empty, ~86% across 12 piece classes (slightly more empty so empty precision is super high)
        if rng.random() < 0.15:
            label = 0
            piece_img = None
        else:
            p_idx = rng.randint(0, 11)
            label = p_idx + 1
            pset = rng.choice(self.piece_sets)
            piece_img = pset[PIECES[p_idx]]

        x = synthesize_square(rng, piece_img, self.is_train)
        return torch.from_numpy(x), torch.tensor(label, dtype=torch.long)


class MiniChessCNN(nn.Module):
    """
    Pure Conv+ReLU+MaxPool+(AvgPool|MaxPool)+Linear architecture.
    After BatchNorm folding at export, total weights ~ 1.1 MB FP32, <15ms CPU for 64 tiles.
    """
    def __init__(self, num_classes: int = 13):
        super().__init__()
        self.c1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.b1 = nn.BatchNorm2d(32)
        self.c2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.b2 = nn.BatchNorm2d(64)
        self.c3 = nn.Conv2d(64, 96, kernel_size=3, padding=1)
        self.b3 = nn.BatchNorm2d(96)
        self.c4 = nn.Conv2d(96, 128, kernel_size=3, padding=1)
        self.b4 = nn.BatchNorm2d(128)
        self.drop = nn.Dropout(0.20)
        self.fc1 = nn.Linear(256, 96)
        self.fc2 = nn.Linear(96, num_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.b1(self.c1(x))), 2)  # 24x24
        x = F.max_pool2d(F.relu(self.b2(self.c2(x))), 2)  # 12x12
        x = F.max_pool2d(F.relu(self.b3(self.c3(x))), 2)  # 6x6
        x = F.relu(self.b4(self.c4(x)))                   # 6x6
        g_avg = x.mean(dim=(2, 3))                        # 128
        g_max = x.amax(dim=(2, 3))                        # 128
        f = torch.cat([g_avg, g_max], dim=1)              # 256
        f = self.drop(F.relu(self.fc1(f)))
        return self.fc2(f)


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    """Fold BatchNorm2d parameters directly into Conv2d weight & bias for zero-overhead C++ inference."""
    with torch.no_grad():
        w = conv.weight.detach().clone()
        b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(conv.out_channels)
        gamma = bn.weight.detach()
        beta = bn.bias.detach()
        mean = bn.running_mean.detach()
        var = bn.running_var.detach()
        eps = bn.eps
        scale = gamma / torch.sqrt(var + eps)
        w_fused = w * scale.reshape(-1, 1, 1, 1)
        b_fused = (b - mean) * scale + beta
        return w_fused.cpu().numpy().astype(np.float32), b_fused.cpu().numpy().astype(np.float32)


def export_fused_bin(model: MiniChessCNN, out_path: Path):
    """
    Binary format ("CHSS", version=1, img_size=48, num_classes=13):
      Conv1 (32,3,3,3) + b1 (32)
      Conv2 (64,32,3,3) + b2 (64)
      Conv3 (96,64,3,3) + b3 (96)
      Conv4 (128,96,3,3) + b4 (128)
      FC1 (96,256) + bfc1 (96)
      FC2 (13,96) + bfc2 (13)
    """
    model.eval()
    model_cpu = model.cpu()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"CHSS")
        f.write(struct.pack("<III", 1, IMG_SIZE, len(CLASSES)))
        for conv, bn in [(model_cpu.c1, model_cpu.b1), (model_cpu.c2, model_cpu.b2),
                         (model_cpu.c3, model_cpu.b3), (model_cpu.c4, model_cpu.b4)]:
            w, b = fuse_conv_bn(conv, bn)
            f.write(w.tobytes())
            f.write(b.tobytes())
        for fc in [model_cpu.fc1, model_cpu.fc2]:
            f.write(fc.weight.detach().numpy().astype(np.float32).tobytes())
            f.write(fc.bias.detach().numpy().astype(np.float32).tobytes())
    print(f"Exported fused weights: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / max(1, total)


def main():
    train_sets, val_sets = load_piece_sets()
    print(f"Loaded {len(train_sets)} train piece sets, {len(val_sets)} held-out val sets: {sorted(val_sets.keys())}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    train_ds = SyntheticChessSquareDataset(train_sets, num_samples=26000, is_train=True, seed=100)
    val_ds = SyntheticChessSquareDataset(val_sets, num_samples=2600, is_train=False, seed=9999)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)

    model = MiniChessCNN(num_classes=len(CLASSES)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MiniChessCNN params: {n_params:,}")

    epochs = 22
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)

    best_acc = 0.0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        scheduler.step()

        val_acc = evaluate(model, val_loader, device)
        avg_loss = running_loss / len(train_loader)
        elapsed = time.time() - t0
        mark = ""
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), OUT_PT)
            mark = " *BEST*"
        print(f"Epoch {ep:02d}/{epochs} | loss={avg_loss:.4f} | val_unseen_sets_acc={val_acc*100:.2f}% | {elapsed:.1f}s{mark}")

    print(f"\nBest unseen-style validation accuracy: {best_acc*100:.2f}%")
    model.load_state_dict(torch.load(OUT_PT, map_location="cpu"))
    export_fused_bin(model, OUT_BIN)


if __name__ == "__main__":
    main()
