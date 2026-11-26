"""Step 2 of video training: fine-tune VideoDeepfakeModel on cached face crops.

    python training/train_video.py --faces /content/faces --out backend/weights/video_model.pth

Needs a GPU for reasonable speed (Colab T4: ~5-10 min/epoch for ~6k videos).
Best checkpoint is chosen by validation ROC-AUC; final metrics on the held-out
test split are printed and saved next to the weights as JSON.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "backend"))

from models.video_model import VideoDeepfakeModel  # noqa: E402

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class FaceClipDataset(Dataset):
    def __init__(self, rows, faces_root: Path, num_frames: int, train: bool):
        self.rows = rows
        self.faces_root = faces_root
        self.num_frames = num_frames
        self.train = train
        # v2 transforms on a (T, C, H, W) tensor apply the SAME random params to every frame
        augment = [
            T.RandomHorizontalFlip(),
            T.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
            T.ColorJitter(0.2, 0.2, 0.2, 0.02),
            T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
        ] if train else [T.Resize((224, 224), antialias=True)]
        self.transform = T.Compose([*augment, T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.rows)

    def _pick(self, paths):
        n = len(paths)
        if self.train and n > self.num_frames:
            # random temporal subset (sorted) = temporal augmentation
            idx = sorted(random.sample(range(n), self.num_frames))
        else:
            idx = np.linspace(0, n - 1, self.num_frames).round().astype(int).tolist()
        return [paths[i] for i in idx]

    def __getitem__(self, index):
        row = self.rows[index]
        paths = sorted((self.faces_root / row["video_id"]).glob("*.jpg"))
        frames = [torch.from_numpy(np.array(Image.open(p).convert("RGB"))).permute(2, 0, 1)
                  for p in self._pick(paths)]
        clip = self.transform(torch.stack(frames))
        return clip, int(row["label"])


def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        for clips, y in loader:
            out = model(clips.to(device, non_blocking=True)).float()
            probs.append(torch.softmax(out, 1)[:, 0].cpu())  # P(fake)
            labels.append(y)
    p_fake = torch.cat(probs).numpy()
    is_fake = (torch.cat(labels).numpy() == 0).astype(int)
    pred_fake = (p_fake >= 0.5).astype(int)
    auc = roc_auc_score(is_fake, p_fake) if len(set(is_fake)) > 1 else float("nan")
    return {
        "accuracy": float(accuracy_score(is_fake, pred_fake)),
        "auc": float(auc),
        "f1_fake": float(f1_score(is_fake, pred_fake, zero_division=0)),
        "n": int(len(is_fake)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--faces", required=True, type=Path, help="output folder of extract_faces.py")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "backend" / "weights" / "video_model.pth")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-frames", type=int, default=8, help="frames per clip during training")
    parser.add_argument("--eval-frames", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--backbone-lr", type=float, default=5e-5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="continue from --out checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    with (args.faces / "manifest.csv").open() as file:
        rows = list(csv.DictReader(file))
    splits = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    for s, r in splits.items():
        n_fake = sum(x["label"] == "0" for x in r)
        print(f"{s:5s}: {len(r)} videos ({len(r) - n_fake} real, {n_fake} fake)")

    def loader(split, train):
        ds = FaceClipDataset(splits[split], args.faces, args.num_frames if train else args.eval_frames, train)
        return DataLoader(ds, batch_size=args.batch_size if train else max(1, args.batch_size // 2),
                          shuffle=train, num_workers=args.workers, pin_memory=device.type == "cuda",
                          drop_last=train, persistent_workers=args.workers > 0)

    train_loader, val_loader = loader("train", True), loader("val", False)

    model = VideoDeepfakeModel().to(device)
    if args.resume and args.out.exists():
        model.load_state_dict(torch.load(args.out, map_location=device)["model_state_dict"])
        print("Resumed from", args.out)

    # Class-balanced loss: FF++ has ~5x more fake than real videos
    n_fake = sum(r["label"] == "0" for r in splits["train"])
    n_real = len(splits["train"]) - n_fake
    class_weights = torch.tensor([len(splits["train"]) / (2 * max(n_fake, 1)),
                                  len(splits["train"]) / (2 * max(n_real, 1))], device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    head_params = [p for n, p in model.named_parameters() if not n.startswith("cnn.")]
    optimizer = torch.optim.AdamW([
        {"params": model.cnn.parameters(), "lr": args.backbone_lr},
        {"params": head_params, "lr": args.lr},
    ], weight_decay=1e-2)
    total_steps = args.epochs * len(train_loader)
    warmup = max(1, len(train_loader) // 2)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best_auc, bad_epochs, history = -1.0, 0, []

    for epoch in range(1, args.epochs + 1):
        model.train()
        start, running, seen = time.time(), 0.0, 0
        for step, (clips, labels) in enumerate(train_loader, 1):
            clips, labels = clips.to(device, non_blocking=True), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(clips), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * labels.size(0)
            seen += labels.size(0)
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {running / seen:.4f}", flush=True)

        val = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": running / max(seen, 1), **{f"val_{k}": v for k, v in val.items()}})
        print(f"Epoch {epoch}/{args.epochs}  loss {running / max(seen, 1):.4f}  "
              f"val acc {val['accuracy']:.4f}  val AUC {val['auc']:.4f}  ({time.time() - start:.0f}s)", flush=True)

        # AUC is the selection metric; fall back to accuracy if val has a single class
        score = val["auc"] if not math.isnan(val["auc"]) else val["accuracy"]
        if score > best_auc:
            best_auc, bad_epochs = score, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_mapping": {"fake": 0, "real": 1},
                "architecture": "efficientnet_b0+bilstm+attention",
                "num_frames": args.eval_frames,
                "image_size": 224,
                "epoch": epoch,
                "val_metrics": val,
            }, args.out)
            print("  saved best ->", args.out)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("Early stopping.")
                break

    model.load_state_dict(torch.load(args.out, map_location=device)["model_state_dict"])
    report = {"best_val_score": best_auc, "history": history}
    if splits["test"]:
        report["test"] = evaluate(model, loader("test", False), device)
        print("TEST:", json.dumps(report["test"], indent=2))
    args.out.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
