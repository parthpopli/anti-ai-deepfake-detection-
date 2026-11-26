"""Fine-tune the image model (ResNet18, all layers) on a real/fake image folder dataset.

    python training/train_image.py --train /data/train --test /data/test --out backend/weights/image_model.pth

Folders must contain class sub-folders whose names sort as fake < real
(e.g. fake/real or FAKE/REAL), giving fake = 0, real = 1 like the other models.
If --val is not given, 10% of --train is held out for validation.
Built for CIFAKE (32x32 images, upscaled to 224 to match backend/preprocess.py).
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "backend"))

from models.image_cnn import ImageCNN  # noqa: E402

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        for x, y in loader:
            probs.append(torch.softmax(model(x.to(device, non_blocking=True)).float(), 1)[:, 0].cpu())
            labels.append(y)
    p_fake = torch.cat(probs).numpy()
    is_fake = (torch.cat(labels).numpy() == 0).astype(int)
    pred = (p_fake >= 0.5).astype(int)
    return {"accuracy": float(accuracy_score(is_fake, pred)),
            "auc": float(roc_auc_score(is_fake, p_fake)) if len(set(is_fake)) > 1 else float("nan"),
            "f1_fake": float(f1_score(is_fake, pred, zero_division=0)), "n": int(len(is_fake))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--val", type=Path)
    ap.add_argument("--test", type=Path)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "backend" / "weights" / "image_model.pth")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=0, help="cap training images (0 = all)")
    args = ap.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    full = datasets.ImageFolder(args.train, transform=train_tf)
    mapping = {k.lower(): v for k, v in full.class_to_idx.items()}
    assert mapping == {"fake": 0, "real": 1}, f"unexpected classes {full.class_to_idx}"

    g = torch.Generator().manual_seed(42)
    order = torch.randperm(len(full), generator=g).tolist()
    if args.val:
        train_idx, val_ds = order, datasets.ImageFolder(args.val, transform=eval_tf)
    else:
        n_val = len(full) // 10
        train_idx = order[n_val:]
        val_ds = Subset(datasets.ImageFolder(args.train, transform=eval_tf), order[:n_val])
    if args.max_train:
        train_idx = train_idx[:args.max_train]
    train_ds = Subset(full, train_idx)
    print(f"train {len(train_ds)}  val {len(val_ds)}")

    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **kw)
    val_loader = DataLoader(val_ds, batch_size=256, **kw)

    model = ImageCNN().to(device)
    backbone = [p for n, p in model.named_parameters() if not n.startswith("cnn.fc")]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": args.lr / 10},
                                   {"params": model.cnn.fc.parameters(), "lr": args.lr}], weight_decay=1e-4)
    steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); total, seen = 0.0, 0
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); scheduler.step()
            total += loss.item() * y.size(0); seen += y.size(0)
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {total / seen:.4f}", flush=True)
        val = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": total / seen, **{f"val_{k}": v for k, v in val.items()}})
        print(f"Epoch {epoch}: loss {total / seen:.4f} val acc {val['accuracy']:.4f} AUC {val['auc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if val["accuracy"] > best:
            best = val["accuracy"]
            torch.save({"model_state_dict": model.state_dict(), "class_mapping": {"fake": 0, "real": 1},
                        "validation_accuracy": val["accuracy"], "val_metrics": val, "epoch": epoch,
                        "architecture": "resnet18 (fully fine-tuned)", "image_size": 224}, args.out)
            print("  saved best ->", args.out)

    report = {"best_val_accuracy": best, "history": history}
    if args.test:
        model.load_state_dict(torch.load(args.out, map_location=device)["model_state_dict"])
        test_loader = DataLoader(datasets.ImageFolder(args.test, transform=eval_tf), batch_size=256, **kw)
        report["test"] = evaluate(model, test_loader, device)
        print("TEST:", json.dumps(report["test"]))
    args.out.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
