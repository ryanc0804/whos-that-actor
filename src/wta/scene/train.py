"""Train the scene -> show classifier, evaluate it, and export it to ONNX.

Needs the `train` extra: `uv sync --extra gpu --extra train`.

An ImageNet-pretrained backbone (ConvNeXt-Tiny by default) is fine-tuned end to end on whole
frames with the faces greyed out. Outputs in data/scene/model/:
    model.onnx     logits for one or more frames (dynamic batch), input 1x3x224x384
    classes.json   class keys/names, temperature (fit on val), preprocessing settings
    metrics.json   val/test accuracy, unseen-show behavior, most-confused pairs
    best.pt        PyTorch weights of the best epoch (by val top-1)
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2 as T

from .common import INPUT_HW, MEAN, STD, mask_faces, to_input
from .data import MANIFEST, SCENE_DIR, SHOWS

MODEL_DIR = SCENE_DIR / "model"

# arch -> (weights enum, member, head replacer, takes stochastic_depth_prob)
ARCHS = {
    "convnext_tiny": ("ConvNeXt_Tiny_Weights", "DEFAULT",
                      lambda m, n: m.classifier.__setitem__(2, nn.Linear(768, n)), True),
    "resnet50": ("ResNet50_Weights", "DEFAULT", lambda m, n: setattr(m, "fc", nn.Linear(2048, n)), False),
    "efficientnet_v2_s": ("EfficientNet_V2_S_Weights", "DEFAULT",
                          lambda m, n: m.classifier.__setitem__(1, nn.Linear(1280, n)), True),
    # SWAG: weakly supervised on 3.6B Instagram images, then ImageNet-1k (torchvision)
    "regnet_y_16gf": ("RegNet_Y_16GF_Weights", "IMAGENET1K_SWAG_LINEAR_V1",
                      lambda m, n: setattr(m, "fc", nn.Linear(3024, n)), False),
}


def build_model(arch: str, n_classes: int, pretrained: bool = True, drop_path: float = 0.0) -> nn.Module:
    weights_name, member, set_head, has_drop_path = ARCHS[arch]
    weights = getattr(getattr(torchvision.models, weights_name), member) if pretrained else None
    kw = {"stochastic_depth_prob": drop_path} if has_drop_path and drop_path else {}
    model = getattr(torchvision.models, arch)(weights=weights, **kw)
    set_head(model, n_classes)
    return model


def head_params(model: nn.Module, arch: str):
    return list((model.fc if hasattr(model, "fc") else model.classifier).parameters())


class Frames(Dataset):
    def __init__(self, items: list[dict], class_index: dict[str, int], train: bool, mask: bool,
                 min_scale: float = 0.45):
        self.items, self.ci, self.train, self.mask = items, class_index, train, mask
        self.aug = T.Compose([
            T.RandomResizedCrop(INPUT_HW, scale=(min_scale, 1.0), ratio=(1.3, 2.1), antialias=True),
            T.RandomHorizontalFlip(),
            # mild: color grading is one of the cues we want the model to use
            T.ColorJitter(brightness=0.15, contrast=0.15),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(MEAN.tolist(), STD.tolist()),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = cv2.cvtColor(cv2.imread(str(SCENE_DIR / it["path"])), cv2.COLOR_BGR2RGB)
        if self.mask:
            img = mask_faces(img, it["faces"])
        label = self.ci.get(it["key"], -1)
        if self.train:
            return self.aug(tv_tensors.Image(torch.from_numpy(img).permute(2, 0, 1))).as_subclass(torch.Tensor), label
        return torch.from_numpy(to_input(img)), label


@torch.no_grad()
def predict_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    out, labels = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out.append(model(x.to(device, non_blocking=True).to(memory_format=torch.channels_last)).float().cpu())
        labels.append(y)
    return torch.cat(out).numpy(), torch.cat(labels).numpy()


def topk_acc(logits: np.ndarray, y: np.ndarray, k: int) -> float:
    top = np.argsort(-logits, axis=1)[:, :k]
    return float((top == y[:, None]).any(1).mean())


def macro_top1(logits: np.ndarray, y: np.ndarray) -> float:
    pred = logits.argmax(1)
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling (Guo et al. 2017): the T minimizing NLL on held-out data."""
    lg, yt = torch.tensor(logits), torch.tensor(y)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(lg / log_t.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a random pos > score of a random neg)."""
    s = np.r_[pos, neg]
    ranks = s.argsort().argsort() + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def train(arch: str = "convnext_tiny", epochs: int = 15, batch: int = 48, lr: float = 1e-4,
          head_lr_mult: float = 10.0, weight_decay: float = 0.05, mask: bool = True,
          drop_path: float = 0.0, mix: float = 0.0, min_scale: float = 0.45,
          workers: int = 6, out_dir=MODEL_DIR, seed: int = 0) -> dict:
    """mix: probability of applying CutMix or MixUp to a batch (0 = off)."""
    hparams = {k: v for k, v in locals().items() if k not in ("out_dir", "workers")}
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    shows = json.loads(SHOWS.read_text())
    classes = shows["train"]
    ci = {s["key"]: i for i, s in enumerate(classes)}
    items = json.loads(MANIFEST.read_text())
    split = {sp: [it for it in items if it["split"] == sp] for sp in ("train", "val", "test", "unseen")}
    split = {sp: v if sp == "unseen" else [it for it in v if it["key"] in ci] for sp, v in split.items()}
    print({sp: len(v) for sp, v in split.items()}, f"classes={len(classes)} device={device}")

    def loader(sp, train=False):
        return DataLoader(Frames(split[sp], ci, train, mask, min_scale), batch_size=batch, shuffle=train,
                          drop_last=train, num_workers=workers, pin_memory=True, persistent_workers=workers > 0)

    tr, va, te, un = loader("train", True), loader("val"), loader("test"), loader("unseen")
    model = build_model(arch, len(classes), drop_path=drop_path).to(device).to(memory_format=torch.channels_last)
    mixer = T.RandomChoice([T.CutMix(num_classes=len(classes), alpha=1.0),
                            T.MixUp(num_classes=len(classes), alpha=0.2)])
    head = head_params(model, arch)
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": lr * head_lr_mult}],
                            weight_decay=weight_decay)
    steps = epochs * len(tr)
    warm = min(500, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    out_dir.mkdir(parents=True, exist_ok=True)

    history, best = [], -1.0
    for ep in range(epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in tr:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            if mix and np.random.rand() < mix:
                x, y = mixer(x, y)  # y becomes soft labels
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
            if ep == 0 and n // len(y) in (20, 200):  # early speed check (e.g. VRAM spilling to RAM)
                done = n // len(y)
                print(f"  step {done}/{len(tr)}: {(time.time() - t0) / done:.2f} s/step, "
                      f"peak GPU mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if device.type == "cuda"
                      else f"  step {done}/{len(tr)}", flush=True)
        lv, yv = predict_logits(model, va, device)
        rec = {"epoch": ep + 1, "train_loss": round(tot / n, 4), "val_top1": round(topk_acc(lv, yv, 1), 4),
               "val_top5": round(topk_acc(lv, yv, 5), 4), "sec": round(time.time() - t0)}
        history.append(rec)
        print(rec, flush=True)
        if rec["val_top1"] > best:
            best = rec["val_top1"]
            torch.save(model.state_dict(), out_dir / "best.pt")

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    lv, yv = predict_logits(model, va, device)
    temp = fit_temperature(lv, yv)
    lt, yt = predict_logits(model, te, device)
    lu, _ = predict_logits(model, un, device)
    pt, pu = softmax(lt / temp), softmax(lu / temp)

    pred = lt.argmax(1)
    confused = Counter((int(a), int(b)) for a, b in zip(yt, pred) if a != b).most_common(10)
    names = [s["name"] for s in classes]
    test_counts = Counter(int(v) for v in yt)
    per_class = sorted(((names[c], round(float((pred[yt == c] == c).mean()), 3), test_counts[c])
                        for c in test_counts), key=lambda r: r[1])
    metrics = {
        "arch": arch, "mask_faces": mask, "epochs": epochs, "classes": len(classes), "hparams": hparams,
        "n": {sp: len(v) for sp, v in split.items()},
        "history": history,
        "temperature": round(temp, 4),
        "val": {"top1": topk_acc(lv, yv, 1), "top5": topk_acc(lv, yv, 5)},
        "test": {"top1": topk_acc(lt, yt, 1), "top5": topk_acc(lt, yt, 5), "macro_top1": macro_top1(lt, yt),
                 "mean_max_prob": float(pt.max(1).mean()),
                 "acc_when_max_prob_ge_0.5": float((pred == yt)[pt.max(1) >= 0.5].mean())
                 if (pt.max(1) >= 0.5).any() else None,
                 "frac_max_prob_ge_0.5": float((pt.max(1) >= 0.5).mean())},
        "unseen": {"mean_max_prob": float(pu.max(1).mean()), "frac_max_prob_ge_0.5": float((pu.max(1) >= 0.5).mean()),
                   "auroc_known_vs_unseen_by_max_prob": auroc(pt.max(1), pu.max(1))},
        "most_confused": [{"true": names[a], "pred": names[b], "n": k} for (a, b), k in confused],
        "worst_classes": per_class[:10],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    train_counts = Counter(it["key"] for it in split["train"])
    (out_dir / "classes.json").write_text(json.dumps({
        "keys": [s["key"] for s in classes], "names": names, "years": [s["year"] for s in classes],
        "popularity": [s.get("popularity") or 0.0 for s in classes],
        "train_counts": [train_counts[s["key"]] for s in classes],  # class prior for shows.scene_evidence
        "temperature": temp, "input_hw": list(INPUT_HW), "mean": MEAN.tolist(), "std": STD.tolist(),
        "mask_faces": mask, "arch": arch,
    }, indent=1))
    export_onnx(model, out_dir / "model.onnx", sample=next(iter(te))[0][:4])
    return metrics


def export_dir(model_dir=MODEL_DIR):
    """Re-export model.onnx from a run's best.pt + classes.json."""
    meta = json.loads((model_dir / "classes.json").read_text())
    model = build_model(meta["arch"], len(meta["keys"]), pretrained=False)
    model.load_state_dict(torch.load(model_dir / "best.pt", map_location="cpu"))
    items = [it for it in json.loads(MANIFEST.read_text()) if it["split"] == "test"][:4]
    sample = torch.stack([Frames(items, {}, False, meta["mask_faces"])[i][0] for i in range(len(items))])
    export_onnx(model, model_dir / "model.onnx", sample)


def export_onnx(model: nn.Module, path, sample: torch.Tensor):
    model = model.float().eval().cpu().to(memory_format=torch.contiguous_format)
    sample = sample.float().cpu()
    torch.onnx.export(model, (sample,), str(path), input_names=["image"], output_names=["logits"],
                      dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=256)}}, dynamo=True,
                      opset_version=18, external_data=False)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(sample).numpy()
    got = sess.run(None, {"image": sample.numpy()})[0]
    err = float(np.abs(ref - got).max())
    print(f"exported {path} (max |torch - onnx| = {err:.2e})")
    if err > 1e-2:
        raise RuntimeError(f"ONNX export mismatch: {err}")
