"""E3-O3-R2：两阶段 ROI refiner。

Stage 1：O3 预测 5 个粗点。
Stage 2：以粗点为中心从原始 CT 裁 64³ patch（1.0 mm 各向同性），共享 3D CNN
（landmark embedding）预测坐标 offset；训练用 GT 邻域随机 jitter 裁 patch。

命令：
    python -m valve_train.refine precompute --fold 0
    python -m valve_train.refine train --fold 0 --out logs/<TS>
    python -m valve_train.refine eval --fold 0 --refiner logs/<TS>/best.pth \
        --o3-ckpt logs/20261212_093244/best.pth --out logs/<TS>/eval.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import map_coordinates
from torch.utils.data import DataLoader, Dataset

from valve_prep.common import GRIDS, LANDMARKS, RELEASE, WORK

CACHE = f"{WORK}/refine"
HU_LO, HU_HI = -1000.0, 1000.0


# ---------------------------------------------------------------- 路径 / 采样
def release_map() -> dict[str, str]:
    """case_id -> release 原始 image.nii.gz（huaxi）。"""
    base = f"{RELEASE}/downstream/huaxi"
    out = {}
    for d in sorted(os.listdir(base)):
        parts = d.split("_")
        if len(parts) >= 3 and parts[0] == "dicom":
            out["huaxi_" + parts[2]] = f"{base}/{d}/image.nii.gz"
    return out


def load_datalist(fold: int):
    dl = json.load(open(f"{WORK}/merlin/datalist.json"))
    f = dl["folds"][f"fold_{fold}"]
    return f["train"], f["val"]


def _sample(data, center_vox, zoom, size, spacing=1.0):
    """在原始体数据上按 spacing(mm) 采样一个 size³ 立方体，中心 center_vox。"""
    c = np.asarray(center_vox, dtype=np.float64)
    half = (size - 1) / 2.0
    base = (np.arange(size, dtype=np.float32) - half)
    g = [c[d] + base * (spacing / float(zoom[d])) for d in range(3)]
    coords = np.stack(np.meshgrid(g[0], g[1], g[2], indexing="ij"), 0).astype(np.float32)
    out = map_coordinates(data, coords, order=1, mode="nearest")
    out = (np.clip(out, HU_LO, HU_HI) - HU_LO) / (HU_HI - HU_LO)
    return out.astype(np.float32)


def _prep_case(case_id: str):
    """返回 (crop_affine, gt_voxel dict, existence)。"""
    d = f"{WORK}/merlin/{case_id}"
    ca = nib.load(f"{d}/image_crop.nii.gz").affine.astype(np.float64)
    meta = json.load(open(f"{d}/landmarks_voxel.json"))
    return ca, meta


def _world_to_vox(aff, world):
    inv = np.linalg.inv(aff)
    return inv[:3, :3] @ world + inv[:3, 3]


def _vox_to_world(aff, vox):
    return aff[:3, :3] @ vox + aff[:3, 3]


def _orig_center(case_id: str, crop_aff, vox, orig_path):
    world = _vox_to_world(crop_aff, np.asarray(vox, dtype=np.float64))
    img = nib.load(orig_path)
    orig_vox = _world_to_vox(img.affine.astype(np.float64), world)
    zoom = np.linalg.norm(img.affine[:3, :3], axis=0)
    return img, orig_vox, zoom, world


# ---------------------------------------------------------------- precompute
def _precompute_one(args):
    case_id, orig_path, out_dir, size = args
    out_p = f"{out_dir}/{case_id}.pt"
    if os.path.exists(out_p):
        return case_id, 0
    crop_aff, meta = _prep_case(case_id)
    img = nib.load(orig_path)
    data = np.asanyarray(img.dataobj, dtype=np.float32)
    aff = img.affine.astype(np.float64)
    zoom = np.linalg.norm(aff[:3, :3], axis=0)
    patches = {}
    for j, name in enumerate(LANDMARKS):
        if not meta.get("existence", [0] * 5)[j] or name not in meta["voxel_xyz"]:
            continue
        vox = np.asarray(meta["voxel_xyz"][name], dtype=np.float64)
        world = _vox_to_world(crop_aff, vox)
        orig_vox = _world_to_vox(aff, world)
        patches[j] = torch.from_numpy(_sample(data, orig_vox, zoom, size).astype(np.float16))
    torch.save(patches, out_p)
    return case_id, len(patches)


def cmd_precompute(args):
    entries, _ = load_datalist(args.fold)
    if getattr(args, "limit", 0):
        entries = entries[:args.limit]
    rmap = release_map()
    out_dir = f"{CACHE}/fold{args.fold}/patches"
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(e["case_id"], rmap[e["case_id"]], out_dir, args.size) for e in entries]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (cid, n) in enumerate(ex.map(_precompute_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {cid} landmarks={n} {time.time()-t0:.1f}s", flush=True)
    print(f"done {out_dir} in {time.time()-t0:.1f}s")


# ---------------------------------------------------------------- 模型
class HeatmapRefiner(nn.Module):
    """64³ patch -> 5 通道 heatmap（每个 landmark 一个通道）。"""

    def __init__(self, out_ch=len(LANDMARKS)):
        super().__init__()
        from monai.networks.nets import BasicUNet
        self.net = BasicUNet(spatial_dims=3, in_channels=1, out_channels=out_ch,
                             features=(8, 16, 32, 64, 128, 8))

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------- dataset
class PatchDataset(Dataset):
    def __init__(self, cache_dir, case_ids, patch=64, src=96, jitter=12):
        self.items = []
        for cid in case_ids:
            d = torch.load(f"{cache_dir}/{cid}.pt", map_location="cpu")
            for j, p in d.items():
                self.items.append((p, int(j)))
        self.patch, self.src, self.jitter = patch, src, jitter

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, j = self.items[i]
        m = self.jitter
        o = torch.randint(-m, m + 1, (3,))                 # 1mm grid offset from GT
        start = ((self.src - self.patch) // 2 + o).tolist()  # 16 + o
        x = p[start[0]:start[0] + self.patch,
              start[1]:start[1] + self.patch,
              start[2]:start[2] + self.patch].float()
        # patch center = GT + o mm -> GT 在 patch 网格里的坐标
        center = (self.patch - 1) / 2.0 - o.float()
        return x[None], j, center


def _load_split(fold):
    train_e, _ = load_datalist(fold)
    ids = sorted({e["case_id"] for e in train_e})
    val_ids = ids[::5]
    tr_ids = [c for c in ids if c not in set(val_ids)]
    return tr_ids, val_ids


def cmd_train(args):
    from valve_train.data import gaussian_heatmaps
    from valve_train.losses import LandmarkHeatmapLoss

    cache = f"{CACHE}/fold{args.fold}/patches"
    tr_ids, va_ids = _load_split(args.fold)
    tr = PatchDataset(cache, tr_ids, patch=args.patch, src=args.src, jitter=args.jitter)
    va = PatchDataset(cache, va_ids, patch=args.patch, src=args.src, jitter=args.jitter)
    print(f"train cases={len(tr_ids)} patches={len(tr)} | val cases={len(va_ids)} patches={len(va)}")
    tl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    drop_last=True, pin_memory=True)
    vl = DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                    pin_memory=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HeatmapRefiner().to(dev)
    criterion = LandmarkHeatmapLoss(1.0, 1.0, 0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    os.makedirs(args.out, exist_ok=True)
    log_p = f"{args.out}/log.csv"
    fields = ["epoch", "loss", "val_loss", "sec"]
    best = 1e9

    def make_target(j, center):
        B = j.shape[0]
        hm = gaussian_heatmaps(center[:, None, :], torch.ones(B, 1, device=dev),
                               (args.patch,) * 3, (1.0, 1.0, 1.0), sigma_mm=1.5)
        tgt = torch.zeros(B, len(LANDMARKS), *hm.shape[2:], device=dev)
        tgt[torch.arange(B, device=dev), j] = hm[:, 0]
        exist = torch.zeros(B, len(LANDMARKS), device=dev)
        exist[torch.arange(B, device=dev), j] = 1.0
        return tgt, exist

    for ep in range(args.epochs):
        model.train()
        t0, n, acc = time.time(), 0, 0.0
        for x, j, center in tl:
            x, j, center = x.to(dev), j.to(dev), center.to(dev)
            tgt, exist = make_target(j, center)
            logits = model(x)
            loss = criterion(torch.sigmoid(logits), tgt, exist)["total"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            acc += loss.item(); n += 1
        sched.step()
        model.eval()
        v_acc, v_n = 0.0, 0
        with torch.no_grad():
            for x, j, center in vl:
                x, j, center = x.to(dev), j.to(dev), center.to(dev)
                tgt, exist = make_target(j, center)
                logits = model(x)
                v_acc += criterion(torch.sigmoid(logits), tgt, exist)["total"].item(); v_n += 1
        v_loss = v_acc / max(v_n, 1)
        row = {"epoch": ep, "loss": acc / max(n, 1), "val_loss": v_loss, "sec": time.time() - t0}
        print(f"ep {ep:3d} loss {row['loss']:.4f} val_loss {v_loss:.4f} {row['sec']:.1f}s", flush=True)
        new = not os.path.exists(log_p)
        with open(log_p, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow(row)
        torch.save(model.state_dict(), f"{args.out}/last.pth")
        if v_loss < best:
            best = v_loss
            torch.save(model.state_dict(), f"{args.out}/best.pth")
    print(f"done best val_loss={best:.4f}")


# ---------------------------------------------------------------- eval
@torch.no_grad()
def cmd_eval(args):
    from valve_train.data import LandmarkDataset, subvoxel_peak
    from valve_train.train import build_model as _bm

    _, val_e = load_datalist(args.fold)
    rmap = release_map()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    o3 = _bm("dual", len(LANDMARKS), 32, [1, 2, 2, 4, 4], None, True,
             (16, 32, 64, 128), "multi", True)
    ck = torch.load(args.o3_ckpt, map_location="cpu")
    o3.load_state_dict(ck["model"] if "model" in ck else ck)
    o3.to(dev).eval()

    refiner = HeatmapRefiner().to(dev)
    refiner.load_state_dict(torch.load(args.refiner, map_location="cpu"))
    refiner.eval()

    ds = LandmarkDataset(val_e, -1000.0, 1000.0)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=0)
    base_err = {n: [] for n in LANDMARKS}
    ref_err = {n: [] for n in LANDMARKS}
    t0 = time.time()
    idx = 0
    for img, pts, exist in loader:
        img = img.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = o3(img)
        pred = subvoxel_peak(torch.sigmoid(logits.float())).cpu()  # (B,5,3) crop grid
        for b in range(img.shape[0]):
            e = val_e[idx]; idx += 1
            cid = e["case_id"]
            crop_aff, meta = _prep_case(cid)
            orig_path = rmap[cid]
            oimg = nib.load(orig_path)
            data = np.asanyarray(oimg.dataobj, dtype=np.float32)
            oaff = oimg.affine.astype(np.float64)
            zoom = np.linalg.norm(oaff[:3, :3], axis=0)
            inv_oaff = np.linalg.inv(oaff)
            patches, lms, gt_worlds, base_worlds = [], [], [], []
            for j, name in enumerate(LANDMARKS):
                if exist[b, j] <= 0 or name not in meta["voxel_xyz"]:
                    continue
                gt_vox = np.asarray(meta["voxel_xyz"][name], dtype=np.float64)
                gt_w = _vox_to_world(crop_aff, gt_vox)
                pr_vox = pred[b, j].numpy().astype(np.float64)
                pr_w = _vox_to_world(crop_aff, pr_vox)
                pr_o = _world_to_vox(oaff, pr_w)
                patches.append(_sample(data, pr_o, zoom, args.patch))
                lms.append(j)
                gt_worlds.append(gt_w)
                base_worlds.append(pr_w)
            if not patches:
                continue
            x = torch.from_numpy(np.stack(patches))[:, None].to(dev)   # (K,1,P,P,P)
            lm = torch.tensor(lms, dtype=torch.long, device=dev)
            logits = refiner(x)                                        # (K,5,P,P,P)
            sel = logits[torch.arange(len(lms), device=dev), lm][:, None]
            peak = subvoxel_peak(torch.sigmoid(sel)).squeeze(1)        # (K,3) patch grid
            off = (peak - (args.patch - 1) / 2.0).cpu().numpy()        # mm from patch center
            for k, name in enumerate([LANDMARKS[j] for j in lms]):
                # offset mm -> original voxel -> world
                pr_w = base_worlds[k]
                pr_o = _world_to_vox(oaff, pr_w)
                ref_o = pr_o + off[k] / zoom
                ref_w = _vox_to_world(oaff, ref_o)
                base_err[name].append(float(np.linalg.norm(pr_w - gt_worlds[k])))
                ref_err[name].append(float(np.linalg.norm(ref_w - gt_worlds[k])))
    def summary(errs):
        allv = np.concatenate([np.asarray(v) for v in errs.values() if len(v)])
        return {
            "mre": float(allv.mean()),
            "sdr2": float((allv < 2).mean()), "sdr5": float((allv < 5).mean()),
            "sdr10": float((allv < 10).mean()),
            "per_lm": {k: (float(np.mean(v)) if len(v) else None) for k, v in errs.items()},
            "n": int(allv.size),
        }
    out = {"base": summary(base_err), "refined": summary(ref_err),
           "sec": time.time() - t0}
    print(json.dumps(out, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("precompute")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--size", type=int, default=96)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(fn=cmd_precompute)

    p = sub.add_parser("train")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--patch", type=int, default=64)
    p.add_argument("--src", type=int, default=96)
    p.add_argument("--jitter", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("eval")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--refiner", required=True)
    p.add_argument("--o3-ckpt", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--patch", type=int, default=64)
    p.add_argument("--batch", type=int, default=4)
    p.set_defaults(fn=cmd_eval)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
