"""E3-O3-R3：5 点几何图/MLP refiner。

输入：O3 的 5 个粗点（world mm）、两两距离、三视角（triple）角度、heatmap 峰值置信度、
existence mask；MLP 输出 5×3 的坐标 offset（mm），零初始化。
训练：fold0 train 的 O3 预测来自 fold1/fold2 模型（out-of-fold，无泄漏）；
评估：fold0 val 的 O3 预测来自 fold0 模型。

命令：
    python -m valve_train.graph_refine run --out logs/<TS>
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from valve_prep.common import LANDMARKS, WORK

CKPTS = {
    0: "logs/20261212_093244/best.pth",
    1: "logs/20261212_135923/best.pth",
    2: "logs/20261212_160825/best.pth",
}
TRIPLES = list(itertools.combinations(range(5), 3))
PAIRS = list(itertools.combinations(range(5), 2))
GEO = f"{WORK}/refine/graph"


def _datalist():
    return json.load(open(f"{WORK}/merlin/datalist.json"))


def _build_o3():
    from valve_train.train import build_model
    return build_model("dual", len(LANDMARKS), 32, [1, 2, 2, 4, 4], None, True,
                       (16, 32, 64, 128), "multi", True)


@torch.no_grad()
def _predict(model, entries, dev, batch=4):
    from valve_train.data import LandmarkDataset, subvoxel_peak
    ds = LandmarkDataset(entries, -1000.0, 1000.0)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
    out = []
    idx = 0
    for img, pts, exist in loader:
        img = img.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = model(img)
        prob = torch.sigmoid(logits.float())
        pred = subvoxel_peak(prob).cpu().numpy()          # crop voxel (X,Y,Z)
        conf = prob.amax(dim=(2, 3, 4)).cpu().numpy()
        for b in range(img.shape[0]):
            e = entries[idx]; idx += 1
            aff = nib.load(f"{WORK}/merlin/{e['case_id']}/image_crop.nii.gz").affine
            pv = pred[b].astype(np.float64)
            gv = pts[b].numpy().astype(np.float64)
            pw = pv @ aff[:3, :3].T + aff[:3, 3]
            gw = gv @ aff[:3, :3].T + aff[:3, 3]
            out.append({
                "case_id": e["case_id"],
                "pred_world": pw,
                "gt_world": gw,
                "exist": exist[b].numpy().astype(np.int64),
                "conf": conf[b].astype(np.float32),
            })
    return out


def cmd_extract(args):
    os.makedirs(GEO, exist_ok=True)
    dl = _datalist()
    f0, f1, f2 = dl["folds"]["fold_0"], dl["folds"]["fold_1"], dl["folds"]["fold_2"]
    v1 = {e["case_id"] for e in f1["val"]}
    v2 = {e["case_id"] for e in f2["val"]}
    tr1 = [e for e in f0["train"] if e["case_id"] in v1]
    tr2 = [e for e in f0["train"] if e["case_id"] in v2]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"extract: train oof fold1={len(tr1)} fold2={len(tr2)}; val fold0={len(f0['val'])}")
    recs = {}
    for fold, entries in ((1, tr1), (2, tr2), (0, f0["val"])):
        m = _build_o3()
        ck = torch.load(CKPTS[fold], map_location="cpu")
        m.load_state_dict(ck["model"] if "model" in ck else ck)
        m.to(dev).eval()
        recs[fold] = _predict(m, entries, dev, batch=args.batch)
        print(f"  fold{fold} model: {len(recs[fold])} cases", flush=True)
    train = recs[1] + recs[2]
    val = recs[0]
    torch.save(train, f"{GEO}/train.pt")
    torch.save(val, f"{GEO}/val.pt")
    print(f"saved {GEO}/train.pt ({len(train)}) / val.pt ({len(val)})")


# ---------------------------------------------------------------- features
def _angle(a, b):
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    c = float(np.dot(a, b) / (na * nb))
    return float(np.arccos(np.clip(c, -1.0, 1.0)) / np.pi)


def make_features(rec):
    p = rec["pred_world"].astype(np.float32)
    ex = rec["exist"].astype(bool)
    valid = ex
    center = p[valid].mean(0) if valid.any() else np.zeros(3, np.float32)
    coords = np.where(ex[:, None], (p - center) / 20.0, 0.0).astype(np.float32).reshape(-1)
    dists = []
    for i, j in PAIRS:
        ok = ex[i] and ex[j]
        dists.append(float(np.linalg.norm(p[i] - p[j]) / 20.0) if ok else 0.0)
    angs = []
    for i, j, k in TRIPLES:
        ok = ex[i] and ex[j] and ex[k]
        if ok:
            angs.extend([_angle(p[j] - p[i], p[k] - p[i]),
                         _angle(p[i] - p[j], p[k] - p[j]),
                         _angle(p[i] - p[k], p[j] - p[k])])
        else:
            angs.extend([0.0, 0.0, 0.0])
    conf = rec["conf"].astype(np.float32)
    feat = np.concatenate([coords, np.asarray(dists, np.float32),
                           np.asarray(angs, np.float32), conf, ex.astype(np.float32)])
    off = ((rec["gt_world"] - p) * ex[:, None]).astype(np.float32)
    return feat, off, ex.astype(np.float32)


class GeoDataset(Dataset):
    def __init__(self, records):
        self.items = []
        for r in records:
            feat, off, ex = make_features(r)
            self.items.append((r["pred_world"].astype(np.float32),
                               r["gt_world"].astype(np.float32),
                               feat, off, ex, r["case_id"]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, g, f, o, e, cid = self.items[i]
        return (torch.from_numpy(p), torch.from_numpy(g), torch.from_numpy(f),
                torch.from_numpy(o), torch.from_numpy(e), cid)


class GeoRefiner(nn.Module):
    def __init__(self, in_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 15))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).view(-1, len(LANDMARKS), 3)


def _metrics(records, refined_off=None):
    errs = {n: [] for n in LANDMARKS}
    for idx, r in enumerate(records):
        p = r["pred_world"].astype(np.float64)
        if refined_off is not None:
            p = p + refined_off[idx]
        g = r["gt_world"].astype(np.float64)
        ex = r["exist"] > 0
        d = np.linalg.norm(p - g, axis=1)
        for j, n in enumerate(LANDMARKS):
            if ex[j]:
                errs[n].append(float(d[j]))
    allv = np.concatenate([np.asarray(v) for v in errs.values() if len(v)])
    return {
        "mre": float(allv.mean()),
        "sdr2": float((allv < 2).mean()), "sdr5": float((allv < 5).mean()),
        "sdr10": float((allv < 10).mean()),
        "per_lm": {k: (float(np.mean(v)) if len(v) else None) for k, v in errs.items()},
        "n": int(allv.size),
    }


def cmd_train_eval(args):
    train = torch.load(f"{GEO}/train.pt", map_location="cpu", weights_only=False)
    val = torch.load(f"{GEO}/val.pt", map_location="cpu", weights_only=False)
    # internal split for early stopping: every 5th train case
    ids = sorted({r["case_id"] for r in train})
    hold = set(ids[::5])
    tr = GeoDataset([r for r in train if r["case_id"] not in hold])
    iv = GeoDataset([r for r in train if r["case_id"] in hold])
    va = GeoDataset(val)
    print(f"train cases={len(ids)-len(hold)} ({len(tr)} pts) | internal val={len(hold)} ({len(iv)}) | eval={len(va)}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_dim = tr[0][2].numel()
    model = GeoRefiner(in_dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    tl = DataLoader(tr, batch_size=args.batch, shuffle=True)
    il = DataLoader(iv, batch_size=args.batch, shuffle=False)
    vla = DataLoader(va, batch_size=args.batch, shuffle=False)

    def step_loss(p, g, f, o, e):
        off = model(f)
        ref = p + off
        m = (e[:, :, None] > 0).float()
        l1 = (F.smooth_l1_loss(ref, g, beta=1.0, reduction="none") * m).sum() / m.sum().clamp_min(1)
        # pairwise distance consistency
        pr = torch.cdist(ref, ref) + torch.eye(5, device=ref.device)[None] * 1e3
        gr = torch.cdist(g, g) + torch.eye(5, device=ref.device)[None] * 1e3
        em = (e[:, :, None] * e[:, None, :])
        lgeo = (F.smooth_l1_loss(pr, gr, beta=1.0, reduction="none") * em).sum() / em.sum().clamp_min(1)
        return l1 + args.w_geo * lgeo

    best, best_state, best_ep = 1e9, None, -1
    os.makedirs(args.out, exist_ok=True)
    log_p = f"{args.out}/log.csv"
    for ep in range(args.epochs):
        model.train()
        t0, n, acc = time.time(), 0, 0.0
        for p, g, f, o, e, cid in tl:
            p, g, f, o, e = p.to(dev), g.to(dev), f.to(dev), o.to(dev), e.to(dev)
            loss = step_loss(p, g, f, o, e)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            acc += loss.item(); n += 1
        sched.step()
        # internal val MRE
        model.eval()
        with torch.no_grad():
            ps, gs, es, fs = [], [], [], []
            for p, g, f, o, e, cid in il:
                ps.append(p); gs.append(g); es.append(e); fs.append(model(f.to(dev)).cpu())
            p = torch.cat(ps).numpy(); g = torch.cat(gs).numpy(); e = torch.cat(es).numpy(); off = torch.cat(fs).numpy()
            # per-case records not needed: compute masked MRE
            d = np.linalg.norm((p + off) - g, axis=2)
            m = e > 0
            val_mre = float(d[m].mean()) if m.any() else 0.0
        row = {"epoch": ep, "loss": acc / max(n, 1), "val_mre": val_mre, "sec": time.time() - t0}
        print(f"ep {ep:3d} loss {row['loss']:.3f} val_mre {val_mre:.3f} {row['sec']:.1f}s", flush=True)
        with open(log_p, "a", newline="") as fh:
            import csv
            w = csv.DictWriter(fh, fieldnames=["epoch", "loss", "val_mre", "sec"])
            if ep == 0:
                w.writeheader()
            w.writerow(row)
        if val_mre < best:
            best, best_ep = val_mre, ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    def run_records(records, loader):
        offs = []
        with torch.no_grad():
            for p, g, f, o, e, cid in loader:
                offs.append(model(f.to(dev)).cpu().numpy())
        off = np.concatenate(offs)
        return _metrics(records, off)

    eval_loader_va = DataLoader(va, batch_size=args.batch, shuffle=False)
    base = _metrics(val)
    ref = run_records(val, eval_loader_va)
    out = {"base": base, "refined": ref, "best_ep": best_ep, "internal_val_mre": best,
           "n_train_cases": len(ids) - len(hold), "n_eval": len(val)}
    print(json.dumps(out, indent=1))
    torch.save(model.state_dict(), f"{args.out}/best.pth")
    json.dump(out, open(f"{args.out}/result.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--batch", type=int, default=4)
    p.set_defaults(fn=cmd_extract)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-3)
    p.add_argument("--w-geo", type=float, default=0.1)
    p.set_defaults(fn=cmd_train_eval)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
