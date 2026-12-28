"""Distance head, fix 1: also train on the predictor's own guesses.

train_dist.py learns d(a, b) from encoder latents of real screens. In planning, the head scores
*predicted* latents (wm.rollout), which look different, and the planner then picks the futures
where the head is wrong (29 % vs 30 % alone, 33 % vs 70 % with memory, 2026-12-28). Here the inputs
are rollouts along recorded walks: z_t rolled forward with the recorded buttons for k = 1..4 steps;
the label is the hop count from the node of the real screen t+k to a target node.

Starts from runs/jepa_v8/dist_head.pt and mixes real-latent and predicted-latent pairs 50/50.

    uv run python scripts/train_dist_pred.py
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from train_dist import CAP, load_dist_head  # noqa: E402

from gb_nav_jepa.topo import TopoMemory, thumb  # noqa: E402
from gb_nav_jepa.wm import load_world_model  # noqa: E402


@torch.no_grad()
def rollout_samples(wm, mem, files, H=4, dev="cuda"):
    """Per episode: predicted latents for k = 1..H steps ahead and the node of the real screen there."""
    zp, nodes, ks = [], [], []
    for f in files:
        d = np.load(f)
        fr, act = d["frames"], d["actions"].astype(np.int64)
        T = len(act)
        if T <= H:
            continue
        z = wm.encode(fr).float()  # [T+1, D]
        key = mem.key  # per-frame key = [z_w * z, pix_w * thumb]
        K = torch.cat([mem.z_w * z, mem.pix_w * thumb(fr).to(z.device)], 1) if mem.pix_w else z
        n = torch.cdist(K, mem.leaders.float()).argmin(1).cpu().numpy()  # nearest node per real frame
        t0 = np.arange(T - H + 1)
        A = torch.from_numpy(np.stack([act[t:t + H] for t in t0])).to(dev)
        P = wm.rollout(z[torch.from_numpy(t0).to(dev)], A).float()  # [B, H, D]
        for k in range(H):
            zp.append(P[:, k])
            nodes.append(n[t0 + k + 1])
            ks.append(np.full(len(t0), k + 1))
        del key
    return torch.cat(zp), np.concatenate(nodes), np.concatenate(ks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/jepa_v8/latest.pt")
    ap.add_argument("--topo", default="runs/jepa_v8/topo_r1_doors_pix0.5.pt")
    ap.add_argument("--data", default="data/nav_v5")
    ap.add_argument("--episodes", type=int, default=800)
    ap.add_argument("--sources", type=int, default=3000)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda")

    wm = load_world_model(args.ckpt, "cuda")
    mem = TopoMemory.load(args.topo, device="cuda")
    n = mem.leaders.shape[0]
    L = torch.stack([mem.latent(j) for j in range(n)]).float().to(dev)
    fwd = mem.rev.T.tocsr()

    files = sorted(glob.glob(f"{args.data}/ep_*.npz"))
    rng.shuffle(files)
    test_files, train_files = files[:100], files[100:100 + args.episodes]
    zp, pn, pk = rollout_samples(wm, mem, train_files)
    print(f"predicted samples: {len(pn)} from {len(train_files)} episodes")

    # hop counts from the samples' nodes (subsampled sources) and from random nodes (real-latent pairs)
    uniq = np.unique(pn)
    psrc = rng.choice(uniq, min(args.sources, len(uniq)), replace=False)
    keep = np.isin(pn, psrc)
    zp, pn = zp[torch.from_numpy(keep).to(dev)], pn[keep]
    row = {int(s): i for i, s in enumerate(psrc)}
    prow = torch.from_numpy(np.array([row[int(x)] for x in pn])).to(dev)
    HP = torch.from_numpy(np.minimum(dijkstra(fwd, indices=psrc, unweighted=True, limit=CAP), CAP).astype(np.float32)).to(dev)
    rsrc = rng.choice(n, args.sources, replace=False)
    HR = torch.from_numpy(np.minimum(dijkstra(fwd, indices=rsrc, unweighted=True, limit=CAP), CAP).astype(np.float32)).to(dev)
    rsrc_t = torch.from_numpy(rsrc).to(dev)
    print(f"kept predicted samples: {len(pn)}, sources {len(psrc)}")

    head = load_dist_head(args.ckpt.replace("latest.pt", "dist_head.pt"), dev).train()
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    pri, prj = torch.nonzero(HP < CAP, as_tuple=True)  # reachable (source row, target) for predicted sources
    rri, rrj = torch.nonzero(HR < CAP, as_tuple=True)
    # samples grouped by source row, to pick a sample whose node is that row's source
    order = torch.argsort(prow)
    starts = torch.searchsorted(prow[order], torch.arange(len(psrc), device=dev))
    counts = torch.bincount(prow, minlength=len(psrc))
    q = args.batch // 4
    for step in range(args.steps):
        # predicted-latent pairs: half near targets, half random
        r = torch.randint(len(pri), (q,), device=dev)
        rows = torch.cat([pri[r], torch.randint(len(psrc), (q,), device=dev)])
        tj = torch.cat([prj[r], torch.randint(n, (q,), device=dev)])
        pick = order[starts[rows] + (torch.rand(len(rows), device=dev) * counts[rows]).long()]
        a1, b1, y1 = zp[pick], L[tj], HP[rows, tj]
        # real-latent pairs (keep what the head already knows)
        r = torch.randint(len(rri), (q,), device=dev)
        rows = torch.cat([rri[r], torch.randint(len(rsrc), (q,), device=dev)])
        tj = torch.cat([rrj[r], torch.randint(n, (q,), device=dev)])
        a2, b2, y2 = L[rsrc_t[rows]], L[tj], HR[rows, tj]
        a, b, y = torch.cat([a1, a2]), torch.cat([b1, b2]), torch.cat([y1, y2])
        loss = (torch.log1p(head(a, b)) - torch.log1p(y)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 3000 == 0 or step == args.steps - 1:
            print(f"step {step:6d} loss {loss.item():.4f}")
    head.eval()

    # eval on held-out episodes: predicted latents vs true hops, old head vs new head vs L2
    old = load_dist_head(args.ckpt.replace("latest.pt", "dist_head.pt"), dev)
    zt, tn, tk = rollout_samples(wm, mem, test_files)
    tsrc = rng.choice(np.unique(tn), min(400, len(np.unique(tn))), replace=False)
    m = np.isin(tn, tsrc)
    zt, tn, tk = zt[torch.from_numpy(m).to(dev)], tn[m], tk[m]
    HT = np.minimum(dijkstra(fwd, indices=tsrc, unweighted=True, limit=CAP), CAP)
    trow = {int(s): i for i, s in enumerate(tsrc)}
    idx = rng.integers(0, len(tn), 20000)
    tj = np.where(rng.random(20000) < 0.5, rng.integers(0, n, 20000), 0)
    for i, s in enumerate(idx):  # half the targets near the source
        if tj[i] == 0:
            near = np.flatnonzero(HT[trow[int(tn[s])]] < CAP)
            tj[i] = rng.choice(near)
    y = HT[[trow[int(tn[s])] for s in idx], tj]
    ok = y < CAP
    with torch.no_grad():
        a, b = zt[torch.from_numpy(idx).to(dev)], L[torch.from_numpy(tj).to(dev)]
        res = {}
        for name, f in (("new_head", head), ("old_head", old)):
            p = f(a, b).cpu().numpy()
            res[name] = dict(spearman=float(spearmanr(p[ok], y[ok])[0]), mae=float(np.abs(p[ok] - y[ok]).mean()),
                             mae_near10=float(np.abs(p[ok & (y <= 10)] - y[ok & (y <= 10)]).mean()))
        l2 = (a - b).norm(dim=1).cpu().numpy()
        res["l2"] = dict(spearman=float(spearmanr(l2[ok], y[ok])[0]))
    res["pairs"] = int(ok.sum())
    print(json.dumps(res, indent=1))
    out = Path(args.out or args.ckpt.replace("latest.pt", "dist_head_pred.pt"))
    torch.save(dict(state=head.state_dict(), dim=L.shape[1], hidden=512, cap=CAP, topo=args.topo, eval=res), out)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
