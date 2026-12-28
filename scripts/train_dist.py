"""Distance head: learn how many steps apart two screens are, on top of the frozen encoder.

The planner's latent cost is the L2 distance between embeddings, which measures how alike two
screens look, not how far apart they are on foot (a goal behind a wall looks near). This head
learns d(z_a, z_b) ~ walking steps from a to b. The encoder and predictor stay frozen, so the
vector space, the memory and every earlier result stay valid.

Labels: hop counts on the topological memory graph (directed: ledges are one-way), from pixels
only. Generalisation test 1: 15 % of the nodes are held out of training. Test 2: the forest test
set, against true walking distances (geodesic.py, RAM, evaluation only).

    uv run python scripts/train_dist.py --ckpt runs/jepa_v8/latest.pt \
        --topo runs/jepa_v8/topo_r1_doors_pix0.5.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr

from gb_nav_jepa.topo import TopoMemory
from gb_nav_jepa.wm import load_world_model

CAP = 64  # hop counts above this (or unreachable) are treated as "far"


class DistHead(nn.Module):
    """d(a, b) >= 0 in steps; asymmetric on purpose (ledges)."""

    def __init__(self, dim: int, hidden: int = 512):
        super().__init__()
        self.mu = nn.Parameter(torch.zeros(dim), requires_grad=False)
        self.sd = nn.Parameter(torch.ones(dim), requires_grad=False)
        self.net = nn.Sequential(nn.Linear(3 * dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a, b = torch.broadcast_tensors((a - self.mu) / self.sd, (b - self.mu) / self.sd)
        y = self.net(torch.cat([a, b, a - b], -1)).squeeze(-1)  # predicts log1p(steps)
        return torch.expm1(nn.functional.softplus(y))


def load_dist_head(path: str | Path, device) -> DistHead:
    blob = torch.load(path, map_location=device, weights_only=False)
    head = DistHead(blob["dim"], blob["hidden"]).to(device)
    head.load_state_dict(blob["state"])
    return head.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/jepa_v8/latest.pt")
    ap.add_argument("--topo", default="runs/jepa_v8/topo_r1_doors_pix0.5.pt")
    ap.add_argument("--testset", default="states/testset_forest.npz")
    ap.add_argument("--sources", type=int, default=3000)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--noise", type=float, default=0.1, help="input noise in latent std units (predicted latents are not exact)")
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mem = TopoMemory.load(args.topo, device=str(dev))
    n = mem.leaders.shape[0]
    L = torch.stack([mem.latent(j) for j in range(n)]).float().to(dev)  # [N, D] node latents
    fwd = mem.rev.T.tocsr()  # edge u -> v
    test_nodes = rng.random(n) < args.holdout
    src = rng.choice(np.flatnonzero(~test_nodes), min(args.sources, int((~test_nodes).sum())), replace=False)
    H = dijkstra(fwd, indices=src, unweighted=True, limit=CAP)  # [S, N] hops, inf beyond CAP
    H = np.minimum(H, CAP).astype(np.float32)
    print(f"nodes {n}, sources {len(src)}, reachable within {CAP}: {(H < CAP).mean():.1%}")

    # extra sources from held-out nodes, for the test only
    tsrc = rng.choice(np.flatnonzero(test_nodes), min(500, int(test_nodes.sum())), replace=False)
    HT = np.minimum(dijkstra(fwd, indices=tsrc, unweighted=True, limit=CAP), CAP).astype(np.float32)

    head = DistHead(L.shape[1]).to(dev)
    head.mu.data, head.sd.data = L.mean(0), L.std(0) + 1e-6
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    Ht = torch.from_numpy(H).to(dev)
    train_t = torch.from_numpy(np.flatnonzero(~test_nodes)).to(dev)
    src_t = torch.from_numpy(src).to(dev)
    ni, nj = np.nonzero((H < CAP) & ~test_nodes[None])  # all reachable training pairs (source row, target node)
    ni, nj = torch.from_numpy(ni).to(dev), torch.from_numpy(nj).to(dev)
    print(f"reachable training pairs: {len(ni)}")
    for step in range(args.steps):
        # half the pairs reachable within CAP (the range that matters), half random (mostly "far")
        k = args.batch // 2
        r = torch.randint(len(ni), (k,), device=dev)
        i = torch.cat([ni[r], torch.randint(len(src), (args.batch - k,), device=dev)])
        j = torch.cat([nj[r], train_t[torch.randint(len(train_t), (args.batch - k,), device=dev)]])
        y = Ht[i, j]
        a = L[src_t[i]] + args.noise * head.sd * torch.randn_like(L[src_t[i]])
        b = L[j]
        pred_log = torch.log1p(head(a, b))
        loss = (pred_log - torch.log1p(y)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0 or step == args.steps - 1:
            print(f"step {step:6d} loss {loss.item():.4f}")

    head.eval()
    out = Path(args.out or args.ckpt.replace("latest.pt", "dist_head.pt"))
    torch.save(dict(state=head.state_dict(), dim=L.shape[1], hidden=512, cap=CAP, topo=args.topo), out)
    res = {}
    with torch.no_grad():
        # test 1: pairs whose source and target are both held-out nodes (screens never trained on)
        tt = np.flatnonzero(test_nodes)
        ii = rng.integers(0, len(tsrc), 20000)
        jj = rng.choice(tt, 20000)
        y = HT[ii, jj]
        m = y < CAP
        a, b = L[torch.from_numpy(tsrc[ii]).to(dev)], L[torch.from_numpy(jj).to(dev)]
        p = head(a, b).cpu().numpy()
        l2 = (a - b).norm(dim=1).cpu().numpy()
        res["heldout_nodes"] = dict(pairs=int(m.sum()), spearman_head=float(spearmanr(p[m], y[m])[0]),
                                    spearman_l2=float(spearmanr(l2[m], y[m])[0]),
                                    mae_steps_head=float(np.abs(p[m] - y[m]).mean()))
        # test 2: forest test screens vs true walking distance (RAM ground truth, evaluation only)
        if args.testset and Path(args.testset).exists():
            wm = load_world_model(args.ckpt, str(dev))
            t = np.load(args.testset, allow_pickle=True)
            geo = np.load(args.testset.replace(".npz", "_geo.npy"))
            Z = wm.encode(t["frames"]).float()
            ia, ib = np.nonzero(geo > 0)
            g = geo[ia, ib].astype(np.float32)
            p = head(Z[ia], Z[ib]).cpu().numpy()
            l2 = (Z[ia] - Z[ib]).norm(dim=1).cpu().numpy()
            res["forest_testset"] = dict(pairs=len(g), spearman_head=float(spearmanr(p, g)[0]),
                                         spearman_l2=float(spearmanr(l2, g)[0]),
                                         mae_steps_head=float(np.abs(np.minimum(p, CAP) - np.minimum(g, CAP)).mean()))
            # the failure the head should fix: pairs that look close (small L2) but are far on foot
            q = np.quantile(l2, 0.2)
            trap = (l2 <= q) & (g >= 20)
            res["forest_testset"]["look_close_far_pairs"] = int(trap.sum())
            if trap.any():
                res["forest_testset"]["head_steps_on_those"] = float(np.median(p[trap]))
                res["forest_testset"]["true_steps_on_those"] = float(np.median(g[trap]))
    print(json.dumps(res, indent=1))
    torch.save(dict(state=head.state_dict(), dim=L.shape[1], hidden=512, cap=CAP, topo=args.topo, eval=res), out)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
