"""Projection heads: small networks that map frozen encoder features into the anchor text space.

A head is two layers (Linear -> GELU -> Linear), then normalization onto the unit sphere.
It is trained with InfoNCE: in each batch, every item should land closer to its own caption
than to the other captions in the batch. The anchor text vectors stay fixed; only the head learns.

Direct image-audio heads for E5 will be added here later.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def l2n(x):
    """Normalize rows to length 1 (works on numpy arrays and torch tensors)."""
    if isinstance(x, np.ndarray):
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    return F.normalize(x, dim=-1)


class Head(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=1024):
        super().__init__()
        if hidden:
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))
        else:                                   # hidden: 0 in the config -> plain linear map
            self.net = nn.Linear(in_dim, out_dim)
        self.in_dim, self.out_dim, self.hidden = in_dim, out_dim, hidden

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)

    def save(self, path, **meta):
        torch.save({"state": self.state_dict(), "in_dim": self.in_dim, "out_dim": self.out_dim,
                    "hidden": self.hidden, "meta": meta}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        head = cls(ck["in_dim"], ck["out_dim"], ck["hidden"])
        head.load_state_dict(ck["state"])
        return head.eval(), ck.get("meta", {})


def info_nce(a, b, temperature):
    """Symmetric contrastive loss: row i of a should match row i of b, and nothing else."""
    logits = a @ b.T / temperature
    target = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))


@torch.no_grad()
def project(head, feats, batch=16384):
    """Run a trained head over raw encoder features -> unit vectors in the anchor space (numpy)."""
    dev = device()
    head = head.to(dev).eval()
    x = torch.as_tensor(np.asarray(feats, dtype=np.float32))
    out = [head(l2n(x[s:s + batch].to(dev))).cpu() for s in range(0, len(x), batch)]
    return torch.cat(out).numpy()


@torch.no_grad()
def retrieval_r1(items, texts, text_item):
    """R@1 both ways between unit item vectors and unit caption vectors (torch, same device).
    text_item[j] = index of the item caption j describes. An item counts as found if its top
    caption is any of its own captions."""
    t2i, i2t_best = [], torch.full((len(items),), -1.0, device=items.device)
    i2t_arg = torch.zeros(len(items), dtype=torch.long, device=items.device)
    for s in range(0, len(texts), 8192):
        sims = texts[s:s + 8192] @ items.T                       # (chunk, n_items)
        t2i.append(sims.argmax(1) == text_item[s:s + 8192])
        best, arg = sims.max(0)                                   # best caption in this chunk, per item
        better = best > i2t_best
        i2t_best[better], i2t_arg[better] = best[better], arg[better] + s
    t2i = torch.cat(t2i).float().mean().item()
    i2t = (text_item[i2t_arg] == torch.arange(len(items), device=items.device)).float().mean().item()
    return {"text->item R@1": 100 * t2i, "item->text R@1": 100 * i2t}


def train_bridge_head(train, val, hp, seed, log=print):
    """Train one head: modality features -> fixed anchor text space.

    train, val: dicts with
        items      (n_items, d_in)  raw encoder features of images / audio clips
        texts      (n_caps, d_txt)  anchor text features, one row per caption
        text_item  (n_caps,)        which item each caption describes
    hp: the `heads:` block of the config.
    Each epoch takes one random caption per item, so the same item never appears twice in a
    batch (it would otherwise count as its own negative). Keeps the epoch with the best mean
    validation R@1. Returns (head on cpu, history list).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = device()

    def to_dev(d):
        return (l2n(torch.as_tensor(d["items"], dtype=torch.float32, device=dev)),
                l2n(torch.as_tensor(d["texts"], dtype=torch.float32, device=dev)),
                torch.as_tensor(d["text_item"], dtype=torch.long, device=dev))

    X, T, ti = to_dev(train)
    Xv, Tv, tiv = to_dev(val)
    head = Head(X.shape[1], T.shape[1], hp["hidden"]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])

    caps_of = [[] for _ in range(len(X))]                         # caption rows of each item
    for j, i in enumerate(train["text_item"]):
        caps_of[int(i)].append(j)
    items = np.array([i for i in range(len(X)) if caps_of[i]])
    bs = min(hp["batch_size"], len(items))
    steps_per_epoch = len(items) // bs
    total = steps_per_epoch * hp["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / max(total, 1))))

    best, best_state, history = -1.0, None, []
    for ep in range(1, hp["epochs"] + 1):
        head.train()
        perm = rng.permutation(items)
        caps = np.array([caps_of[i][rng.integers(len(caps_of[i]))] for i in perm])
        tot = 0.0
        for s in range(steps_per_epoch):
            ii = torch.as_tensor(perm[s * bs:(s + 1) * bs], device=dev)
            cc = torch.as_tensor(caps[s * bs:(s + 1) * bs], device=dev)
            loss = info_nce(head(X[ii]), T[cc], hp["temperature"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()

        head.eval()
        with torch.no_grad():
            r = retrieval_r1(head(Xv), Tv, tiv)
        score = 0.5 * (r["text->item R@1"] + r["item->text R@1"])
        history.append({"epoch": ep, "train_loss": tot / max(steps_per_epoch, 1), **r})
        mark = ""
        if score > best:
            best, mark = score, "  *best"
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        log(f"    epoch {ep:2d}  loss {history[-1]['train_loss']:.3f}  "
            f"val text->item R@1 {r['text->item R@1']:5.1f}  item->text R@1 {r['item->text R@1']:5.1f}{mark}")

    head.load_state_dict(best_state)
    return head.cpu().eval(), history
