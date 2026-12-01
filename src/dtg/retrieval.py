"""The shared retrieval evaluation. Every method, ours or Charu's, is scored by `evaluate` on the
same candidate pools, so all numbers in the paper are comparable.

Protocol:
  - test clips: the VGGSound test clips that pass the leakage check, in one of two fixed splits
    (dev for choosing settings, test for reported numbers; see leakage.load_split)
  - pools: `n_pools` random sets of `pool_size` clips, drawn with a fixed seed from the sorted ids,
    so anyone who uses make_pools gets exactly the same pools
  - in each pool, every clip's frame queries the pool's audio (and the reverse)
  - a hit counts only if the query's own partner is ranked within the top k
  - recall@k = % of queries that hit, averaged over the pools
"""
import numpy as np

POOL_SEED = 0          # fixed for the whole project: never tie it to a head's training seed


def make_pools(ids, pool_size=1000, n_pools=5, seed=POOL_SEED):
    """Candidate pools as index arrays into `ids`, reproducible from the ids alone."""
    order = np.argsort(np.asarray(ids).astype(str))            # independent of the input order
    rng = np.random.default_rng(seed)
    size = min(pool_size, len(ids))
    return [order[np.sort(rng.choice(len(ids), size=size, replace=False))] for _ in range(n_pools)]


def _scores(Q, C, penalty):
    sims = Q @ C.T
    return sims if penalty is None else sims - penalty[None, :]


def _ranks(Q, C, penalty=None):
    """0-based rank of the true partner (C[i] for Q[i]) among all of C."""
    s = _scores(Q, C, penalty)
    return (s > np.diag(s)[:, None]).sum(1)


def _margins(Q, C, penalty=None):
    """score(true partner) - score(best wrong candidate), per query. Positive: partner ranked first."""
    s = _scores(Q, C, penalty)
    true = np.diag(s).copy()
    np.fill_diagonal(s, -np.inf)
    return true - s.max(1)


def evaluate_direction(Q, C, pools, ks=(1, 5, 10), penalty=None):
    """One retrieval direction. Q[i] (query) and C[i] (candidate) belong to the same clip.
    Returns recall@k (%) averaged over the pools, the median margin, and the score spread (the
    typical std of one query's scores over its candidates: the scale rankings change on).
    penalty: optional per-candidate value subtracted from every score (hubness correction)."""
    ranks = [_ranks(Q[p], C[p], None if penalty is None else penalty[p]) for p in pools]
    out = {f"R@{k}": float(np.mean([(r < k).mean() * 100 for r in ranks])) for k in ks}
    out["median margin"] = float(np.median(np.concatenate(
        [_margins(Q[p], C[p], None if penalty is None else penalty[p]) for p in pools])))
    out["score spread"] = float(np.mean([np.std(_scores(Q[p], C[p], None), axis=1).mean() for p in pools]))
    return out


def evaluate(img, aud, pools, ks=(1, 5, 10), pen_aud=None, pen_img=None):
    """img[i] and aud[i] are the unit vectors of the same clip. Both directions of
    evaluate_direction, with keys prefixed "image->audio " and "audio->image ".
    pen_aud / pen_img: per-candidate penalties for audio candidates (image->audio) and image
    candidates (audio->image), used for hubness correction (csls_penalty)."""
    out = {}
    for name, Q, C, pen in (("image->audio", img, aud, pen_aud), ("audio->image", aud, img, pen_img)):
        out.update({f"{name} {k}": v for k, v in evaluate_direction(Q, C, pools, ks, pen).items()})
    return out


def bias_spread(delta_query, candidates, pools):
    """How much a query-side shift can reorder candidates: the spread (std) of Delta_query . y over
    the candidates of a pool, averaged over pools. Compare it with the score spread (evaluate):
    if it is much smaller, correcting the query cannot change rankings much, whatever the gap."""
    return float(np.mean([np.std(candidates[p] @ delta_query) for p in pools]))


def csls_penalty(candidates, query_bank, k=10, chunk=2048):
    """Hubness correction (CSLS, Conneau et al. 2018). A "hub" is a candidate that is close to
    almost every query and so gets retrieved for everything. Its popularity is measured against a
    bank of queries from TRAINING data (never test pairs): r(c) = mean cosine of c to its k nearest
    bank queries. CSLS ranks by 2 cos(q, c) - r(q) - r(c); r(q) is the same for every candidate of
    one query, so ranking by cos(q, c) - r(c) / 2 gives the same order. Returns r(c) / 2."""
    pen = np.empty(len(candidates), np.float32)
    for s in range(0, len(candidates), chunk):
        sims = candidates[s:s + chunk] @ query_bank.T
        top = np.partition(sims, -k, axis=1)[:, -k:]
        pen[s:s + chunk] = top.mean(1) / 2
    return pen


def hubness_direction(Q, C, pools, k=10, ks=(1, 5, 10), penalty=None):
    """Recall and hubness in one pass (E4). N_k(c) = number of queries of the pool whose top k contains
    candidate c (mean k). Returns R@ks (%), 'skew' (skewness of N_k), 'top1 share' (share of all top-k
    slots held by the 1% most frequent candidates, %), 'antihubs' (% of candidates in no top-k list)."""
    from scipy.stats import skew
    acc = {f"R@{kk}": [] for kk in ks} | {"skew": [], "top1 share": [], "antihubs": []}
    for p in pools:
        s = Q[p] @ C[p].T
        if penalty is not None:
            s = s - penalty[p][None, :]
        true = np.diag(s).copy()
        ranks = (s > true[:, None]).sum(1)
        for kk in ks:
            acc[f"R@{kk}"].append((ranks < kk).mean() * 100)
        top = np.argpartition(-s, k - 1, axis=1)[:, :k]
        n = np.bincount(top.ravel(), minlength=len(p))
        acc["skew"].append(float(skew(n)))
        acc["top1 share"].append(np.sort(n)[::-1][:max(1, len(p) // 100)].sum() / n.sum() * 100)
        acc["antihubs"].append((n == 0).mean() * 100)
    return {m: float(np.mean(v)) for m, v in acc.items()}
