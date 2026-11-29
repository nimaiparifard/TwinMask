"""Development-pool audits for CF-DIVE."""
import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

from cf_dive.experiment import entropy, fit, flips, trial
from cf_dive.graph import prepare


@torch.no_grad()
def probability_shift(nodes, proposals, degree, views, models, probs):
    candidates = proposals[nodes]
    row, col = (candidates >= 0).nonzero(as_tuple=True)
    src, dst = nodes[row], candidates[row, col]
    values = torch.zeros_like(candidates, dtype=torch.float32)
    for (x, total, _), model, prob in zip(views, models, probs):
        shifted = model(x[src], (total[src] + x[dst]) / (degree[src] + 1)).softmax(-1)
        values[row, col] += .5 * (shifted - prob[src]).abs().sum(-1) / len(models)
    return values.max(-1).values


def run(args):
    graph = prepare(args.dataset, "cuda", topology=args.topology, require_full_reference=True)
    views, degree, proposals, groups, y, classes = graph
    order = np.random.default_rng(args.split_seed).permutation(len(y))
    split = np.split(order, [int(.6 * len(y)), int(.8 * len(y))])
    train, valid, _ = split
    convergence = {}
    for updates in (20, 50, 100, 200, 500):
        outcomes = {method: trial(graph, args.seed, "validation", method, splits=split, updates=updates)
                    for method in ("random", "entropy", "disagreement", "combined")}
        convergence[str(updates)] = outcomes
    caps = {str(cap): trial(graph, args.seed, "validation", "combined", gamma=.5, splits=split,
                             updates=args.updates, candidate_cap=cap)
            for cap in (32, 64, 128, 256, 512)}
    rng = np.random.default_rng(args.seed)
    labeled = rng.choice(train, 16, replace=False)
    pool = np.setdiff1d(train, labeled)

    def fitted(nodes):
        return [fit(v, y, nodes, classes, args.seed*100+i, updates=args.updates) for i, v in enumerate(views)]

    def accuracy(prob):
        return float((prob[valid].argmax(-1).cpu() == y[valid]).float().mean())

    model, probs = zip(*fitted(labeled))
    stack = torch.stack(probs)
    avg = stack.mean(0)
    baseline = accuracy(avg)
    baseline_nll = float(F.nll_loss(avg[valid].cpu().clamp_min(1e-12).log(), y[valid]))
    node_ids = torch.as_tensor(pool, device=avg.device)
    uncertainty = entropy(avg[node_ids])
    disagreement = uncertainty - entropy(stack[:, node_ids]).mean(0)
    cf, _ = flips(pool, proposals, degree, views, model, probs)
    shift = probability_shift(node_ids, proposals, degree, views, model, probs)
    x = F.normalize(views[0][0])
    diversity = 1 - (x[node_ids] @ x[labeled].T).max(-1).values
    base = ((uncertainty + disagreement) / np.log(classes)).cpu().numpy()
    combined = base + .5 * cf
    base_order = np.lexsort((pool, -base))
    full_order = np.lexsort((pool, -combined))[:8]
    missed = {str(cap): int((~np.isin(full_order, base_order[:cap])).sum())
              for cap in (32, 64, 128, 256, 512)}

    sample = rng.choice(len(pool), min(args.val_cap, len(pool)), replace=False)
    gain, nll_gain = [], []
    for idx in sample:
        prob = torch.stack([p for _, p in fitted(np.r_[labeled, pool[idx]])]).mean(0)
        gain.append(accuracy(prob) - baseline)
        nll_gain.append(baseline_nll - float(F.nll_loss(prob[valid].cpu().clamp_min(1e-12).log(), y[valid])))
    columns = dict(entropy=uncertainty.cpu().numpy(), disagreement=disagreement.cpu().numpy(), cf_flip=cf,
                   probability_shift=shift.cpu().numpy(), diversity=diversity.cpu().numpy(), combined=combined)

    def correlate(x, y):
        if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
            return None
        return float(spearmanr(x, y).statistic)

    return dict(classifier_convergence=convergence, candidate_caps=caps, missed_top8=missed,
                pool_nodes=pool[sample].tolist(), accuracy_gain=gain, nll_gain=nll_gain,
                scores={key: col[sample].tolist() for key, col in columns.items()},
                spearman={k: dict(accuracy=correlate(a[sample], gain), nll=correlate(a[sample], nll_gain))
                          for k, a in columns.items()})
