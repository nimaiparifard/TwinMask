"""Phase 1/3 — train and evaluate TwinMask-S (token-level joint masked diffusion)."""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F


from .common import ROOT, lp_metrics, probe_nc, sample_t, save_json, set_seed, training_edge_loss
from .data import load, prepare
from .heart import load_heart, rank_metrics
from .model import MASKED, TwinMask
from .sampler import SubgraphSampler

CKPT = os.path.join(ROOT, "checkpoints")
DEV = "cuda"
MASK_ID = 50264  # shared by the supported RoBERTa checkpoints


def to_dev(b):
    return {k: v.to(DEV, non_blocking=True) for k, v in b.items()}


def corrupt(b, t_x, t_a, gen=None, text_rows=None):
    """Absorbing-state corruption. text_rows (B,k) bool: restrict text masking to these nodes."""
    ids, attn, valid, state = b["ids"], b["attn"], b["valid"], b["state"]
    B, k, L = ids.shape
    maskable = b["maskable"]
    if text_rows is not None:
        maskable = maskable & text_rows[:, :, None]
    r = torch.rand(ids.shape, device=ids.device, generator=gen)
    tmask = maskable & (r < t_x[:, None, None])
    ids_in = torch.where(tmask, b["mask_id"], ids)
    iu = torch.triu(torch.ones(k, k, dtype=torch.bool, device=ids.device), 1)[None]
    pairs = iu & valid[:, :, None] & valid[:, None, :]
    re = torch.rand(B, k, k, device=ids.device, generator=gen)
    emask = pairs & (re < t_a[:, None, None])
    emask = emask | (b["forced"] & pairs)
    emask = emask | emask.transpose(1, 2)
    state_in = torch.where(emask, torch.full_like(state, MASKED), state)
    return ids_in, tmask, state_in, emask & iu, pairs, maskable


def forward_losses(model, b, t_x, t_a, gen=None, text_rows=None, reduce=True, *, edge_objective="bce", stats=None, edge_model_time=None, prepared=None):
    corruption = corrupt(b, t_x, t_a, gen, text_rows) if prepared is None else prepared
    ids_in, tmask, state_in, emask, pairs, maskable = corruption
    B, k, L = ids_in.shape
    clock = t_a if edge_model_time is None else edge_model_time
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h, x, elog = model(ids_in, b["attn"], b["valid"], state_in, t_x, clock)
    sel = tmask.view(B * k, L)
    tok_nll = torch.zeros(B, device=DEV); tok_cnt = torch.zeros(B, device=DEV); tok_hit = torch.zeros(B, device=DEV)
    if sel.any():
        xs = x[sel]
        tgt = b["ids"].view(B * k, L)[sel].long()
        bidx = (torch.arange(B * k, device=DEV) // k)[:, None].expand(B * k, L)[sel]
        for c in range(0, xs.shape[0], 2048):  # chunked LM head keeps the 50k-vocab logits small
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model.token_logits(xs[c:c + 2048])
            nll = F.cross_entropy(lg.float(), tgt[c:c + 2048], reduction="none")
            tok_nll = tok_nll.index_add(0, bidx[c:c + 2048], nll)
            tok_cnt.index_add_(0, bidx[c:c + 2048], torch.ones_like(nll))
            tok_hit.index_add_(0, bidx[c:c + 2048], (lg.argmax(-1) == tgt[c:c + 2048]).float())
    pairs = pairs & b["edge_supervised"]
    emask = emask & pairs
    bce = F.binary_cross_entropy_with_logits(elog.float(), b["adj"].float(), reduction="none")
    e_nll = (bce * emask).sum((1, 2))
    e_cnt = emask.sum((1, 2)).float()
    if stats is not None:
        stats.update(masked_tokens=int(tok_cnt.sum()), masked_edges=int(e_cnt.sum()),
                     masked_positive_edges=int((b["adj"].bool() & emask).sum()))
    if not reduce:
        return dict(tok_nll=tok_nll, tok_cnt=tok_cnt, tok_hit=tok_hit, e_nll=e_nll, e_cnt=e_cnt,
                    elog=elog.float(), emask=emask, h=h.float(),
                    n_tok=maskable.sum((1, 2)).float(), n_pair=pairs.sum((1, 2)).float())
    # Low-variance training objective: mean CE over masked items (pooled over the batch).
    # E[#masked] = t*N, so this matches the 1/t-weighted ELBO up to per-sample reweighting, without the
    # huge-weight outliers that small t produces on short sequences / few edge variables.
    # (The exact 1/t-weighted NELBO is used for evaluation in phase2.nelbo.)
    Lx = tok_nll.sum() / tok_cnt.sum().clamp(min=1)
    La = e_nll.sum() / e_cnt.sum().clamp(min=1)
    if edge_objective != "bce" and emask.any():
        La = training_edge_loss(elog[emask].float(), b["adj"][emask], edge_objective)
    return Lx, La


def sample_times(variant, B, distribution="stratified"):
    def draw():
        if distribution == "uniform":
            return torch.rand(B, device=DEV)
        if distribution == "beta":
            shape = torch.tensor(0.5, device=DEV)
            return torch.distributions.Beta(shape, shape).sample((B,))
        return sample_t(B, DEV)

    if variant in ("edge_only",):
        return torch.zeros(B, device=DEV), draw()
    if variant == "text_only":
        return draw(), torch.zeros(B, device=DEV)
    t_x = draw()
    if variant == "tied":
        return t_x, t_x.clone()
    return t_x, draw()


def topo_of(variant):
    return {"static": "static", "notopo": "none", "notopo_full": "full_none"}.get(variant, "dynamic")


def train(name, variant="joint", steps=3000, bs=16, k=16, lam=1.0, seed=0, log_every=100, lm_lr=2e-5,
          *, data=None, lr=3e-4, weight_decay=.01, warmup_ratio=None, clip=1., mask_distribution="stratified",
          loss_scale="raw", checkpoint="auto", checkpoint_dir=CKPT, val_every=250, val_cap=300,
          keep_checkpoints=False, tiny=False, edge_objective="bce", edge_targets="all", holdout_text=False,
          anchor_clock="aligned", target_coverage=None, failure_dir=None):
    set_seed(seed)
    d = load(name) if data is None else data
    topology_free = variant == "notopo_full"
    hidden_text = (d["val_mask"] | d["test_mask"]) if holdout_text else None
    S = SubgraphSampler(d, k=k, seed=seed, topology_free=topology_free, hidden_text=hidden_text)
    model = TwinMask(topo=topo_of(variant)).to(DEV)
    new = [p for n_, p in model.named_parameters() if not n_.startswith("lm.")]
    old = [p for n_, p in model.named_parameters() if n_.startswith("lm.")]
    opt = torch.optim.AdamW([{"params": old, "lr": lm_lr}, {"params": new, "lr": lr}],
                            weight_decay=0. if tiny else weight_decay)
    warm = 200 if warmup_ratio is None else max(1, round(warmup_ratio * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * max(0.05, 1 - s / steps))
    t0 = time.time()
    hist = []
    vrng = np.random.default_rng(99)
    vpos = subsample(d["val_pos"], val_cap, vrng)
    vneg = subsample(d["val_neg"], val_cap, vrng)
    Sv = SubgraphSampler(d, k=k, seed=99, topology_free=topology_free)
    edge_batches = [] if variant == "text_only" else [
        list(pair_batches(Sv, pairs, k=k, bs=bs)) for pairs in (vpos, vneg)]
    nodes = np.flatnonzero(d["val_mask"].numpy() & ~Sv.cold)
    nodes = vrng.choice(nodes, min(val_cap, len(nodes)), replace=False)
    text_batches = [] if variant == "edge_only" else [
        Sv.build([Sv.gather([int(u)], k) for u in nodes[start:start+bs]])
        for start in range(0, len(nodes), bs)]
    text_batches = prepare_validation_text(text_batches)
    score_best = {}
    vocab_log = math.log(model.lm.config.vocab_size)
    selected = checkpoint if checkpoint != "auto" else (
        "best-text" if variant == "text_only" else "best-edge")
    os.makedirs(checkpoint_dir, exist_ok=True)
    stem = os.path.join(checkpoint_dir, f"{name}_{variant}_s{seed}")
    model.train(not tiny)
    fixed_batch = None
    anchored = edge_targets == "anchor" and variant != "text_only" and not tiny
    if tiny:
        used, groups = set(), []
        if bs*k > len(S.warm):
            raise ValueError("Tiny test requires batch size times subgraph size distinct warm nodes")
        for _ in range(bs):
            remaining = np.setdiff1d(S.warm, list(used))
            anchor = S.rng.choice(remaining)
            nodes = [node for node in S.gather([anchor]) if node not in used]
            filler = np.setdiff1d(remaining, nodes)
            nodes.extend(S.rng.choice(filler, k-len(nodes), replace=False).tolist())
            used.update(nodes)
            groups.append(nodes)
        fixed_batch = to_dev(S.build(groups))
        hist.append(dict(fixed_warm_nodes=len(used), fixed_mask_seed=17, dropout=0., weight_decay=0.))
    observed = set()
    exposures = 0
    for step in range(1, steps + 1):
        if tiny:
            batch = fixed_batch
        else:
            batch = to_dev(S.anchored_edge_batch(bs) if anchored else S.train_batch(bs))
        t_x, t_a = sample_times(variant, bs, mask_distribution)
        gen = None
        if tiny:
            t_x = torch.full_like(t_x, 0. if variant == "edge_only" else .5)
            t_a = torch.full_like(t_a, 0. if variant == "text_only" else .5)
            gen = torch.Generator(device=DEV).manual_seed(17)
        clock = None
        if anchored:
            n = batch["valid"].sum(1).float()
            clock = t_a if anchor_clock == "sampled" else 2/(n*(n-1)).clamp_min(2)
            t_a = torch.zeros_like(t_a)
        should_log = step == 1 or step % log_every == 0 or step == steps
        stats = {} if should_log else None
        prepared = None if target_coverage is None and failure_dir is None else corrupt(batch, t_x, t_a, gen)
        Lx, La = forward_losses(model, batch, t_x, t_a, gen=gen, edge_objective=edge_objective,
                                stats=stats, edge_model_time=clock, prepared=prepared)
        if target_coverage is not None:
            graph, row, col = (prepared[3] & batch["edge_supervised"]).nonzero(as_tuple=True)
            u, v = batch["node_ids"][graph, row], batch["node_ids"][graph, col]
            observed.update((torch.minimum(u, v) * S.n + torch.maximum(u, v)).tolist())
            exposures += len(graph)
        loss = Lx / vocab_log + lam * La / math.log(2) if loss_scale == "chance" else Lx + lam * La
        if not loss.requires_grad:
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        try:
            if not torch.stack((Lx.detach(), La.detach(), loss.detach())).isfinite().all():
                raise FloatingPointError("Non-finite training loss")
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
        except (RuntimeError, FloatingPointError) as error:
            if isinstance(error, RuntimeError) and "non-finite" not in str(error):
                raise
            if failure_dir is not None:
                first_bad = next((name for name, p in model.named_parameters()
                                  if p.grad is not None and not p.grad.isfinite().all()), None)
                torch.save(dict(batch={key: value.detach().cpu() for key, value in batch.items()},
                                corruption=tuple(value.detach().cpu() for value in prepared),
                                text_time=t_x.cpu(), edge_time=t_a.cpu(),
                                edge_model_time=clock.cpu() if clock is not None else None),
                           os.path.join(failure_dir, "failure_batch.pt"))
                values = {"text_loss": Lx.item(), "edge_loss": La.item(), "loss": loss.item()}
                save_json(dict(step=step, first_nonfinite_gradient_parameter=first_bad,
                               error=str(error),
                               lr=[group["lr"] for group in opt.param_groups],
                               **{key: value if math.isfinite(value) else str(value)
                                  for key, value in values.items()}),
                          os.path.join(failure_dir, "failure_report.json"))
            raise FloatingPointError(f"Non-finite training loss or gradient norm at update {step}") from error
        opt.step()
        sched.step()
        if should_log:
            hist.append(dict(step=step, Lx=Lx.item(), La=La.item(), grad_norm=grad.item(),
                             sec=time.time() - t0, **stats))
            print(f"  [{name}/{variant}] {hist[-1]}", flush=True)
        if (step % val_every == 0 or step == steps) and not tiny:
            model.eval()
            values = validation_losses(model, text_batches, edge_batches)
            values["step"] = step
            hist.append(values)
            print(f"  validation {values}", flush=True)
            scores = {}
            if "val_ce" in values:
                scores["best-text"] = values["val_ce"]
            if "val_auc" in values:
                scores["best-edge"] = -values["val_auc"]
            if "val_ce" in values and "val_bce" in values:
                scores["best-joint"] = values["val_ce"]/vocab_log + values["val_bce"]/math.log(2)
                values["val_joint"] = scores["best-joint"]
            for key, score in scores.items():
                if key != selected and not keep_checkpoints:
                    continue
                if key not in score_best or score < score_best[key][0]:
                    score_best[key] = (score, step)
                    torch.save(model.state_dict(), f"{stem}_{key}.pt")
            model.train()
    if target_coverage is not None:
        target_coverage.update(sampled_edge_targets=exposures, unique_edge_pairs=len(observed))
    if keep_checkpoints:
        torch.save(model.state_dict(), f"{stem}_last.pt")
    if selected != "last" and not tiny:
        if selected not in score_best:
            raise ValueError(f"No validation observations for {selected} on {name}/{variant}")
        best_path = f"{stem}_{selected}.pt"
        model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
        if not keep_checkpoints:
            os.remove(best_path)
        hist.append(dict(checkpoint=selected, selected_step=score_best[selected][1], best_scores=score_best))
    torch.save(model.state_dict(), f"{stem}.pt")
    return model, hist, time.time() - t0


def prepare_validation_text(batches):
    gen = torch.Generator(device=DEV).manual_seed(99)
    prepared = []
    for batch in batches:
        b = to_dev(batch)
        shape = (len(b["ids"]),)
        rows = torch.zeros_like(b["valid"])
        rows[:, 0] = True
        tx, ta = torch.full(shape, .5, device=DEV), torch.zeros(shape, device=DEV)
        masks = corrupt(b, tx, ta, gen=gen, text_rows=rows)
        prepared.append((batch, tuple(value.cpu() for value in masks)))
    return prepared


@torch.no_grad()
def validation_losses(model, text_batches, edge_batches):
    metrics = {}
    nll = count = 0.
    for batch, masks in text_batches:
        b = to_dev(batch)
        shape = (len(b["ids"]),)
        out = forward_losses(model, b, torch.full(shape, .5, device=DEV), torch.zeros(shape, device=DEV),
                             reduce=False, prepared=tuple(mask.to(DEV) for mask in masks))
        nll += out["tok_nll"].sum().item()
        count += out["tok_cnt"].sum().item()
    if count:
        metrics["val_ce"] = nll / count
    if edge_batches and all(edge_batches):
        pos, neg = [score_pair_batches(model, batches) for batches in edge_batches]
        link = lp_metrics(pos, neg)
        metrics.update(val_auc=link["auc"], val_ap=link["ap"],
                       val_brier=.5 * ((1-pos).square().mean() + neg.square().mean()).item())
        metrics["val_bce"] = .5 * (-pos.clamp_min(1e-8).log().mean() -
                                   (1-neg).clamp_min(1e-8).log().mean()).item()
    return metrics


def load_model(name, variant, seed=0, *, checkpoint_dir=CKPT):
    m = TwinMask(topo=topo_of(variant)).to(DEV)
    m.load_state_dict(torch.load(os.path.join(checkpoint_dir, f"{name}_{variant}_s{seed}.pt"), map_location=DEV, weights_only=True))
    return m.eval()


# ------------------------------------------------------------------ evaluation
def pair_batches(S, pairs, mode="full", cold=False, bs=32, k=16):
    P = pairs.shape[1]
    for s in range(0, P, bs):
        chunk = pairs[:, s:s + bs].t().tolist()
        lists, unk = [], []
        for u, v in chunk:
            if cold:  # put the cold endpoint first
                if not S.cold[u]:
                    u, v = v, u
            if mode == "paironly":
                lists.append([u, v])
            else:
                lists.append(S.gather([u, v], k))
            unk.append([0] if cold else [])
        yield S.build(lists, mask_pairs=[[(0, 1)]] * len(lists), unknown_nodes=unk)


@torch.no_grad()
def score_pair_batches(model, batches, mode="full"):
    out = []
    for batch in batches:
        b = to_dev(batch)
        B = len(b["ids"])
        if mode == "textmasked":
            t_x = torch.ones(B, device=DEV)
        else:
            t_x = torch.zeros(B, device=DEV)
        # time input for edges: actual fraction of masked pairs
        npair = (b["valid"].sum(1).float() * (b["valid"].sum(1).float() - 1) / 2).clamp(min=1)
        t_a = ((b["forced"].sum((1, 2)) / 2).float() / npair).clamp(max=1)
        state_in = b["state"].masked_fill(b["forced"], MASKED)
        ids_in = torch.where(b["maskable"], b["mask_id"], b["ids"]) if mode == "textmasked" else b["ids"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, elog = model(ids_in, b["attn"], b["valid"], state_in, t_x, t_a)
        out.append(torch.sigmoid(elog[:, 0, 1].float()).cpu())
    return torch.cat(out)


def score_pairs(model, S, pairs, mode="full", cold=False, bs=32, k=16):
    return score_pair_batches(model, pair_batches(S, pairs, mode, cold, bs, k), mode)


@torch.no_grad()
def node_embeddings(model, S, nodes, bs=32, k=16):
    hs = []
    for s in range(0, len(nodes), bs):
        lists = [S.gather([int(u)], k) for u in nodes[s:s + bs]]
        b = to_dev(S.build(lists))
        B = len(lists)
        z = torch.zeros(B, device=DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _, _ = model(b["ids"], b["attn"], b["valid"], b["state"], z, z)
        hs.append(h[:, 0].float().cpu())
    return torch.cat(hs)


@torch.no_grad()
def text_completion(model, S, nodes, ratio, mode, bs=32, k=16, seed=0):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    tot = dict(nll=0.0, hit=0.0, cnt=0.0)
    for s in range(0, len(nodes), bs):
        lists = [[int(u)] if mode == "alone" else S.gather([int(u)], k) for u in nodes[s:s + bs]]
        b = to_dev(S.build(lists))
        B, kk = b["valid"].shape
        rows = torch.zeros(B, kk, dtype=torch.bool, device=DEV); rows[:, 0] = True
        t_x = torch.full((B,), ratio, device=DEV)
        t_a = torch.ones(B, device=DEV) if mode == "edges_masked" else torch.zeros(B, device=DEV)
        r = forward_losses(model, b, t_x, t_a, gen=gen, text_rows=rows, reduce=False)
        tot["nll"] += r["tok_nll"].sum().item(); tot["hit"] += r["tok_hit"].sum().item(); tot["cnt"] += r["tok_cnt"].sum().item()
    return dict(nll=tot["nll"] / tot["cnt"], acc=tot["hit"] / tot["cnt"]) if tot["cnt"] else dict(nll=None, acc=None)


def subsample(pairs, m, rng):
    if pairs.shape[1] <= m:
        return pairs
    return pairs[:, torch.from_numpy(rng.choice(pairs.shape[1], m, replace=False))]


def evaluate(model, name, variant, seed=0, k=16, max_pairs=2000, max_nc=None, n_text=500, *,
             data=None, checkpoint_dir=CKPT, heart=True):
    d = load(name) if data is None else data
    S = SubgraphSampler(d, k=k, seed=1234, topology_free=variant == "notopo_full")
    rng = np.random.default_rng(1234)
    res = dict(dataset=name, variant=variant, seed=seed)
    tp, tn = subsample(d["test_pos"], max_pairs, rng), subsample(d["test_neg"], max_pairs, rng)
    cp, cn = subsample(d["cold_pos"], max_pairs, rng), subsample(d["cold_neg"], max_pairs, rng)
    if variant != "text_only":
        for mode in ("full", "textmasked", "paironly"):
            res[f"lp_{mode}"] = lp_metrics(score_pairs(model, S, tp, mode, k=k), score_pairs(model, S, tn, mode, k=k))
        res["cold"] = lp_metrics(score_pairs(model, S, cp, "full", cold=True, k=k),
                                 score_pairs(model, S, cn, "full", cold=True, k=k))
        print(f"  LP {res['lp_full']}  cold {res['cold']}", flush=True)
        hr = load_heart(name) if heart else None
        if hr is not None:
            P, K = hr["neg"].shape[:2]
            ps = score_pairs(model, S, hr["pos"], "full", k=k)
            ns = score_pairs(model, S, hr["neg"].reshape(-1, 2).t(), "full", k=k, bs=64).view(P, K)
            res["heart"] = rank_metrics(ps, ns)
            print(f"  HeaRT {res['heart']}", flush=True)
    # node classification (linear probe on node states of clean subgraphs)
    n = d["num_nodes"]
    if max_nc is None or n <= max_nc:
        h = node_embeddings(model, S, np.arange(n), k=k)
        torch.save(h.half(), os.path.join(checkpoint_dir, f"emb_{name}_{variant}_s{seed}.pt"))
        res["nc"] = probe_nc(h, d, seed)
    else:  # large graph: probe on a subsample of train + test nodes
        tr = np.nonzero(d["train_mask"].numpy())[0]; te = np.nonzero(d["test_mask"].numpy())[0]
        tr = rng.choice(tr, min(len(tr), max_nc // 2), replace=False); te = rng.choice(te, min(len(te), max_nc // 2), replace=False)
        idx = np.r_[tr, te]
        h = torch.zeros(n, model.lm.config.hidden_size); h[idx] = node_embeddings(model, S, idx, k=k)
        dd = dict(d); m1 = torch.zeros(n, dtype=torch.bool); m1[tr] = True; m2 = torch.zeros(n, dtype=torch.bool); m2[te] = True
        dd["train_mask"], dd["test_mask"] = m1, m2
        res["nc"] = probe_nc(h, dd, seed, nodes=idx)
    print(f"  NC {res['nc']}", flush=True)
    if variant != "edge_only":
        te = np.nonzero(d["test_mask"].numpy())[0]
        te = rng.choice(te, min(n_text, len(te)), replace=False)
        res["text"] = {f"{mode}@{r}": text_completion(model, S, te, r, mode, k=k)
                       for r in (0.5, 1.0) for mode in ("ctx", "edges_masked", "alone")}
        print(f"  TEXT {res['text']}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cora")
    ap.add_argument("--variant", default="joint")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_pairs", type=int, default=2000)
    ap.add_argument("--max_nc", type=int, default=None)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--lm_lr", type=float, default=2e-5)
    ap.add_argument("--tag", default="phase1")
    ap.add_argument("--length", type=int, help="Use a fingerprinted RoBERTa token cache")
    ap.add_argument("--split-seed", type=int, default=0)
    a = ap.parse_args()
    d = None
    directory = CKPT
    if a.length is not None or a.split_seed != 0:
        cache = prepare(a.dataset, a.length or 64, split_seed=a.split_seed)
        d = load(a.dataset, cache=cache)
        directory = os.path.join(CKPT, "preprocessing", d["cache_metadata"]["fingerprint"])
    if a.eval_only:
        model, hist, sec = load_model(a.dataset, a.variant, a.seed, checkpoint_dir=directory), [], 0
    else:
        model, hist, sec = train(a.dataset, a.variant, a.steps, a.bs, a.k, seed=a.seed, lm_lr=a.lm_lr, data=d, checkpoint_dir=directory)
    model.eval()
    res = evaluate(model, a.dataset, a.variant, a.seed, a.k, a.max_pairs, a.max_nc, data=d, checkpoint_dir=directory,
                   heart=d is None)
    res.update(train_hist=hist, train_sec=sec, steps=a.steps)
    suffix = ""
    if d is not None:
        res.update(cache=d["cache_metadata"], truncation=d["truncation"])
        suffix = "_" + d["cache_metadata"]["fingerprint"][:16]
    print(save_json(res, a.tag, f"{a.dataset}_{a.variant}_s{a.seed}{suffix}.json"))
