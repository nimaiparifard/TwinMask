"""Development-only TwinMask tuning and paired gradient-transfer experiments."""
import argparse
import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
import math
import subprocess

import numpy as np
import optuna
import torch
from torch.nn import functional as F

from scripts.research_ensemble import tick
from scripts.research_twinmask import MASK, UNKNOWN
from scripts.research_twinmask_v5 import (IsolatedTwin, RATES, clock_at, edge_loss, prepare_cases, reveal,
                                          text_loss)
from twinmask.audit_protocol import graph_split, induced_raw_split
from twinmask.common import save_json, set_seed, training_edge_loss


FAMILIES = ("mlm", "structure", "structure_gat", "text_link", "gae", "sage", "gat", "twinmask")
JOINT = ("sage", "gat", "twinmask")
CONVERGENCE = (32, 100, 300, 600, 1000)
LOCKED = (3107, 3137)
SEARCH_SPLIT = 3001


@dataclass(frozen=True)
class Config:
    lr: float = .003
    wd: float = .01
    width: int = 48
    depth: int = 2
    dropout: float = 0.
    edge_weight: float = 1.
    fusion: float = 1.
    modality_dropout: float = .2
    rollout: float = 0.
    lr_text: float = 1.
    lr_structure: float = 1.
    lr_fusion: float = 1.
    normalize: bool = False
    scheduler: str = "constant"
    structural_stats: bool = False
    text_encoder: str = "cnn"
    length: int = 16
    vocab_limit: int = 1024
    learned_gates: bool = False
    loss_scale: str = "raw"
    gradient_clip: float = 5.
    query_batch: int = 384
    warmup_ratio: float = 0.
    backbone_lr: float | None = None
    edge_objective: str = "bce"
    consistency_weight: float = 0.


def grouped_parameters(model):
    groups = {"text": [], "structure": [], "fusion_heads": []}
    for name, param in model.named_parameters():
        prefix = name.split(".")[0]
        tag = "text" if prefix in {"emb", "position", "local", "local_encoder", "pretrained_projection"} else (
            "structure" if prefix in {"structure", "layers"} else "fusion_heads")
        groups[tag].append(param)
    return groups


def combine_gradients(x, a, method):
    """Two-task projections on the intersection of differentiable parameters."""
    dot = x.dot(a)
    xx, aa = x.square().sum().clamp_min(1e-12), a.square().sum().clamp_min(1e-12)
    if method == "pcgrad":
        return x+a-dot.clamp(max=0)*(a/aa+x/xx)
    if method == "cagrad":
        average = (x+a)/2
        w = torch.linspace(0, 1, 65, device=x.device, dtype=x.dtype)
        norm = (w.square()*xx+(1-w).square()*aa+2*w*(1-w)*dot).clamp_min(1e-12).sqrt()
        objective = w*x.dot(average)+(1-w)*a.dot(average)+.4*average.norm()*norm
        best = w[objective.argmin()]
        direction = best*x+(1-best)*a
        return 2*(average+.4*average.norm()*direction/direction.norm().clamp_min(1e-8))
    return x+a


def gradient_step(losses, params, weight, method, probe, groups, loss_origin):
    tx, ta = losses
    a, b = [torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True) for loss in losses]
    shared = [i for i, (x, y) in enumerate(zip(a, b)) if x is not None and y is not None]
    record = {}
    if probe:
        lookup = {id(parameter): i for i, parameter in enumerate(params)}
        for label, members in {"shared": params, **groups}.items():
            indices = [lookup[id(p)] for p in members if id(p) in lookup]
            if not indices:
                continue
            group = {}
            for task, gradients in (("text", a), ("edge", b)):
                grad = torch.cat([(gradients[i] if gradients[i] is not None else
                                   torch.zeros_like(params[i])).detach().flatten() for i in indices])
                group.update({f"{task}_norm": float(grad.norm()),
                              f"{task}_zero_fraction": float((grad == 0).float().mean()),
                              f"{task}_nonfinite": int((~grad.isfinite()).sum())})
            jointly_used = [i for i in indices if a[i] is not None and b[i] is not None]
            group["cosine"] = None
            if jointly_used:
                x, y = (torch.cat([seq[i].flatten() for i in jointly_used]) for seq in (a, b))
                group["cosine"] = float(F.cosine_similarity(x, y, dim=0))
            record[label] = group
    wa, wb = weight
    if method == "gradnorm" and shared:
        x, y = (torch.cat([g[i].flatten() for i in shared]).norm().clamp_min(1e-9) for g in (a, b))
        rate = torch.stack((tx.detach(), ta.detach()))/loss_origin
        # Inverse gradient magnitude times relative training rate. Closed-form balancing proxy.
        weights = rate.sqrt()/torch.stack((x, y))
        wa, wb = (weights/weights.sum()*sum(weight)).tolist()
    for p, x, y in zip(params, a, b):
        p.grad = (wa*x if y is None and x is not None else wb*y if x is None and y is not None else
                  wa*x+wb*y if x is not None else None)
    if shared and method in ("pcgrad", "cagrad"):
        left = torch.cat([a[i].flatten()*wa for i in shared])
        right = torch.cat([b[i].flatten()*wb for i in shared])
        projected = combine_gradients(left, right, method)
        for i, grad in zip(shared, projected.split([params[i].numel() for i in shared])):
            params[i].grad = grad.reshape_as(params[i])
    return record


def protocol(name, seed):
    return induced_raw_split(name, seed) if name == "computer" else graph_split(name, seed)


def locked_protocol(search, split):
    """Partition the untouched search-test pool, then draw fresh fit/dev partitions."""
    data, base, positives, negatives, audit = search
    j = LOCKED.index(split)
    rng = torch.Generator().manual_seed(split)
    pool = torch.cat((base, *positives[:2]), 1)
    counts = [g.shape[1] for g in positives[:2]]
    fit, dev, new_base = torch.randperm(pool.shape[1], generator=rng).split(counts+[pool.shape[1]-sum(counts)])
    p_test = positives[2].chunk(2, 1)[j]
    n_test = negatives[2].chunk(2, 1)[j]
    pool_neg = torch.cat(negatives[:2], 1)
    neg_fit, neg_dev = torch.randperm(len(pool_neg.T), generator=rng).split(counts)
    order = torch.randperm(len(data["tokens"]), generator=torch.Generator().manual_seed(SEARCH_SPLIT+17))
    search_fit, search_dev, reserve = order.split([len(order)*3//5, len(order)//5,
                                                   len(order)-len(order)*3//5-len(order)//5])
    eligible = torch.cat((search_fit, search_dev))
    shuffled = eligible[torch.randperm(len(eligible), generator=rng)]
    held = reserve.chunk(2)[j]
    fit_nodes, dev_nodes = shuffled.split([len(search_fit), len(search_dev)])
    graph = pool[:, new_base]
    ps, qs = (pool[:, fit], pool[:, dev], p_test), (pool_neg[:, neg_fit], pool_neg[:, neg_dev], n_test)
    digest = sha256()
    for t in (graph, *ps, *qs, fit_nodes, dev_nodes, held):
        digest.update(t.contiguous().numpy().tobytes())
    return (data, graph, ps, qs, dict(audit, split_hash=digest.hexdigest(),
                                      locked_test_positive_count=p_test.shape[1],
                                      locked_test_node_count=len(held)), (fit_nodes, dev_nodes, held))


def build_cases(shared, split, config, device):
    data, base, positives, negatives, audit, *node_groups = shared
    common = data.get("capacity_vocabulary")
    make, ids, vocab, nodes = prepare_cases(data, base, positives, negatives, split, device, config.vocab_limit,
                                           length=config.length,
                                           fixed_vocab=common[:config.vocab_limit] if common is not None else None,
                                           node_groups=node_groups[0] if node_groups else None)
    return make, ids, vocab, nodes, audit


def sample_queries(case, rng, cap, state=None):
    x, a = case.x_index, case.a_index
    if state is not None:
        mask = state[0][x] == MASK
        x = tuple(i[mask] for i in x)
        a = a[state[1][a] == UNKNOWN]
    xi = torch.randperm(len(x[0]), device=a.device, generator=rng)[:cap]
    ai = torch.randperm(len(a), device=a.device, generator=rng)[:cap]
    return tuple(i[xi] for i in x), a[ai]


def restrict_edge_queries(case, queries, pool, rng, node_count=None):
    """Keep the original query counts by class while restricting supervised pairs."""
    masked = case.a_index
    u, v = case.pairs[:, masked]
    eligible = masked[torch.isin(u * (node_count or len(case.ids)) + v, pool, assume_unique=True)]
    selected = []
    for label in (0, 1):
        count = int((case.labels[queries] == label).sum())
        if not count:
            continue
        candidates = eligible[case.labels[eligible] == label]
        if not len(candidates):
            raise ValueError(f"No masked training targets of class {label} in the restricted pool")
        order = torch.randperm(len(candidates), device=queries.device, generator=rng)
        chosen = candidates[order[:count]]
        if len(chosen) < count:
            extra = torch.randint(len(candidates), (count-len(chosen),), device=queries.device, generator=rng)
            chosen = torch.cat((chosen, candidates[extra]))
        selected.append(chosen)
    return torch.cat(selected) if selected else queries


def metric_score(values, vocab, family):
    if family == "mlm":
        return values["text"]/math.log(vocab)
    if family not in JOINT:
        return values["edge"]/math.log(2)
    return (values["text"]/math.log(vocab)+values["edge"]/math.log(2))/2


@torch.no_grad()
def measure(model, cases, cap=384, *, common_prefix=16, calibration=False):
    from sklearn.metrics import average_precision_score, roc_auc_score

    sums = {k: [] for k in ("text", "edge", "token_accuracy", "edge_auc", "conditioning_text", "conditioning_edge")}
    if calibration:
        sums.update(edge_ap=[], edge_brier=[])
    for j, case in enumerate(cases):
        rng = torch.Generator(device=case.ids.device).manual_seed(80+j)
        x, a = sample_queries(case, rng, cap)
        common = x[1] < common_prefix
        x = tuple(i[common] for i in x)
        tx, ta = model.predict(case, text_query=x, edge_query=a)
        lx, la = text_loss(tx[0], case.ids[x]), edge_loss(ta[0], case.labels[a])
        sums["text"].append(float(lx.mean()))
        sums["edge"].append(float(la.mean()))
        sums["token_accuracy"].append(float((tx[0][:, 3:].argmax(-1)+3 == case.ids[x]).float().mean()))
        if calibration:
            sums["edge_brier"].append(float((ta[0].sigmoid()-case.labels[a]).square().mean()))
        if case.labels[a].unique().numel() > 1:
            sums["edge_auc"].append(roc_auc_score(case.labels[a].cpu(), ta[0].cpu()))
            if calibration:
                sums["edge_ap"].append(average_precision_score(case.labels[a].cpu(), ta[0].cpu()))
        sums["conditioning_text"].append(float((text_loss(tx[1], case.ids[x])-lx).mean()))
        sums["conditioning_edge"].append(float((edge_loss(ta[1], case.labels[a])-la).mean()))
    return {key: float(np.mean(v)) if v else None for key, v in sums.items()}


def stage_cases(make, nodes, split, device, side):
    rng = torch.Generator(device=device).manual_seed(split+731+side)
    return [make(side, rate, nodes[side], rng) for rate in RATES]


def train(shared, split, model_seed, family, config, device, updates, *, method="weighted",
          directions=(1., 1.), fixed_steps=False, trial=None, convergence=False, diagnostic=False,
          model_factory=None, mask_bank=None, milestones=None, common_prefix=16, single_task=None,
          edge_target_pool=None, track_edge_repeats=False, augmentation=None, checkpoint_observer=None):
    if single_task is not None and (single_task not in ("text", "edge") or family not in JOINT
                                    or method not in ("weighted", "stop_gradient") or config.rollout):
        raise ValueError("Single-task controls require a joint architecture, a single-objective method and no rollout")
    train_text = single_task != "edge" and (family in JOINT or family == "mlm")
    train_edge = single_task != "text" and family != "mlm"
    scoring_family = {"text": "mlm", "edge": "structure"}.get(single_task, family)
    set_seed(model_seed)
    make, ids, vocab, nodes, _ = build_cases(shared, split, config, device)
    if augmentation is not None:
        augmentation.bind(make, ids, nodes[0])
    model = (IsolatedTwin(vocab, config.width, family, depth=config.depth, length=config.length,
                          dropout=config.dropout, fusion=config.fusion, text_encoder=config.text_encoder,
                          structural_stats=config.structural_stats).to(device) if model_factory is None else
             model_factory(make, vocab, config, family))
    model.directions, model.detach_cross = directions, method == "stop_gradient"
    if config.learned_gates:
        model.gate_logits = torch.nn.Parameter(torch.zeros(2, device=device))
    groups = grouped_parameters(model)
    diagnostic_groups = {
        "text_encoder": {"emb", "position", "local", "local_encoder", "pretrained_projection"},
        "graph_encoder": {"structure", "layers"},
        "fusion": {"t_fuse", "e_fuse", "gate_logits"},
        "text_decoder": {"token"},
        "edge_decoder": {"link", "decode_gae"},
        "shared_adapter": {"shared_adapter"},
    }
    diagnostic_groups = {group: [p for name, p in model.named_parameters()
                                 if p.requires_grad and name.split(".")[0] in prefixes]
                         for group, prefixes in diagnostic_groups.items()}
    optimizer_groups = [{"params": [v for v in p if v.requires_grad], "lr": config.lr*m}
                        for p, m in zip(groups.values(), (config.lr_text, config.lr_structure, config.lr_fusion))]
    backbone = {id(p) for name, p in model.named_parameters() if name.startswith("local_encoder.backbone.")}
    if config.backbone_lr is not None and backbone:
        for group in optimizer_groups:
            group["params"] = [p for p in group["params"] if id(p) not in backbone]
        optimizer_groups.append(dict(params=[p for p in model.parameters() if id(p) in backbone and p.requires_grad],
                                     lr=config.backbone_lr))
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=config.wd)
    schedule = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, eta_min=1e-5)
                if config.scheduler == "cosine" else None)
    if not 0 <= config.warmup_ratio < 1 or config.gradient_clip <= 0 or config.query_batch < 1:
        raise ValueError("Invalid optimization parameters")
    if config.consistency_weight and not config.dropout:
        raise ValueError("Consistency comparison requires nonzero dropout")
    if config.loss_scale not in {"raw", "chance"}:
        raise ValueError("Unknown loss scale")
    if config.warmup_ratio:
        warm = max(1, int(updates * config.warmup_ratio))
        ramp = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1., (step+1)/warm))
        schedule = (torch.optim.lr_scheduler.SequentialLR(optimizer, [ramp, schedule], [warm])
                    if schedule is not None else ramp)
    dev = stage_cases(make, nodes, split, device, 1)
    checkpoints = sorted(set([step for step in (milestones or (CONVERGENCE if convergence else (16, 32, 64, 100, 160, 300)))
                              if step <= updates]+[updates]))
    best, best_state, best_step, stale = math.inf, None, 0, 0
    log, accum, origin = [], [], None
    params = [p for p in model.parameters() if p.requires_grad]
    signature = sha256()
    for p in params:
        signature.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    initialization_hash = signature.hexdigest()
    started = tick(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    n_tokens = n_edges = 0
    within_batch_repeats = 0
    seen_tokens = torch.zeros_like(ids, dtype=torch.bool) if diagnostic else None
    if diagnostic:
        edge_reference = torch.cat((shared[2][0], shared[3][0]), 1).to(device)
        n_positive = shared[2][0].shape[1]
        if augmentation is not None and augmentation.negative_bank is not None:
            edge_reference = torch.cat((edge_reference, augmentation.negative_bank), 1)
        edge_keys, edge_order = (edge_reference[0]*len(ids)+edge_reference[1]).sort()
        positive_edge_ids = edge_order < n_positive
        seen_edge_ids = torch.zeros_like(edge_keys, dtype=torch.bool)
    for step in range(1, updates+1):
        model.train()
        # Pair masks and target samples across architectures without sharing optimizer state.
        mask_number = step if mask_bank is None else (step-1)%mask_bank+1
        mask_rng = torch.Generator(device=device).manual_seed(split*100003+model_seed*1109+mask_number)
        aug_rng = torch.Generator(device=device).manual_seed(model_seed*4049+step)
        case = make(0, RATES[(step-1) % len(RATES)], nodes[0], mask_rng)
        if augmentation is not None:
            case = augmentation.training_case(case, step)
        state = case.initial()
        x, a = sample_queries(case, mask_rng, config.query_batch)
        if edge_target_pool is not None and train_edge:
            pool = edge_target_pool
            if augmentation is not None and augmentation.edge_pool is not None:
                pool = augmentation.edge_pool
            a = restrict_edge_queries(case, a, pool, mask_rng, len(ids))
        if track_edge_repeats and train_edge:
            within_batch_repeats += len(a) - len(a.unique())
        if family == "twinmask" and config.rollout and float(torch.rand((), device=device, generator=aug_rng)) < config.rollout:
            with torch.no_grad():
                scores = model.predict(case, state)
                state, _ = reveal(case, state, scores, case.mask, case.edge_mask, 2, "free", aug_rng)
            x = tuple(i[state[0][x] == MASK] for i in x)
            a = a[state[1][a] == UNKNOWN]
        if train_text:
            n_tokens += len(x[0])
            if diagnostic:
                seen_tokens[x] = True
        if train_edge:
            n_edges += len(a)
            if diagnostic:
                edge_ids = case.pairs[:, a]
                index = torch.searchsorted(edge_keys, edge_ids[0]*len(ids)+edge_ids[1])
                seen_edge_ids[index] = True
        x_logit, a_logit = model.predict(case, state, text_query=x, edge_query=a, clocks=clock_at(case, state))
        mode = int(float(torch.rand((), device=device, generator=aug_rng)) < config.modality_dropout)
        lx = text_loss(x_logit[mode], case.ids[x]).mean() if train_text else None
        la = (training_edge_loss(a_logit[mode], case.labels[a], config.edge_objective)
              if train_edge else None)
        if augmentation is not None:
            lx, la = augmentation.losses(model, case, state, lx, la, a, step)
        if config.consistency_weight:
            with torch.no_grad():
                other_x, other_a = model.predict(case, state, text_query=x, edge_query=a, clocks=clock_at(case, state))
            if lx is not None:
                consistency = F.kl_div(x_logit[mode].log_softmax(-1), other_x[mode].softmax(-1), reduction="batchmean")
                lx = lx + config.consistency_weight*consistency
            if la is not None:
                consistency = F.mse_loss(a_logit[mode].sigmoid(), other_a[mode].sigmoid())
                la = la + config.consistency_weight*consistency
        accum.append([float(lx.detach()) if lx is not None else None, float(la.detach()) if la is not None else None])
        optimizer.zero_grad()
        report = {}
        probe = diagnostic and step in checkpoints and train_text and train_edge
        if family in JOINT:
            w = (1., config.edge_weight)
            if config.normalize:
                w = tuple(v*2/sum(w) for v in w)
            if config.loss_scale == "chance":
                w = w[0]/math.log(vocab), w[1]/math.log(2)
            if single_task == "text":
                (w[0]*lx).backward()
            elif single_task == "edge":
                (w[1]*la).backward()
            else:
                if origin is None:
                    origin = torch.stack((lx.detach(), la.detach())).clamp_min(1e-8)
                if probe or method in ("pcgrad", "cagrad", "gradnorm"):
                    report = gradient_step((lx, la), params, w, method, probe, {**groups, **diagnostic_groups}, origin)
                else:
                    (w[0]*lx+w[1]*la).backward()
        else:
            (lx if lx is not None else la).backward()
        torch.nn.utils.clip_grad_norm_(params, config.gradient_clip, error_if_nonfinite=True)
        previous = {id(p): p.detach().clone() for p in params} if probe else {}
        optimizer.step()
        if probe:
            for label, group in diagnostic_groups.items():
                if label not in report:
                    continue
                delta = sum(float((p.detach()-previous[id(p)]).square().sum()) for p in group)**.5
                weight = sum(float(previous[id(p)].square().sum()) for p in group)**.5
                report[label].update(update_norm=delta, relative_update=delta/max(weight, 1e-12))
        if schedule:
            schedule.step()
        if step not in checkpoints:
            continue
        validation = measure(model.eval(), dev, common_prefix=common_prefix)
        if checkpoint_observer is not None:
            checkpoint_observer(model, step, validation)
        objective = metric_score(validation, vocab, scoring_family)
        log.append(dict(step=step, dev=validation, score=objective, gradients=report,
                        tokens_sampled=n_tokens, edges_sampled=n_edges,
                        unique_token_positions=int(seen_tokens.sum()) if diagnostic else None,
                        unique_edges=int(seen_edge_ids.sum()) if diagnostic else None,
                        train=[float(np.mean([v[i] for v in accum if v[i] is not None])) if accum[-1][i] is not None
                               else None for i in range(2)]))
        if diagnostic:
            log[-1]["unique_positive_edges"] = int((seen_edge_ids & positive_edge_ids).sum())
            log[-1]["unique_negative_edges"] = log[-1]["unique_edges"] - log[-1]["unique_positive_edges"]
        if track_edge_repeats:
            log[-1]["within_batch_edge_repeats"] = within_batch_repeats
        accum = []
        if objective < best:
            best, best_step, stale = objective, step, 0
            if not fixed_steps:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if trial is not None:
            trial.set_user_attr("curve", log)
            trial.report(objective, step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if not fixed_steps and stale >= 3:
            break
    if not fixed_steps:
        model.load_state_dict(best_state)
    final_hash = sha256()
    frozen_names = {name for name, p in model.named_parameters() if not p.requires_grad}
    for name, p in model.state_dict().items():
        if name in frozen_names:
            continue
        final_hash.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return model.eval(), (make, nodes, vocab), dict(curve=log, best_step=best_step,
                                                   initialization_hash=initialization_hash,
                                                   checkpoint_hash=final_hash.hexdigest(),
                                                   learned_gates=(model.gate_logits.detach().sigmoid().tolist()
                                                                  if model.gate_logits is not None else None),
                                                   seconds=tick(device)-started,
                                                   peak_cuda_bytes=torch.cuda.max_memory_allocated(device)
                                                   if device.type == "cuda" else None)


def suggest(trial, family):
    params = dict(lr=trial.suggest_float("lr", 1e-4, .01, log=True),
                  wd=trial.suggest_float("wd", 1e-6, .1, log=True),
                  width=trial.suggest_categorical("width", [32, 48, 64, 128, 256]),
                  depth=trial.suggest_int("depth", 1, 3),
                  dropout=trial.suggest_categorical("dropout", [0., .1, .2, .3]),
                  scheduler=trial.suggest_categorical("scheduler", ["constant", "cosine"]),
                  lr_text=trial.suggest_categorical("lr_text", [.5, 1., 2.]),
                  lr_structure=trial.suggest_categorical("lr_structure", [.5, 1., 2.]),
                  lr_fusion=trial.suggest_categorical("lr_fusion", [.5, 1., 2.]),
                  structural_stats=trial.suggest_categorical("structural_stats", [False, True]))
    if family in JOINT:
        params.update(edge_weight=trial.suggest_float("edge_weight", .1, 10., log=True),
                      fusion=trial.suggest_categorical("fusion", [.1, .25, .5, 1., 2.]),
                      normalize=trial.suggest_categorical("normalize", [False, True]),
                      modality_dropout=trial.suggest_categorical("modality_dropout", [0., .1, .2, .4]))
    if family == "twinmask":
        params["rollout"] = trial.suggest_categorical("rollout", [0., .25, .5, .75])
    return Config(**params)


def optimize(shared, family, count, updates, device, *, replay=()):
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=497, n_startup_trials=5),
                               pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=32))
    baseline = asdict(replace(Config(), rollout=.25 if family == "twinmask" else 0.))
    if replay:
        for record in replay:
            study.enqueue_trial(record["config"])
    else:
        study.enqueue_trial(baseline)

    def objective(trial):
        config = suggest(trial, family)
        trial.set_user_attr("config", asdict(config))
        if trial.number < len(replay):
            old = replay[trial.number]
            trial.set_user_attr("curve", old["curve"])
            for row in old["curve"]:
                trial.report(row["score"], row["step"])
            if old["status"] == "PRUNED":
                raise optuna.TrialPruned()
            trial.set_user_attr("best_step", old["best_step"])
            return old["score"]
        _, _, stats = train(shared, SEARCH_SPLIT, 71, family, config, device, updates, trial=trial)
        trial.set_user_attr("best_step", stats["best_step"])
        return min(row["score"] for row in stats["curve"])

    study.optimize(objective, n_trials=count)
    trials = [dict(number=t.number, status=t.state.name, score=t.value, **t.user_attrs) for t in study.trials]
    # Recheck top configurations on a second development fit seed before freezing.
    leaders = sorted((t for t in trials if t["status"] == "COMPLETE"), key=lambda t: t["score"])[:3]
    for leader in leaders:
        _, _, trace = train(shared, SEARCH_SPLIT, 83, family, Config(**leader["config"]), device, updates)
        leader["confirmation"] = min(r["score"] for r in trace["curve"])
        leader["selection_score"] = (leader["score"]+leader["confirmation"])/2
    best = min(leaders, key=lambda t: t["selection_score"])
    return dict(config=best["config"], steps=best["best_step"], winner=best["number"], trials=trials,
                dev_objective=best["selection_score"])


def locked_eval(name, studies, device, *, tag=""):
    outcomes = []
    search = protocol(name, SEARCH_SPLIT)
    directory = Path("checkpoints/research_twinmask_v6")
    directory.mkdir(parents=True, exist_ok=True)
    for split in LOCKED:
        shared = locked_protocol(search, split)
        for family, winner in studies.items():
            config = Config(**winner["config"])
            model, (make, nodes, _), stats = train(shared, split, 97, family, config, device,
                                                    winner["steps"], fixed_steps=True)
            checkpoint = directory/f"{name}_{split}_{family}{tag}.pt"
            torch.save(model.state_dict(), checkpoint)
            outcomes.append(dict(family=family, split=split, model_seed=97, split_hash=shared[4]["split_hash"],
                                 config=winner["config"], steps=winner["steps"], history=stats,
                                 checkpoint=str(checkpoint), checkpoint_file_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                                 test=measure(model, stage_cases(make, nodes, split, device, 2))))
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["cora", "citeseer", "pubmed", "computer"])
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--trial-updates", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--locked-only", action="store_true")
    parser.add_argument("--default-control", action="store_true")
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    device = torch.device(args.device)
    for name in args.datasets:
        if args.default_control:
            control = {family: dict(config=asdict(replace(Config(), rollout=1/3 if family == "twinmask" else 0.)),
                                    steps=32) for family in args.families}
            save_json(locked_eval(name, control, device, tag="_default"), "research_twinmask_v6", name+"_default.json")
            continue
        if args.locked_only:
            studies = json.loads(Path(f"results/research_twinmask_v6/{name}_search.json").read_text())
            save_json(locked_eval(name, studies, device), "research_twinmask_v6", name+"_locked.json")
            continue
        shared = protocol(name, SEARCH_SPLIT)
        studies = {}
        for family in args.families:
            studies[family] = optimize(shared, family, args.trials, args.trial_updates, device)
            save_json(studies, "research_twinmask_v6", name+"_search.json")
            print(name, family, studies[family]["dev_objective"], flush=True)
        save_json(locked_eval(name, studies, device), "research_twinmask_v6", name+"_locked.json")


if __name__ == "__main__":
    main()
