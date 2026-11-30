"""Validation comparisons for V6 loss, capacity, convergence and conditioning."""
from copy import copy
import math

import numpy as np
import torch

from scripts.research_twinmask import MASK, PAD, UNKNOWN
from scripts.research_twinmask_v5 import edge_loss, synthetic_protocol, text_loss
from scripts.research_twinmask_v6 import (Config, metric_score, protocol, sample_queries, stage_cases, train)
from twinmask.audit_protocol import keys
from twinmask.data import load, prepare, sample_negatives

MILESTONES = (32, 64, 100, 300, 1000, 3000, 10000)


def config_for(args):
    return Config(lr=args.lr, wd=args.wd, width=args.width, depth=args.depth, dropout=args.dropout,
                  text_encoder=args.text_encoder, fusion=args.fusion, modality_dropout=args.modality_dropout,
                  rollout=args.rollout_fraction, scheduler=args.scheduler,
                  length=args.length, vocab_limit=args.vocab or None, edge_weight=args.edge_weight,
                  loss_scale=args.loss_scale, gradient_clip=args.clip, query_batch=args.query_batch,
                  warmup_ratio=args.warmup, backbone_lr=args.lm_lr if args.stage == "local" else None,
                  edge_objective=args.edge_objective, consistency_weight=args.consistency_weight)


def shared_data(args):
    from scripts.research_twinmask_v6 import SEARCH_SPLIT, locked_protocol

    if args.locked_split is not None and args.split_seed != SEARCH_SPLIT:
        raise ValueError(f"Locked evaluation must use the established search split {SEARCH_SPLIT}")
    shared = protocol(args.dataset, args.split_seed)
    if args.locked_split is not None:
        shared = locked_protocol(shared, args.locked_split)
    data = shared[0]
    if data["tokens"].shape[1] < args.length + 1:
        if args.dataset == "computer":
            from twinmask.data import tokenize_roberta

            tokens = tokenize_roberta(data["texts"], args.length+2)
            data = dict(data, tokens=tokens)
        else:
            cache = prepare(args.dataset, args.length+2)
            filled = load(args.dataset, cache=cache)
            if data["texts"] != filled["texts"]:
                raise ValueError("Node order mismatch between tuning split and token cache")
            data = dict(data, tokens=filled["tokens"], text_cache=filled["cache_metadata"],
                        truncation=filled["truncation"])
    return data, *shared[1:]


def degree_shuffle(edges, n, blocked, seed):
    graph = [tuple(pair) for pair in edges.T.cpu().tolist()]
    original = len(graph)
    used = set(graph)
    rng = np.random.default_rng(seed)
    swapped = 0
    for _ in range(12*original):
        if swapped >= 2*original or original < 2:
            break
        i, j = rng.integers(original, size=2)
        a, b = graph[i]
        c, d = graph[j]
        if len({a, b, c, d}) < 4:
            continue
        if rng.random() < .5:
            c, d = d, c
        x, y = tuple(sorted((a, c))), tuple(sorted((b, d)))
        if x in used or y in used or x[0]*n+x[1] in blocked or y[0]*n+y[1] in blocked:
            continue
        used.remove(graph[i])
        used.remove(graph[j])
        used.update((x, y))
        graph[i], graph[j] = x, y
        swapped += 1
    result = torch.tensor(graph, device=edges.device).T.contiguous() if graph else edges.clone()
    assert torch.equal(torch.bincount(edges.flatten(), minlength=n),
                       torch.bincount(result.flatten(), minlength=n))
    return result


@torch.no_grad()
def perturb(model, cases, seed, cap):
    values = {}
    for i, case in enumerate(cases):
        device = case.ids.device
        rng = torch.Generator(device=device).manual_seed(seed+i)
        x, a = sample_queries(case, rng, cap)
        ids, edges, generated = case.initial()
        if not len(x[0]) or not len(a):
            continue
        block = keys(case.pairs.cpu(), len(ids))
        randomized = sample_negatives(len(ids), len(case.base.T), block,
                                      np.random.default_rng(seed+i)).to(device)
        degree = degree_shuffle(case.base, len(ids), block, seed+i)
        shuffle = torch.randperm(len(ids), generator=rng, device=device)
        text_shuffle = ids[shuffle].clone()
        text_shuffle[x] = MASK
        fully_masked = ids.masked_fill(ids != PAD, MASK)
        oracle_ids, oracle_edges = case.ids.clone(), case.labels.clone()
        oracle_ids[x], oracle_edges[a] = MASK, UNKNOWN
        unknown = torch.full_like(edges, UNKNOWN)
        conditions = {
            "original": (case.base, ids, edges, (1., 1.)),
            "random_graph": (randomized, ids, unknown, (1., 1.)),
            "degree_preserving": (degree, ids, unknown, (1., 1.)),
            "hidden_candidate_control": (case.base, ids, unknown, (1., 1.)),
            "shuffled_text": (case.base, text_shuffle, edges, (1., 1.)),
            "constant_text": (case.base, fully_masked, edges, (1., 1.)),
            "zero_cross_messages": (case.base, ids, edges, (0., 0.)),
            "oracle_gold_context": (case.base, oracle_ids, oracle_edges, (1., 1.)),
        }
        original_directions = model.directions
        try:
            for name, (base, text_ids, states, directions) in conditions.items():
                control = copy(case)
                control.base = base
                model.directions = directions
                tx, ta = model.predict(control, (text_ids, states, generated), text_query=x,
                                       edge_query=a, clocks=case.clocks(case.initial()))
                row = dict(text=float(text_loss(tx[0], case.ids[x]).mean()),
                           edge=float(edge_loss(ta[0], case.labels[a]).mean()),
                           masks=list(case.rates))
                values.setdefault(name, []).append(row)
        finally:
            model.directions = original_directions
    return values


def fit_panel(args, shared, model_factory=None, *, mask_bank=None):
    device = torch.device("cuda")
    config = config_for(args)
    arms = {}
    split = args.locked_split if args.locked_split is not None else args.split_seed
    side = 2 if args.locked_split is not None else 1
    for family in ("mlm", "structure", "twinmask") if model_factory is None else ("mlm", "twinmask"):
        model, (make, nodes, vocab), trace = train(
            shared, split, args.seed, family, config, device, args.updates, method=args.method,
            diagnostic=True, fixed_steps=True, convergence=True, milestones=MILESTONES,
            model_factory=model_factory, mask_bank=mask_bank, common_prefix=args.length)
        cases = stage_cases(make, nodes, split, device, side)
        from scripts.research_twinmask_v6 import measure

        metrics = measure(model, cases, common_prefix=args.length, calibration=True)
        common = measure(model, cases, common_prefix=min(args.length, 16))
        metrics["chance_normalized"] = metric_score(metrics, vocab, family)
        arms[family] = dict(metrics=metrics, common_prefix_metrics=common, history=trace, vocabulary=vocab, parameters=sum(p.numel() for p in model.parameters()),
                            perturbations=perturb(model, cases, args.seed, args.query_batch)
                            if family == "twinmask" and model_factory is None else None)
        del model
    text_gain = arms["mlm"]["metrics"]["text"] - arms["twinmask"]["metrics"]["text"]
    edge_gain = (arms["structure"]["metrics"]["edge"] - arms["twinmask"]["metrics"]["edge"]
                 if "structure" in arms else None)
    joint = arms["twinmask"]["metrics"]
    transfer = {}
    for task, gain in (("text", text_gain), ("edge", edge_gain)):
        if gain is not None:
            utility = joint[f"conditioning_{task}"]
            transfer[task] = dict(directional_utility=utility, total_harm=-gain,
                                  conditioning_harm=-utility, training_residual=utility-gain)
    data = shared[0]
    return dict(evaluation="locked" if side == 2 else "validation", config=vars(config), arms=arms,
                gradient_method={"gradnorm": "inverse-norm proxy", "cagrad": "two-task grid"}
                .get(args.method, args.method), text_transfer=text_gain, edge_transfer=edge_gain,
                text_transfer_normalized=text_gain/math.log(arms["mlm"]["vocabulary"]),
                transfer_decomposition=transfer,
                split_audit=shared[4], text_cache=data.get("text_cache"), truncation=data.get("truncation"))


def synthetic(args):
    """Degree signal and text bit supply independently controlled evidence."""
    from argparse import Namespace

    rows = {}
    for arm in ("positive", "misleading", "independent", "complementary"):
        # Reuse the existing three-way edge split and negative-sampling contract.
        data, base, positives, negatives, _ = synthetic_protocol(args.split_seed, .5, 0., 0., 32)
        n = 240
        groups = np.random.default_rng(args.seed).integers(2, size=(n, 3))
        graph_bit, text_bit, noise_bit = groups.T
        reserved = torch.cat((*positives, *negatives), 1)
        blocked = keys(reserved, 480)
        anchors = []
        for i, bit in enumerate(graph_bit):
            pool = [j for j in range(n, 480) if i*480+j not in blocked]
            rng = np.random.default_rng(args.split_seed*1000+i)
            anchors.extend((i, j) for j in rng.choice(pool, 2+14*int(bit), replace=False))
        base = torch.tensor(anchors).T.contiguous()
        truth = graph_bit.copy()
        if arm == "independent":
            truth = noise_bit
        if arm == "misleading":
            order = torch.randperm(480, generator=torch.Generator().manual_seed(args.split_seed+17))
            development = order[int(.6*480):int(.6*480)+480//5].numpy()
            development = development[development < n]
            truth[development] = 1 - truth[development]
        if arm == "complementary":
            truth ^= text_bit
        tokens = torch.ones_like(data["tokens"])
        tokens[:n, 1] = torch.from_numpy(6 + text_bit)
        tokens[:n, 2] = torch.from_numpy(3 + truth)
        cfg = Namespace(**vars(args))
        cfg.length = 2
        cfg.vocab = 32
        rows[arm] = fit_panel(cfg, ({"tokens": tokens, "fixed_target_columns": [1]}, base, positives, negatives,
                                      {"synthetic": arm}))
    return rows


def run(args):
    return synthetic(args) if args.variant == "synthetic" else fit_panel(args, shared_data(args))

