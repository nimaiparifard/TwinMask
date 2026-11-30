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
    if args.variant == "augmentation":
        from scripts.scientific_augmentation import run as run_augmentation

        return run_augmentation(args)
    if args.variant == "transfer_factorial":
        return transfer_factorial(args)
    return synthetic(args) if args.variant == "synthetic" else fit_panel(args, shared_data(args))


def supervision_pool(args, shared):
    from hashlib import sha256

    pool_seed = args.split_seed if args.edge_pool_seed is None else args.edge_pool_seed
    budget = args.edge_target_budget
    fit_pairs = (shared[2][0], shared[3][0])
    limits = (budget//2, budget//2) if budget is not None else (
        args.positive_budget, args.negative_budget)
    if any(limit is not None and limit > pairs.shape[1] for limit, pairs in zip(limits, fit_pairs)):
        raise ValueError("Edge target budget exceeds the available training pool")
    rng = torch.Generator().manual_seed(pool_seed)
    permutations = [torch.randperm(pairs.shape[1], generator=rng) for pairs in fit_pairs]
    sampled = [pairs if limit is None else pairs[:, order[:limit]]
               for pairs, order, limit in zip(fit_pairs, permutations, limits)]
    u, v = torch.cat(sampled, dim=1)
    keys_ = (u*len(shared[0]["tokens"]) + v).sort().values
    restricted = any(limit is not None for limit in limits)
    return (keys_ if restricted else None,
            dict(edge_pool_hash=sha256(keys_.numpy().tobytes()).hexdigest(),
                 edge_pool_seed=pool_seed if restricted else None,
                 positive_targets=sampled[0].shape[1], negative_targets=sampled[1].shape[1]))


def transfer_factorial(args):
    from scripts.research_twinmask_v5 import IsolatedTwin
    from scripts.research_twinmask_v6 import SEARCH_SPLIT, measure

    shared = shared_data(args) if args.split_seed == SEARCH_SPLIT else transfer_development_split(args)
    config = config_for(args)
    device = torch.device("cuda")
    pool, pool_info = supervision_pool(args, shared)
    if pool is not None:
        pool = pool.to(device)

    def factory(make, vocab, cfg, family):
        return IsolatedTwin(vocab, cfg.width, family, depth=cfg.depth, length=cfg.length,
                            dropout=cfg.dropout, fusion=cfg.fusion, text_encoder=cfg.text_encoder,
                            structural_stats=cfg.structural_stats, share_adapter=True).to(device)

    arms = {}
    for label, task, directions in (
        ("independent_text", "text", (0., 0.)),
        ("independent_edge", "edge", (0., 0.)),
        ("conditional_text", "text", (1., 0.)),
        ("conditional_edge", "edge", (0., 1.)),
        ("shared_joint", None, (0., 0.)),
        ("full_joint", None, (1., 1.)),
    ):
        if args.edge_exposure_study and task != "edge":
            continue
        model, (make, nodes, _), trace = train(
            shared, args.split_seed, args.seed, "twinmask", config, device, args.updates,
            model_factory=factory, directions=directions, single_task=task, fixed_steps=True, method=args.method,
            diagnostic=True, milestones=(32, 64, 100, 200, 300, 600) if args.edge_exposure_study else MILESTONES,
            common_prefix=args.length, edge_target_pool=pool, track_edge_repeats=args.edge_exposure_study)
        cases = stage_cases(make, nodes, args.split_seed, device, 1)
        metrics = measure(model, cases, common_prefix=args.length, calibration=True)
        arms[label] = dict(metrics=metrics, history=trace)
        del model

    contrasts = {}
    if len({arm["history"]["initialization_hash"] for arm in arms.values()}) != 1:
        raise RuntimeError("Transfer arms did not start from the same parameters")
    if args.edge_exposure_study:
        baseline, conditional = (arms[label]["history"]["curve"] for label in
                                 ("independent_edge", "conditional_edge"))
        if any(a["edges_sampled"] != b["edges_sampled"] or a["unique_edges"] != b["unique_edges"]
               for a, b in zip(baseline, conditional, strict=True)):
            raise RuntimeError("Edge exposure differed across arms")
        contrasts["edge"] = {"conditioning_gain": arms["independent_edge"]["metrics"]["edge"]
                             - arms["conditional_edge"]["metrics"]["edge"]}
    for task in (() if args.edge_exposure_study else ("text", "edge")):
        paired = [arms[label] for label in
                  (f"independent_{task}", f"conditional_{task}", "shared_joint", "full_joint")]
        count_key = "tokens_sampled" if task == "text" else "edges_sampled"
        exposures = {tuple(row[count_key] for row in arm["history"]["curve"]) for arm in paired}
        if len(exposures) != 1:
            raise RuntimeError(f"Transfer arms have different {task} target exposures")
        a, b, c, d = (arm["metrics"][task] for arm in paired)
        contrasts[task] = dict(conditioning_gain=a-b, shared_training_gain=a-c, total_gain=a-d,
                               interaction_gain=b+c-a-d)
    return dict(evaluation="development", arms=arms, contrasts=contrasts,
                split_audit=shared[4], edge_target_budget=args.edge_target_budget, **pool_info)


def transfer_development_split(args):
    from hashlib import sha256
    from scripts.research_twinmask_v6 import SEARCH_SPLIT

    search_args = copy(args)
    search_args.split_seed = SEARCH_SPLIT
    data, base, positives, negatives, audit = shared_data(search_args)
    rng = torch.Generator().manual_seed(args.split_seed)
    edge_pool = torch.cat((base, *positives[:2]), 1)
    counts = [pairs.shape[1] for pairs in positives[:2]]
    fit, dev, observed = torch.randperm(edge_pool.shape[1], generator=rng).split(
        [*counts, base.shape[1]])
    negative_pool = torch.cat(negatives[:2], 1)
    neg_fit, neg_dev = torch.randperm(negative_pool.shape[1], generator=rng).split(counts)
    n = len(data["tokens"])
    node_order = torch.randperm(n, generator=torch.Generator().manual_seed(SEARCH_SPLIT+17))
    nfit, ndev = int(n*.6), n//5
    eligible, reserve = node_order.split([nfit+ndev, n-nfit-ndev])
    fit_nodes, dev_nodes = eligible[torch.randperm(len(eligible), generator=rng)].split([nfit, ndev])
    base = edge_pool[:, observed]
    positives = (edge_pool[:, fit], edge_pool[:, dev], positives[2])
    negatives = (negative_pool[:, neg_fit], negative_pool[:, neg_dev], negatives[2])
    signature = sha256()
    for tensor in (base, *positives, *negatives, fit_nodes, dev_nodes, reserve):
        signature.update(tensor.contiguous().numpy().tobytes())
    return (data, base, positives, negatives, dict(audit, split_hash=signature.hexdigest(),
                                                  development_pool_seed=SEARCH_SPLIT),
            (fit_nodes, dev_nodes, reserve))

