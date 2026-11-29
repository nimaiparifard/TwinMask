"""Audit adapters for existing research components and controller policies."""
from pathlib import Path

import numpy as np
import torch

from twinmask.data import ROOT, load


def selector_gaps(value, version):
    """Decompose regret at matched count using a prefit observable proxy."""
    for body in value["directions"].values():
        for row in (body if version == "v3" else body["cases"]):
            for levels in row["budgets" if version == "v3" else "budget"].values():
                if version == "v3":
                    keys = ("top_utility", "synergy", "oracle_matched_count_analysis_only")
                else:
                    keys = ("decision_cost", "observable_matched_count", "matched_oracle_analysis_only")
                if not all(k in levels for k in keys):
                    continue
                one, proxy, gold = (levels[k] for k in keys)
                metric = next((k for k in ("loss", "nll", "ce", "bce") if k in one), None)
                if metric:
                    levels["regret_decomposition"] = dict(metric=metric, learned_to_proxy=one[metric]-proxy[metric],
                                                          proxy_to_gold=proxy[metric]-gold[metric],
                                                          learned_to_gold=one[metric]-gold[metric])
    return value


def rl(args):
    from twinmask.common import set_seed
    from twinmask.denoise import ColdEpisodes, make_controller
    from twinmask.path_rl import evaluate, train_policy
    from twinmask.tm import load_model

    set_seed(args.seed)
    maker = ColdEpisodes(load(args.dataset), k=args.subgraph)
    development, _ = maker.split(args.split_seed)
    fit, dev = np.array_split(development, 2)
    if not len(fit) or not len(dev):
        raise ValueError("Insufficient cold nodes for policy fitting and validation")
    dev = dev[:args.val_cap]
    model = load_model(args.dataset, "joint", args.seed).requires_grad_(False)
    steps = args.diffusion_steps[0]
    policy, trace = train_policy(model, maker, fit, steps, .75, "generate", iters=args.updates, n_ep=4,
                                 G=args.rl_group, beta=args.rl_entropy, lr=args.lr, adv=args.rl_reward,
                                 w_text=args.rl_text_weight, seed=args.seed)
    arms = {"policy": policy, **{n: make_controller(n) for n in ("diagonal", "joint_conf", "edge_first", "text_first")}}
    return dict(fit_nodes=fit.tolist(), dev_nodes=dev.tolist(), history=trace,
                metrics={key: evaluate(model, maker, dev, c, steps, .75, "generate", 1, bs=args.batch)[0]
                         for key, c in arms.items()})


def v5_convergence(args, device):
    from scripts.research_twinmask_v5 import fit_backbones, prepare_cases
    from scripts.research_twinmask_v6 import measure, stage_cases
    from scripts.scientific_v6 import MILESTONES
    from twinmask.audit_protocol import graph_split
    from twinmask.common import set_seed

    data, base, positives, negatives, audit = graph_split(args.dataset, args.split_seed)
    make, ids, vocab, nodes = prepare_cases(data, base, positives, negatives, args.split_seed, device)
    validation = stage_cases(make, nodes, args.split_seed, device, 1)
    arms = {}
    for family in ("mlm", "structure", "twinmask"):
        set_seed(args.seed)
        rng = torch.Generator(device=device).manual_seed(args.seed+args.split_seed)
        history = []
        tokens = torch.zeros_like(ids, dtype=torch.bool)
        pairs = torch.cat((positives[0], negatives[0]), 1).to(device)
        keys = (pairs[0]*len(ids)+pairs[1]).sort().values
        edges = torch.zeros_like(keys, dtype=torch.bool)
        torch.cuda.reset_peak_memory_stats(device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()

        def on_step(architecture, step, model, case, tx, ta, losses):
            if architecture != "structure":
                tokens[tx] = True
            if architecture != "mlm":
                labels = case.pairs[:, ta]
                edges[torch.searchsorted(keys, labels[0]*len(ids)+labels[1])] = True
            if step not in MILESTONES and step != args.updates:
                return
            row = dict(step=step, dev=measure(model.eval(), validation),
                       objective=[float(loss.detach()) for loss in losses],
                       unique_token_positions=int(tokens.sum()), unique_edges=int(edges.sum()))
            model.train()
            history.append(row)

        fit_backbones(make, ids, vocab, nodes[0], rng, device, args.updates, (family,),
                      target_cap=args.query_batch, on_step=on_step, paired_mask_seed=args.split_seed*1000+args.seed)
        end.record()
        end.synchronize()
        arms[family] = dict(curve=history, cuda_elapsed_seconds=start.elapsed_time(end)/1000,
                             peak_cuda_bytes=torch.cuda.max_memory_allocated(device))
    return dict(evaluation="validation", vocabulary=vocab, split_audit=audit, arms=arms)


def run(args, tag):
    dev = torch.device("cuda")
    checkpoint = Path(ROOT, "checkpoints", "scientific_audit", tag)
    if args.variant == "v1":
        from scripts.research_ensemble import run as ensemble

        return ensemble(args.dataset, args.seed, args.updates, dev, f"scientific_audit/{tag}")
    if args.variant.startswith("v2"):
        from scripts.research_twinmask import run as v2

        return v2(args.dataset, args.seed, args.updates, dev, args.width, args.vocab or 1024,
                  clock_training="tied" if args.variant == "v2-tied" else "mixed",
                  rollout=args.variant != "v2-no-rollout", soft_edges=args.variant != "v2-hard",
                  length=args.length, full_vocab=not args.vocab, checkpoint_dir=checkpoint)
    if args.variant == "v3":
        from scripts.research_twinmask_v3 import phase

        return selector_gaps(phase(args.dataset, args.seed, dev, args.val_cap, checkpoint_dir=checkpoint), "v3")
    if args.variant in ("v4", "v41"):
        from scripts.research_twinmask_v4 import run as v4

        kwargs = {}
        audit = {}
        if args.variant == "v41":
            from scripts.research_twinmask_v41 import audited_contexts

            kwargs.update(source=audited_contexts(args.dataset, args.seed, dev, args.topology == "train", audit), audit=True)
        output = v4(args.dataset, args.seed, dev, args.val_cap, args.updates, 4, tag=f"audit_{tag}", **kwargs)
        output["split_audit"] = audit
        return selector_gaps(output, "v4")
    if args.variant == "v5-convergence":
        return v5_convergence(args, dev)
    if args.variant == "v5":
        from scripts.research_twinmask_v5 import run as v5

        return v5(args.dataset, args.split_seed, args.seed, dev, args.updates, args.val_cap)
    if args.variant == "phase2":
        from twinmask.phase2 import analyse

        return analyse(args.dataset, seed=args.seed, n_sub=args.val_cap, bs=args.batch, k=args.subgraph)
    if args.variant == "rl":
        return rl(args)
    raise ValueError(f"Unknown component: {args.variant}")
