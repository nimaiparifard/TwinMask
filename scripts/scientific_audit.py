"""Run validation-only TwinMask diagnostics without replacing historical results."""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from scripts.scientific_tracking import claim, has_metrics, inspect_run, inputs_for
from twinmask.data import PROC, ROOT, load, prepare

OUTPUT = Path(ROOT, "results", "scientific_audit")


def write_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(result, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def correctness(name):
    from twinmask.audit_protocol import audit_legacy, keys, reference
    from twinmask.sampler import SubgraphSampler
    from twinmask.tm import corrupt

    d = load(name)
    n = d["num_nodes"]
    truth = keys(reference(name, d), n)
    split_audit = audit_legacy(d, truth, n)
    positive = [keys(d[key], n) for key in ("train_pos", "val_pos", "test_pos", "cold_pos")]
    assert all(not a & b for i, a in enumerate(positive) for b in positive[i+1:])
    assert not torch.isin(d["train_pos"], d["cold_nodes"]).any()
    warm = np.setdiff1d(np.arange(n), d["cold_nodes"].numpy())
    # Reproduce the old family of draws with a fixed seed to measure collision exposure.
    rng = np.random.default_rng(19)
    trials = rng.choice(warm, size=(100, 2, min(len(d["train_pos"].T), 20000)))
    lo, hi = trials.min(axis=1), trials.max(axis=1)
    reference = np.asarray(sorted(truth))
    draw_keys = lo*n + hi
    split_audit["legacy_training_draw_simulation"] = dict(
        draws=draw_keys.size, self_loops=int((lo == hi).sum()),
        true_edges=int(np.isin(draw_keys, reference).sum()),
        undirected_duplicates=int(sum(len(row)-len(np.unique(row)) for row in draw_keys)))
    sampler = SubgraphSampler(d, k=8, seed=13)
    val = d["val_pos"][:, :32].T.tolist()
    b = sampler.build([sampler.gather(pair) for pair in val])
    assert not b["adj"][:, 0, 1].any()
    assert not b["edge_supervised"][:, 0, 1].any()
    assert not b["forced"].any()
    rows = []
    for tx, ta in ((0, .5), (.1, .1), (.25, .75), (.5, .5), (.75, .25),
                   (.9, .9), (1, .5), (.5, 1), (1, 1)):
        times = [torch.full((len(val),), v) for v in (tx, ta)]
        ids, tm, state, em, pairs, maskable = corrupt(
            b, *times, gen=torch.Generator().manual_seed(11))
        assert torch.equal(state, state.transpose(1, 2))
        assert torch.equal(ids[~tm], b["ids"][~tm])
        assert not (tm & ~b["maskable"]).any()
        assert not (em & ~pairs).any()
        if tx in (0, 1):
            assert int(tm.sum()) == tx * int(maskable.sum())
        if ta == 1:
            assert torch.equal(em, pairs)
        rows.append(dict(text_nominal=tx, edge_nominal=ta, text_masked=int(tm.sum()),
                         text_eligible=int(maskable.sum()), edge_masked=int(em.sum()), edge_eligible=int(pairs.sum()),
                         excluded_masked_edges=int((em & ~b["edge_supervised"]).sum())))
    legacy = dict(path=str(Path(PROC, f"{name}.pt")), length=d["tokens"].shape[1],
                  metadata=d.get("cache_metadata"))
    return dict(legacy_cache=legacy, masks=rows, split=split_audit)


def phase1_gradients(model, data, args):
    from twinmask.common import set_seed
    from twinmask.model import TwinMask
    from twinmask.sampler import SubgraphSampler
    from twinmask.tm import DEV, forward_losses, to_dev, topo_of

    set_seed(args.seed)
    initial = TwinMask(topo=topo_of(args.variant))
    initial_parameters = dict(initial.named_parameters())
    groups = {
        "text_encoder": ("lm.roberta.",),
        "graph_encoder": ("deg_emb.", "pair_struct."),
        "graph_mixer": ("mixers.", "final_mixer."),
        "time_conditioning": ("tx.", "ta."),
        "text_decoder": ("lm.lm_head.",),
        "edge_decoder": ("edge_head.", "node_proj."),
    }
    parameters = list(model.named_parameters())
    sampler = SubgraphSampler(data, k=min(args.subgraph, 8), seed=args.seed)
    batch = to_dev(sampler.anchored_edge_batch(2))
    time = torch.full((2,), .5, device=DEV)
    model.eval()
    losses = forward_losses(model, batch, time, time, gen=torch.Generator(device=DEV).manual_seed(17))
    grads = [torch.autograd.grad(loss, [p for _, p in parameters], allow_unused=True, retain_graph=i == 0)
             for i, loss in enumerate(losses)]
    rows = {}
    for label, prefixes in groups.items():
        indices = [i for i, (name, _) in enumerate(parameters) if name.startswith(prefixes)]
        size = sum(parameters[i][1].numel() for i in indices)
        row = {}
        for task, task_grads in zip(("text", "edge"), grads):
            present = [task_grads[i].detach().float() for i in indices if task_grads[i] is not None]
            row.update({
                f"{task}_norm": sum(float(g.square().sum()) for g in present)**.5,
                f"{task}_zero_fraction": 1 - sum(int(torch.count_nonzero(g)) for g in present)/size,
                f"{task}_nonfinite": sum(int((~g.isfinite()).sum()) for g in present),
            })
        shared = [(grads[0][i].detach(), grads[1][i].detach()) for i in indices
                  if grads[0][i] is not None and grads[1][i] is not None]
        norms = [sum(float(pair[task].float().square().sum()) for pair in shared)**.5 for task in (0, 1)]
        row["shared_cosine"] = (sum(float((x.float()*a.float()).sum()) for x, a in shared)/(norms[0]*norms[1])
                                if norms[0]*norms[1] else None)
        before = [initial_parameters[parameters[i][0]].detach().float() for i in indices]
        update = sum(float((parameters[i][1].detach().cpu().float()-p).square().sum())
                     for i, p in zip(indices, before))**.5
        initial_norm = sum(float(p.square().sum()) for p in before)**.5
        row.update(cumulative_update_norm=update, relative_update=update/max(initial_norm, 1e-12))
        rows[label] = row
    return rows


def phase1(args, folder):
    from twinmask.tm import train

    cache = prepare(args.dataset, args.length, split_seed=args.split_seed)
    d = load(args.dataset, cache=cache)
    if d["tokenizer_ids"]["mask"] != 50264:
        raise ValueError("Phase 1 requires a RoBERTa-compatible cache")
    torch.cuda.reset_peak_memory_stats()
    coverage = {}
    model, history, sec = train(
        args.dataset, args.variant, args.updates, args.batch, args.subgraph, lam=args.edge_weight,
        seed=args.seed, data=d, lr=args.lr, lm_lr=args.lm_lr, loss_scale=args.loss_scale,
        weight_decay=args.wd, clip=args.clip, warmup_ratio=args.warmup,
        mask_distribution=args.mask_distribution, checkpoint=args.checkpoint, val_every=args.val_every,
        val_cap=args.val_cap, keep_checkpoints=args.keep_checkpoints, tiny=args.stage == "tiny",
        edge_objective=args.edge_objective, edge_targets=args.edge_targets, holdout_text=args.holdout_text,
        anchor_clock=args.anchor_clock, target_coverage=coverage, failure_dir=folder,
        checkpoint_dir=Path(ROOT, "checkpoints", "scientific_audit") / folder.name)
    mixer = {f"{i}.{name}": float(value.detach().float().norm())
             for i, m in enumerate([*model.mixers, model.final_mixer])
             for name, value in (("attention_out", m.out.weight), ("ff_out", m.ff[-1].weight))}
    validations = [row for row in history if "val_auc" in row or "val_ce" in row]
    policies = {}
    if validations:
        policies["last"] = validations[-1]
        for key, metric, sign in (("best-text", "val_ce", 1), ("best-edge", "val_auc", -1),
                                  ("best-joint", "val_joint", 1)):
            eligible = [v for v in validations if metric in v]
            if eligible:
                policies[key] = min(eligible, key=lambda v: sign*v[metric])
    return dict(cache=d["cache_metadata"], truncation=d["truncation"], history=history,
                checkpoint_validation=policies,
                gradient_audit=phase1_gradients(model, d, args) if args.gradient_audit else None,
                mixer_output_norms=mixer, edge_target_coverage=coverage,
                parameters=sum(p.numel() for p in model.parameters()), seconds=sec, peak_cuda_bytes=torch.cuda.max_memory_allocated())


def rollout(args):
    from twinmask.denoise import ColdEpisodes, Rollout, make_controller
    from twinmask.tm import load_model

    maker = ColdEpisodes(load(args.dataset), k=args.subgraph)
    development, _ = maker.split(args.split_seed)
    episode = maker.make(development[:args.val_cap], .75, args.seed)
    model = load_model(args.dataset, args.variant, args.seed)
    results = []
    for clock in ("target", "subgraph", "nominal"):
        for gold in (0., .25, .5, .75, 1.):
            for steps in args.diffusion_steps:
                trajectory = Rollout(model, episode, clock=clock, gold_fraction=gold,
                                     seed=args.seed, diagnostics=True)
                controller = make_controller("diagonal")
                initial_ids = trajectory.ids.clone()
                initial_state = trajectory.state.clone()
                for step in range(steps):
                    controller.step(trajectory, trajectory.observe(), step, steps)
                assert not any(x.any() for x in trajectory.remaining())
                observed = ~episode["tok_m"]
                assert torch.equal(trajectory.ids[:, 0][observed], initial_ids[:, 0][observed])
                assert torch.equal(trajectory.ids[:, 1:], initial_ids[:, 1:])
                assert torch.equal(trajectory.state[:, 1:, 1:], initial_state[:, 1:, 1:])
                assert torch.equal(trajectory.state, trajectory.state.transpose(1, 2))
                errors = np.array([row["wrong_feedback_by_episode"] for row in trajectory.diagnostics])
                left, right = errors[:-1].ravel(), errors[1:].ravel()
                lag = (float(np.corrcoef(left, right)[0, 1])
                       if len(left) > 1 and np.ptp(left) and np.ptp(right) else None)
                metrics = {key: float(value.mean()) for key, value in trajectory.episode_metrics().items()
                           if key != "edge_mask"}
                results.append(dict(clock=clock, gold_fraction=gold, steps=steps, metrics=metrics,
                                    feedback_error_lag1=lag, trajectory=trajectory.diagnostics))
    return results


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("correctness", "cache", "tiny", "phase1", "rollout", "v6", "cf", "local", "representation", "component"))
    p.add_argument("--dataset", default="cora")
    p.add_argument("--variant", default="joint")
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--updates", type=int, default=64)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--subgraph", type=int, default=8)
    p.add_argument("--lr", type=float, default=.0003)
    p.add_argument("--lm-lr", type=float, default=.00002)
    p.add_argument("--wd", type=float, default=.01)
    p.add_argument("--edge-weight", type=float, default=1.)
    p.add_argument("--loss-scale", choices=("raw", "chance"), default="raw")
    p.add_argument("--warmup", type=float, default=.05)
    p.add_argument("--clip", type=float, default=1.)
    p.add_argument("--mask-distribution", choices=("uniform", "beta", "stratified"), default="stratified")
    p.add_argument("--checkpoint", choices=("auto", "best-text", "best-edge", "best-joint", "last"), default="auto")
    p.add_argument("--keep-checkpoints", action="store_true")
    p.add_argument("--gradient-audit", action="store_true")
    p.add_argument("--val-every", type=int, default=64)
    p.add_argument("--val-cap", type=int, default=64)
    p.add_argument("--diffusion-steps", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--vocab", type=int, default=1024, help="0 selects the full canonical vocabulary")
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.)
    p.add_argument("--text-encoder", choices=("cnn", "transformer"), default="cnn")
    p.add_argument("--fusion", type=float, default=1.)
    p.add_argument("--modality-dropout", type=float, default=.2)
    p.add_argument("--rollout-fraction", type=float, default=0.)
    p.add_argument("--scheduler", choices=("constant", "cosine"), default="constant")
    p.add_argument("--query-batch", type=int, default=384)
    p.add_argument("--edge-target-budget", type=int, help="Max unique supervised edge pairs in a transfer factorial")
    p.add_argument("--positive-budget", type=int)
    p.add_argument("--negative-budget", type=int)
    p.add_argument("--augmentation-data", type=Path)
    p.add_argument("--text-views", type=Path, help="JSON mapping real node IDs to lists of paraphrases")
    p.add_argument("--augmentation-arms", nargs="+", choices=("baseline", "independent", "edge_baseline",
                   "edge_conditional", "delete", "replace",
                   "shuffle", "sentence_shuffle", "paraphrase", "consistency", "mlm", "edge", "graph",
                   "joint", "noise", "mixup", "edge_mixup", "dynamic", "hard", "diffusion"),
                   default=None)
    p.add_argument("--augmentation-weight", type=float, default=.25)
    p.add_argument("--view-probability", type=float, default=.25)
    p.add_argument("--synthetic-count", type=int, default=256)
    p.add_argument("--synthetic-degree", type=int, default=1)
    p.add_argument("--synthetic-threshold", type=float, default=.25)
    p.add_argument("--negative-bank-size", type=int, default=12000)
    p.add_argument("--augmentation-warmup", type=int, default=0)
    p.add_argument("--representation-noise", type=float, default=.1)
    p.add_argument("--mixup-coefficient", type=float, default=.25)
    p.add_argument("--diffusion-timestep", type=int, default=12)
    p.add_argument("--augmentation-edge-only", action="store_true")
    p.add_argument("--augmentation-holdout", action="store_true")
    p.add_argument("--augmentation-source", nargs="+", help="Keep external document records from these sources")
    p.add_argument("--edge-pool-seed", type=int, help="Seed for selecting a restricted supervision pool")
    p.add_argument("--edge-exposure-study", action="store_true", help="Run the two edge-only arms to study exposure")
    p.add_argument("--method", choices=("weighted", "stop_gradient", "pcgrad", "cagrad", "gradnorm"), default="weighted")
    p.add_argument("--topology", choices=("full", "train"), default="full")
    p.add_argument("--models", type=Path, default=Path(r"D:\Python Project\local_models"))
    p.add_argument("--model", type=Path)
    p.add_argument("--backbone-mode", choices=("frozen", "random", "lora", "qlora", "full"), default="frozen")
    p.add_argument("--encoder-batch", type=int, default=16)
    p.add_argument("--cache-mib", type=int, default=2048)
    p.add_argument("--lora-rank", type=int, choices=(4, 8, 16, 32), default=8)
    p.add_argument("--lora-alpha", type=int, choices=(1, 2, 4), default=2)
    p.add_argument("--lora-targets", default="q_proj,v_proj")
    p.add_argument("--negative-ratio", type=int, default=1)
    p.add_argument("--holdout-text", action="store_true")
    p.add_argument("--edge-targets", choices=("all", "anchor"), default="all")
    p.add_argument("--anchor-clock", choices=("aligned", "sampled"), default="aligned")
    p.add_argument("--edge-objective", choices=("bce", "balanced_bce", "focal", "bpr"), default="bce")
    p.add_argument("--embedding-loss", choices=("mse", "cosine", "contrastive"), default="mse")
    p.add_argument("--consistency-weight", type=float, default=0.)
    p.add_argument("--supervised-weight", type=float, default=0.)
    p.add_argument("--rl-group", type=int, choices=(4, 8, 16, 32), default=8)
    p.add_argument("--rl-entropy", type=float, default=.01)
    p.add_argument("--rl-reward", choices=("zsum", "sum"), default="zsum")
    p.add_argument("--rl-text-weight", type=float, default=.5)
    p.add_argument("--locked-split", type=int, choices=(3107, 3137))
    p.add_argument("--tag", required=True)
    a = p.parse_args(argv)
    if min(a.updates, a.batch, a.subgraph, a.val_every, a.val_cap, a.query_batch, a.encoder_batch,
           a.negative_ratio, *a.diffusion_steps) < 1:
        p.error("budgets and batch sizes must be positive")
    if a.stage in ("phase1", "tiny") and not 2 <= a.length <= 512:
        p.error("Phase 1 supports sequence lengths between 2 and 512")
    if a.anchor_clock == "sampled" and (a.stage != "phase1" or a.edge_targets != "anchor"
                                        or a.variant == "text_only"):
        p.error("--anchor-clock sampled requires Phase 1 training with anchor edge targets")
    if a.variant == "transfer_factorial" and (
        a.stage != "v6" or a.locked_split is not None or a.split_seed in (3107, 3137)
        or (a.method != "weighted" and not (a.edge_exposure_study and a.method == "stop_gradient"))
        or a.rollout_fraction or a.fusion <= 0
    ):
        p.error("transfer_factorial requires V6 development splits, positive fusion and no rollout. "
                "Stop-gradient is available for the two-arm exposure study.")
    if a.edge_target_budget is not None and (
        a.variant != "transfer_factorial" or a.edge_target_budget < 2 or a.edge_target_budget % 2
    ):
        p.error("--edge-target-budget requires transfer_factorial and a positive even budget")
    independent = (a.positive_budget, a.negative_budget)
    if any(b is not None for b in independent) and (
        a.stage != "v6" or a.variant not in ("augmentation", "transfer_factorial")
        or a.edge_target_budget is not None or any(b is not None and b < 1 for b in independent)
    ):
        p.error("Independent budgets require V6 augmentation or transfer_factorial and positive counts")
    if a.edge_pool_seed is not None and all(b is None for b in (*independent, a.edge_target_budget)):
        p.error("--edge-pool-seed requires a restricted edge pool")
    if a.variant == "augmentation":
        if (a.stage != "v6" or a.locked_split is not None or a.split_seed in (3107, 3137)
                or a.method != "weighted" or a.rollout_fraction or not 2 <= a.length <= 128):
            p.error("augmentation requires V6 development training, weighted loss, no rollout and length 2–128")
        if (not 0 <= a.view_probability <= 1 or not 0 <= a.synthetic_threshold <= 1
                or not 0 < a.augmentation_weight <= 1
                or min(a.synthetic_count, a.synthetic_degree, a.negative_bank_size) < 1
                or not 0 <= a.augmentation_warmup < a.updates or a.representation_noise <= 0
                or not 0 < a.mixup_coefficient <= .5 or not 1 <= a.diffusion_timestep <= 100):
            p.error("Invalid augmentation settings")
    if a.edge_exposure_study and a.variant != "transfer_factorial":
        p.error("--edge-exposure-study requires transfer_factorial")
    if Path(a.tag).name != a.tag or a.tag in (".", ".."):
        p.error("--tag must be a single directory name")
    return a, p


def main():
    args, parser = parse_arguments()
    folder = OUTPUT / args.tag
    with claim(folder) as acquired:
        if not acquired:
            parser.error(f"experiment already running: {args.tag}")
        inputs = inputs_for(args)
        status, reason = inspect_run(folder, args, parser, inputs)
        if status == "complete":
            print(f"Already complete: {folder / 'result.json'}")
            return
        if status == "needs review":
            parser.error(f"{args.tag}: {reason}")
        attempt = folder / "attempt.json"
        write_result(attempt, {"status": "running"})
        try:
            execute(args, folder, inputs)
        except BaseException as error:
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            write_result(attempt, {"status": status, "error": str(error)})
            raise
        write_result(attempt, {"status": "complete"})


def execute(a, folder, inputs):
    result = folder / "result.json"
    from hashlib import sha256
    import subprocess
    import sys

    signature = sha256()
    for path in sorted(p for subdir in ("twinmask", "scripts", "cf_dive")
                       for p in Path(ROOT, subdir).rglob("*.py")):
        signature.update(str(path.relative_to(ROOT)).encode())
        signature.update(path.read_bytes())
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT)
    environment = dict(code_sha256=signature.hexdigest(), git_commit=git.stdout.strip(),
                       python=sys.version.split()[0], torch=str(torch.__version__), cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    started = time.perf_counter()
    if a.stage == "correctness":
        value = correctness(a.dataset)
    elif a.stage == "cache":
        value = []
        for length in (64, 128, 256, 512):
            path = prepare(a.dataset, length, split_seed=a.split_seed)
            d = load(a.dataset, cache=path)
            value.append(dict(cache=d["cache_metadata"], truncation=d["truncation"]))
    elif a.stage in ("tiny", "phase1"):
        value = phase1(a, folder)
    elif a.stage == "rollout":
        value = rollout(a)
    elif a.stage == "v6":
        from scripts.scientific_v6 import run
        value = run(a)
    elif a.stage == "cf":
        from scripts.scientific_cf import run
        value = run(a)
    elif a.stage == "representation":
        from scripts.scientific_representation import run
        value = run(a)
    elif a.stage == "component":
        from scripts.scientific_components import run
        value = run(a, folder.name)
    else:
        from scripts.scientific_local import run
        value = run(a)
    if not has_metrics(a, value):
        raise ValueError("Experiment finished without the required final metrics")
    write_result(result, dict(arguments=json.loads(json.dumps(vars(a), default=str)), result=value,
                              seconds=time.perf_counter()-started, environment=environment, inputs=inputs))
    print(result, flush=True)


if __name__ == "__main__":
    main()
