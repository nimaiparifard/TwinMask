"""Sequential, resumable job groups for the TwinMask scientific audit."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from twinmask.data import ROOT

DEFAULT_MODELS = Path(r"D:\Python Project\local_models")
AUDIT = Path(ROOT, "results", "scientific_audit")


def jobs(group, models):
    def job(tag, stage, *args):
        return tag, [stage, *map(str, args)]

    def phase1(tag, *args):
        return job(tag, "phase1", "--updates", 300, "--val-every", 50, "--keep-checkpoints", *args)

    def v6(tag, *args):
        return job(tag, "v6", "--length", 16, "--lr", .003, "--updates", 300, "--clip", 5,
                   "--split-seed", 3001, *args)

    if group == "baseline":
        yield job("baseline-correctness", "correctness")
        yield job("baseline-truncation", "cache")
        yield job("baseline-tiny32", "tiny", "--updates", 200, "--batch", 2, "--subgraph", 16, "--wd", 0)
        yield job("phase1-gradient", "tiny", "--updates", 32, "--batch", 2, "--subgraph", 16,
                  "--wd", 0, "--gradient-audit")
        for size in (64, 128, 256, 512):
            yield phase1(f"length-{size}", "--length", size, "--batch", 2, "--subgraph", 8)
        for variant in ("joint", "text_only", "edge_only", "notopo", "notopo_full"):
            yield phase1(f"architecture-{variant}", "--variant", variant, "--batch", 4)
        yield v6("synthetic-controls", "--variant", "synthetic", "--updates", 1000, "--query-batch", 128)
    elif group == "optimization":
        for length in (16, 32, 64, 128, 256, 512):
            yield v6(f"v6-length-{length}", "--length", length, "--vocab", 0, "--query-batch", 128)
        for vocab in (256, 1024, 4096, 0):
            yield v6(f"v6-vocab-{vocab}", "--vocab", vocab, "--query-batch", 128)
        for width in (48, 64, 128, 256, 512):
            yield v6(f"v6-width-{width}", "--width", width)
        for encoder in ("cnn", "transformer"):
            yield v6(f"v6-text-{encoder}", "--text-encoder", encoder)
        for fusion in (.25, .5, 1., 2.):
            yield v6(f"v6-fusion-{fusion}", "--fusion", fusion)
        for drop in (0., .1, .2, .5):
            yield v6(f"v6-modality-dropout-{drop}", "--modality-dropout", drop)
        for frequency in (0., .1, .25, .5):
            yield v6(f"v6-rollout-{frequency}", "--rollout-fraction", frequency)
        for depth in (1, 2, 3, 4):
            yield v6(f"v6-depth-{depth}", "--depth", depth)
        for dropout in (0., .1, .2, .3, .5):
            yield v6(f"v6-dropout-{dropout}", "--dropout", dropout)
        for lr in (.0001, .0003, .001, .003, .01):
            yield v6(f"v6-lr-{lr}", "--lr", lr)
        for decay in (0., .001, .01, .1):
            yield v6(f"v6-wd-{decay}", "--wd", decay)
        for warm in (0., .05, .1, .2):
            yield v6(f"v6-warm-{warm}", "--warmup", warm)
        for query_count in (64, 128, 256, 384, 512):
            yield v6(f"v6-query-batch-{query_count}", "--query-batch", query_count)
        for clip in (.5, 1., 2., 5.):
            yield v6(f"v6-clip-{clip}", "--clip", clip)
        for weight in (.01, .1, .316, 1., 3.16, 10., 100.):
            for scale in ("raw", "chance"):
                yield v6(f"v6-loss-{scale}-{weight}", "--edge-weight", weight, "--loss-scale", scale)
        for objective in ("bce", "balanced_bce", "focal", "bpr"):
            yield v6(f"v6-edge-{objective}", "--edge-objective", objective)
        for coefficient in (0., .01, .1, 1.):
            yield v6(f"v6-consistency-{coefficient}", "--consistency-weight", coefficient, "--dropout", .2)
        for loss in ("mse", "cosine", "contrastive"):
            yield job(f"phase0-embedding-{loss}", "representation", "--embedding-loss", loss,
                      "--updates", 300, "--width", 256, "--lr", .001, "--val-cap", 500)
        yield job("phase0-supervised-regularizer", "representation", "--supervised-weight", 1.,
                  "--updates", 300, "--width", 256, "--lr", .001, "--val-cap", 500)
        for method in ("weighted", "stop_gradient", "pcgrad", "cagrad", "gradnorm"):
            yield v6(f"v6-gradient-{method}", "--method", method, "--loss-scale", "chance")
        for k in (4, 8, 12, 16, 32, 64):
            yield phase1(f"phase1-subgraph-{k}", "--subgraph", k, "--batch", 2)
        for batch in (1, 2, 4, 8, 16):
            yield phase1(f"phase1-batch-{batch}", "--batch", batch, "--subgraph", 8)
        for rate in (.000001, .000003, .00001, .00002, .0001):
            yield phase1(f"phase1-lm-lr-{rate}", "--lm-lr", rate)
        for objective in ("bce", "balanced_bce", "focal", "bpr"):
            yield phase1(f"phase1-edge-{objective}", "--edge-objective", objective)
        yield phase1("phase1-holdout-text", "--holdout-text")
        for variant in ("joint", "edge_only"):
            yield phase1(f"phase1-anchored-{variant}", "--variant", variant, "--edge-targets", "anchor")
        for schedule in ("uniform", "beta", "stratified"):
            yield phase1(f"phase1-mask-{schedule}", "--mask-distribution", schedule)
        for ratio in (1, 2, 5, 10):
            yield job(f"phase0-negative-{ratio}", "representation", "--negative-ratio", ratio,
                      "--updates", 300, "--width", 256, "--lr", .001, "--val-cap", 500)
    elif group == "convergence":
        yield job("v5-convergence", "component", "--variant", "v5-convergence", "--updates", 10000,
                  "--seed", 71, "--split-seed", 3001)
        for split, seed in ((3001, 71), (3003, 71), (3003, 97)):
            for scale in ("raw", "chance"):
                yield v6(f"convergence-{split}-{seed}-{scale}", "--updates", 10000, "--split-seed", split,
                         "--seed", seed, "--loss-scale", scale)
        for variant in ("joint", "text_only", "edge_only"):
            yield phase1(f"long-phase1-{variant}", "--variant", variant, "--updates", 3000, "--val-every", 100)
    elif group == "diagnostics":
        yield job("clock-and-gold-feedback", "rollout", "--batch", 4, "--val-cap", 16)
        for dataset in ("cora", "citeseer", "pubmed"):
            for seed in (0, 1, 2):
                for topology in ("train", "full"):
                    yield job(f"cf-{dataset}-{seed}-{topology}", "cf", "--dataset", dataset,
                              "--seed", seed, "--split-seed", 312, "--topology", topology,
                              "--updates", 100, "--val-cap", 128)
        for group_size in (4, 8, 16, 32):
            for entropy in (0., .001, .01, .05):
                yield job(f"path-g{group_size}-e{entropy}", "component", "--variant", "rl",
                          "--rl-group", group_size, "--rl-entropy", entropy, "--updates", 100,
                          "--diffusion-steps", 4, "--lr", .003, "--val-cap", 32)
        for weight in (.25, .5, .75):
            for reward in ("zsum", "sum"):
                yield job(f"path-{reward}-{weight}", "component", "--variant", "rl",
                          "--rl-reward", reward, "--rl-text-weight", weight,
                          "--updates", 100, "--diffusion-steps", 8, "--lr", .003, "--val-cap", 32)
    elif group == "components":
        for dataset in ("cora", "citeseer", "pubmed"):
            yield job(f"tsmi-{dataset}", "component", "--variant", "phase2", "--dataset", dataset)
            for arm in ("v1", "v2", "v3", "v4", "v41", "v5"):
                yield job(f"{arm}-{dataset}", "component", "--variant", arm, "--dataset", dataset,
                          "--seed", 42, "--split-seed", 3001, "--updates", 100, "--length", 16,
                          "--val-cap", 256, "--topology", "train")
        for arm in ("v2-tied", "v2-no-rollout", "v2-hard"):
            yield job(f"{arm}-cora", "component", "--variant", arm, "--seed", 42, "--updates", 100, "--length", 16)
        yield phase1("phase3-arxiv", "--dataset", "arxiv", "--updates", 1000, "--batch", 2)
        yield job("v41-growing-cora", "component", "--variant", "v41", "--seed", 42, "--topology", "full",
                  "--updates", 100, "--val-cap", 256)
        yield v6("computers-capacity", "--dataset", "computer", "--length", 64)
    elif group in ("local", "adapters"):
        from scripts.scientific_local import ROBERTA, discover, preflight

        paths = [ROBERTA, *discover(models)]
        ready = []
        yield job("local-inventory", "local", "--models", models)
        for path in paths:
            try:
                metadata = preflight(path)
            except Exception as error:
                print(f"Pending model {path}: {error}", file=sys.stderr, flush=True)
                continue
            ready.append((path, metadata))
        if len(ready) == 1:
            print(f"No complete additional model found in {models}. Rerun after copying.", file=sys.stderr)
        for path, metadata in ready:
            suffix = sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:8]
            tag = f"{path.name}-{suffix}"
            common = ["--model", path, "--updates", 300, "--split-seed", 3001,
                      "--lr", .003, "--clip", 5, "--encoder-batch", 16, "--query-batch", 128]
            if group == "local":
                yield job(f"local-{tag}-ensemble", "local", *common, "--variant", "ensemble",
                          "--length", 512, "--updates", 100)
                yield job(f"local-{tag}-bridge", "local", *common, "--variant", "bridge", "--length", 512)
                for length in (16, 128):
                    yield job(f"local-{tag}-context-{length}", "local", *common, "--length", length)
            else:
                backbone_type = json.loads((path / "config.json").read_text(encoding="utf-8")).get("model_type")
                roberta = backbone_type in {"roberta", "bert", "xlm-roberta"}
                if roberta:
                    target_sets = ("query,value", "query,key,value")
                elif backbone_type in {"deberta", "deberta-v2"}:
                    target_sets = ("query_proj,value_proj", "query_proj,key_proj,value_proj")
                elif backbone_type == "distilbert":
                    target_sets = ("q_lin,v_lin", "q_lin,k_lin,v_lin,out_lin")
                else:
                    target_sets = ("q_proj,v_proj", "q_proj,k_proj,v_proj,o_proj")
                mode = "lora" if roberta or backbone_type in {"deberta", "deberta-v2", "distilbert"} else "qlora"
                for rank, alpha, lr in ((4, 2, .0001), (8, 2, .0001), (16, 2, .0001), (32, 2, .0001),
                                        (8, 1, .0001), (8, 4, .0001), (8, 2, .00001), (8, 2, .0003)):
                    yield job(f"{mode}-{tag}-{rank}-{alpha}-{lr}", "local", *common, "--backbone-mode", mode,
                              "--length", 16, "--updates", 64, "--lora-rank", rank, "--lora-alpha", alpha,
                              "--lm-lr", lr, "--lora-targets", target_sets[0], "--encoder-batch", 8)
                yield job(f"{mode}-{tag}-targets", "local", *common, "--backbone-mode", mode,
                          "--length", 16, "--updates", 64, "--lora-targets", target_sets[1], "--encoder-batch", 8)
                if roberta:
                    for mode in ("random", "full"):
                        yield job(f"{mode}-{tag}", "local", *common, "--backbone-mode", mode, "--length", 16,
                                  "--updates", 64, "--encoder-batch", 8)


def summarize(path):
    rows = []
    for file in sorted(AUDIT.glob("*/result.json")):
        entry = json.loads(file.read_text(encoding="utf-8"))
        args, result = entry["arguments"], entry["result"]
        if args["stage"] == "local" and isinstance(result, dict):
            result = result.get("metrics", {})
        if (not isinstance(result, dict) or result.get("evaluation") != "validation"
                or "config" not in result):
            continue
        for family, metrics in result["arms"].items():
            row = metrics["metrics"]
            rows.append(dict(tag=args["tag"], dataset=args["dataset"], family=family,
                             split=args["split_seed"], seed=args["seed"], vocabulary=metrics["vocabulary"],
                             length=result["config"]["length"], text_ce=row["text"] if family != "structure" else None,
                             edge_bce=row["edge"] if family != "mlm" else None,
                             text_transfer=result["text_transfer"], edge_transfer=result["edge_transfer"]))
    paired = {}
    for row in rows:
        if row["family"] == "twinmask":
            group = tuple(row[k] for k in ("dataset", "vocabulary", "length", "split", "seed"))
            paired.setdefault(group, []).append(row)
    for group in paired.values():
        for row in group:
            text, edge = row["text_ce"], row["edge_bce"]
            row["pareto_nondominated"] = not any(
                other["text_ce"] <= text and other["edge_bce"] <= edge and
                (other["text_ce"] < text or other["edge_bce"] < edge) for other in group)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return len(rows)


def plot_validation():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = {"phase1": [], "v6": []}
    for path in sorted(AUDIT.glob("*/result.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        args, result = row["arguments"], row["result"]
        if args["stage"] == "phase1" and args["tag"].startswith("length-"):
            stages["phase1"].append((args["length"], args["seed"], result["history"]))
        if args["stage"] == "v6" and args["tag"].startswith("convergence-"):
            stages["v6"].append((args["tag"].removeprefix("convergence-"),
                                 result["arms"]["twinmask"]["history"]["curve"]))
    if stages["phase1"]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for length, seed, history in sorted(stages["phase1"], key=lambda row: row[:2]):
            for ax, key, ylabel in zip(axes, ("val_ce", "val_auc"), ("Validation text CE", "Validation edge AUC")):
                points = [(r["step"], r[key]) for r in history if key in r]
                if points:
                    ax.plot(*zip(*points), marker="o", label=f"{length} tokens, seed {seed}")
                ax.set(xlabel="Optimizer updates", ylabel=ylabel)
                ax.legend()
        fig.savefig(AUDIT / "phase1_length_curves.png", dpi=160)
        plt.close(fig)
    if stages["v6"]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for label, history in stages["v6"]:
            for ax, key, ylabel in zip(axes, ("text", "edge"), ("Validation text CE", "Validation edge BCE")):
                points = [(r["step"], r["dev"][key]) for r in history]
                ax.semilogx(*zip(*points), marker="o", label=label)
                ax.set(xlabel="Optimizer updates", ylabel=ylabel)
                ax.legend(fontsize=7)
        fig.savefig(AUDIT / "v6_convergence_curves.png", dpi=160)
        plt.close(fig)


def main():
    groups = ("baseline", "optimization", "convergence", "diagnostics", "components", "local", "adapters")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=(*groups, "full", "summary"), nargs="?", default="baseline")
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    AUDIT.mkdir(parents=True, exist_ok=True)
    if args.group == "summary":
        print(f"{summarize(AUDIT / 'validation_summary.json')} validation rows")
        plot_validation()
        return 0
    selected = groups[:-1] if args.group == "full" else (args.group,)
    failures = []
    env = dict(os.environ, PYTHONUTF8="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1")
    for group in selected:
        for tag, arguments in jobs(group, args.models):
            cmd = [sys.executable, "-m", "scripts.scientific_audit", *arguments, "--tag", tag]
            if args.list:
                print(subprocess.list2cmdline(cmd))
                continue
            log = AUDIT / tag / "run.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            print(f"{group} | {tag} | {log}", flush=True)
            with log.open("a", encoding="utf-8") as stream:
                stream.write(subprocess.list2cmdline(cmd) + "\n")
                stream.flush()
                status = subprocess.call(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            if status:
                failures.append((tag, status))
                print(f"Failed with exit code {status}: {tag}", file=sys.stderr, flush=True)
    if failures:
        print(f"Failed jobs: {failures}", file=sys.stderr)
    if not args.list:
        summarize(AUDIT / "validation_summary.json")
        plot_validation()
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
