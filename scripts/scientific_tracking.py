"""Completion checks shared by the scientific audit and its queue."""
from contextlib import contextmanager
from functools import lru_cache
import errno
import hashlib
import json
import math
import os
from pathlib import Path

from twinmask.data import DIVERGE_DIR, PROC, ROOT, file_hash

# Bump when training or evaluation semantics change for an existing configuration.
PROTOCOL_REVISION = 1


@lru_cache(maxsize=None)
def cached_hash(path, size, modified_ns):
    return file_hash(path)


def fingerprint(path):
    if not path.is_file():
        return None
    stat = path.stat()
    return cached_hash(path, stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=1)
def phase1_tokenizer_hash():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("roberta-base", use_fast=True, local_files_only=True)
    return hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()


def inputs_for(args):
    name = args.dataset
    inputs = {"protocol_revision": PROTOCOL_REVISION}
    if args.variant in ("transfer_factorial", "augmentation") and args.split_seed != 3001:
        inputs["transfer_development_pool"] = 3001
    if args.variant == "augmentation":
        for option in ("augmentation_data", "text_views"):
            path = getattr(args, option)
            if path is not None:
                inputs[option] = fingerprint(path)
        tokenizer = Path(ROOT) / "hf_models" / "all-distilroberta-v1" / "tokenizer.json"
        inputs["augmentation_tokenizer"] = fingerprint(tokenizer)
    if args.variant != "synthetic" and not (args.stage == "local" and args.model is None):
        raw = Path(DIVERGE_DIR) / f"{name}.pt"
        inputs["raw_data_hash"] = fingerprint(raw)
        if inputs["raw_data_hash"] is None and args.stage in ("phase1", "tiny", "cache", "v6"):
            raise FileNotFoundError(f"Missing raw graph: {raw}")
        if args.stage in ("phase1", "tiny", "cache"):
            inputs.update(preprocessing_hash=fingerprint(Path(ROOT, "twinmask", "data.py")),
                          tokenizer_name="roberta-base", tokenizer_hash=phase1_tokenizer_hash())
        elif name != "computer":
            inputs["processed_data_hash"] = fingerprint(Path(PROC) / f"{name}.pt")
    if args.model is not None:
        from scripts.scientific_local import preflight

        inputs["model"] = preflight(args.model)
        inputs["model_config_hashes"] = {
            path.name: fingerprint(path) for path in sorted(args.model.iterdir())
            if path.is_file() and path.suffix in (".json", ".model", ".txt")
        }
    return inputs


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def has_metrics(args, value):
    if args.stage in ("phase1", "tiny"):
        history = value.get("history", [])
        if args.stage == "tiny":
            return any(row.get("step") == args.updates and finite(row.get("Lx"))
                       and finite(row.get("La")) for row in history)
        metrics = ["val_ce"] if args.variant == "text_only" else ["val_auc", "val_bce"]
        if args.variant != "edge_only" and args.variant != "text_only":
            metrics.append("val_ce")
        return any(row.get("step") == args.updates and all(finite(row.get(key)) for key in metrics)
                   for row in history)
    if args.stage == "v6":
        if args.variant == "augmentation":
            arms = value.get("arms", {})
            return (value.get("evaluation") == "development" and bool(arms)
                    and (args.augmentation_arms is None or set(arms) == set(args.augmentation_arms)) and all(
                arm["history"]["curve"][-1]["step"] == args.updates
                and all(finite(arm["metrics"][task]) for task in ("edge", "text"))
                and all(finite(arm["classification"][side][metric]) for side in ("validation", "test")
                        for metric in ("accuracy", "macro_f1"))
                and (not args.augmentation_holdout
                     or all(finite(arm["holdout"][task]) for task in ("edge", "text")))
                for arm in arms.values()))
        if args.variant == "transfer_factorial":
            if args.edge_exposure_study:
                return value.get("evaluation") == "development" and all(
                    finite(value["arms"][arm]["metrics"]["edge"])
                    for arm in ("independent_edge", "conditional_edge"))
            arms = value.get("arms", {})
            contrasts = value.get("contrasts", {})
            return value.get("evaluation") == "development" and all(
                all(finite(arms.get(arm, {}).get("metrics", {}).get(task))
                    for arm in (f"independent_{task}", f"conditional_{task}", "shared_joint", "full_joint"))
                and all(finite(contrasts.get(task, {}).get(name)) for name in
                        ("conditioning_gain", "shared_training_gain", "total_gain", "interaction_gain"))
                for task in ("text", "edge"))
        if args.variant == "synthetic":
            return all(value.get(key) for key in ("positive", "misleading", "independent", "complementary"))
        arms = value["arms"]
        return all(finite(arms[arm]["metrics"].get(metric)) for arm, metric in
                   (("mlm", "text"), ("structure", "edge"), ("twinmask", "text"), ("twinmask", "edge")))
    if args.stage == "cache":
        return len(value) == 4 and all(row.get("cache") and row.get("truncation") for row in value)
    if args.stage == "rollout":
        return isinstance(value, list) and bool(value)
    if args.stage == "component":
        key = {"phase2": "nelbo", "v5-convergence": "arms", "v5": "architectures",
               "v3": "directions", "v4": "directions", "v41": "directions"}.get(
                   args.variant, "cases" if args.variant.startswith("v2") else "metrics")
        return bool(value.get(key))
    if args.stage == "local" and args.model is None:
        return isinstance(value, dict)
    key = {"local": "metrics", "representation": "metrics", "cf": "scores", "correctness": "split"}[args.stage]
    return bool(value.get(key))


def normalized(value):
    return json.loads(json.dumps(value, default=str))


def inspect_run(folder, args, parser, inputs):
    result = folder / "result.json"
    if not result.exists():
        try:
            attempt = json.loads((folder / "attempt.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log = folder / "run.log"
            if not log.exists():
                return "pending", ""
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 4096))
                tail = stream.read()
            if b"KeyboardInterrupt" not in tail and b"Traceback" in tail:
                return "failed", "see historical run.log"
            return "interrupted", "historical log without a final result"
        status = attempt.get("status")
        if status == "failed":
            return "failed", attempt.get("error", "")
        return "interrupted", "previous attempt has no final result"
    try:
        old = json.loads(result.read_text(encoding="utf-8"))
        current = normalized(vars(args))
        saved = old["arguments"]
        if not saved or any(current.get(key) != val for key, val in saved.items()) or any(
            current[key] != normalized(parser.get_default(key)) for key in current.keys() - saved.keys()
        ):
            return "needs review", "saved arguments differ; use a fresh tag"
        if not has_metrics(args, old["result"]):
            return "needs review", "saved final metrics are incomplete; use a fresh tag"
        if "inputs" in old:
            if old["inputs"] != inputs:
                return "needs review", "data, model or protocol changed; use a fresh tag"
        else:
            if args.stage in ("phase1", "tiny", "cache"):
                caches = [row["cache"] for row in old["result"]] if args.stage == "cache" else [old["result"]["cache"]]
                keys = ("raw_data_hash", "preprocessing_hash", "tokenizer_hash", "tokenizer_name")
                if any(inputs[key] is None or cache.get(key) != inputs[key] for cache in caches for key in keys):
                    return "needs review", "historical cache provenance differs; use a fresh tag"
            return "complete", "historical result; review provenance before paper aggregation"
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return "needs review", f"invalid result ({error}); use a fresh tag"
    return "complete", ""


@contextmanager
def claim(folder, *, create=True):
    """Hold an OS lock for a run. The OS releases it even after a forced exit."""
    lock = folder / "run.lock"
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    try:
        stream = lock.open("a+b" if create else "r+b")
    except FileNotFoundError:
        if create:
            raise
        yield True
        return
    with stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            def take():
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def take():
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            take()
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            yield False
        else:
            yield True
