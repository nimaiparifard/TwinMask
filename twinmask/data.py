"""Data preparation: extract TAGs from the DIVERGE codebase, build leakage-free link splits,
cache MiniLM sentence embeddings (phase 0) and RoBERTa token ids (phase 1+)."""
import os
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
DIVERGE_DIR = os.environ.get("TWINMASK_RAW_GRAPHS", str(Path(ROOT).parent / "DIVERGE" / "datasets"))


def undirected_unique(ei, n):
    ei = ei[:, ei[0] != ei[1]]
    a = torch.minimum(ei[0], ei[1]); b = torch.maximum(ei[0], ei[1])
    key = torch.unique(a * n + b)
    return torch.stack([key // n, key % n])  # (2, E) with u < v


def sample_negatives(n, num, forbid_keys, rng, allowed=None):
    """Uniform random non-edges (u<v). forbid_keys: set of u*n+v of all true edges."""
    out = []
    pool = np.unique(allowed) if allowed is not None else np.arange(n)
    if not num:
        return torch.empty((2, 0), dtype=torch.long)
    if num < 0 or num > len(pool)*(len(pool)-1)//2:
        raise ValueError("Invalid negative sample count")
    membership = set(map(int, pool))
    unavailable = sum(key//n in membership and key%n in membership and key//n < key%n for key in forbid_keys)
    if num > len(pool)*(len(pool)-1)//2-unavailable:
        raise ValueError("Insufficient eligible non-edges")
    seen = set()
    while len(out) < num:
        u = rng.choice(pool, 2 * num); v = rng.choice(pool, 2 * num)
        for a, b in zip(u, v):
            if a == b:
                continue
            a, b = (a, b) if a < b else (b, a)
            k = int(a) * n + int(b)
            if k in forbid_keys or k in seen:
                continue
            seen.add(k); out.append((a, b))
            if len(out) == num:
                break
    return torch.tensor(out, dtype=torch.long).t()


def build_split(name, seed=0, cold_frac=0.05, val_frac=0.05, test_frac=0.10):
    g = torch.load(os.path.join(DIVERGE_DIR, f"{name}.pt"), weights_only=False, map_location="cpu")
    n = g.num_nodes
    y = g.y.view(-1)
    E = undirected_unique(g.edge_index, n)
    rng = np.random.default_rng(seed)
    all_keys = set((E[0] * n + E[1]).tolist())

    # cold-start nodes: chosen among nodes with degree >= 1; all their edges are hidden from training
    deg = torch.bincount(torch.cat([E[0], E[1]]), minlength=n)
    cand = torch.nonzero(deg > 0).view(-1).numpy()
    cold = torch.from_numpy(np.sort(rng.choice(cand, int(cold_frac * n), replace=False)))
    is_cold = torch.zeros(n, dtype=torch.bool); is_cold[cold] = True
    touch_cold = is_cold[E[0]] | is_cold[E[1]]
    both_cold = is_cold[E[0]] & is_cold[E[1]]
    cold_pos = E[:, touch_cold & ~both_cold]
    rest = E[:, ~touch_cold]

    perm = torch.from_numpy(rng.permutation(rest.shape[1]))
    nt, nv = int(test_frac * rest.shape[1]), int(val_frac * rest.shape[1])
    test_pos = rest[:, perm[:nt]]; val_pos = rest[:, perm[nt:nt + nv]]; train_pos = rest[:, perm[nt + nv:]]

    warm = torch.nonzero(~is_cold).view(-1).numpy()
    test_neg = sample_negatives(n, test_pos.shape[1], all_keys, rng, warm)
    used = set((test_neg[0] * n + test_neg[1]).tolist())
    val_neg = sample_negatives(n, val_pos.shape[1], all_keys | used, rng, warm)
    # cold negatives: one endpoint is the cold node of each positive, other endpoint random warm node
    cn = torch.empty((2, cold_pos.shape[1]), dtype=torch.long)
    cold_endpoint = torch.where(is_cold[cold_pos[0]], cold_pos[0], cold_pos[1])
    for c in cold_endpoint.unique(sorted=True).tolist():
        count = int((cold_endpoint == c).sum())
        if count > len(warm)-count:
            raise ValueError(f"Insufficient warm non-neighbors for cold node {c}")
        selected_ids = {}
        while len(selected_ids) < count:
            for v in rng.choice(warm, max(8, 2*count)):
                if min(c, v)*n+max(c, v) not in all_keys:
                    selected_ids[int(v)] = None
                if len(selected_ids) == count:
                    break
        selected = torch.tensor(list(selected_ids), dtype=torch.long)
        cn[:, cold_endpoint == c] = torch.stack((selected.clamp(max=c), selected.clamp(min=c)))
    cold_neg = cn

    texts = [t.replace("\n", " ").strip() for t in g.raw_texts]
    masks = {}
    for k in ("train_mask", "val_mask", "test_mask"):
        m = getattr(g, k, None)
        masks[k] = m.view(-1) if m is not None else None
    if masks["train_mask"] is None:  # 60/20/20 random split for datasets without public masks
        p = rng.permutation(n); m = [torch.zeros(n, dtype=torch.bool) for _ in range(3)]
        m[0][p[:int(.6 * n)]] = True; m[1][p[int(.6 * n):int(.8 * n)]] = True; m[2][p[int(.8 * n):]] = True
        masks = dict(zip(("train_mask", "val_mask", "test_mask"), m))
    hom = (y[E[0]] == y[E[1]]).float().mean().item()
    return dict(name=name, num_nodes=n, y=y, texts=texts, label_names=list(g.label_name),
                train_pos=train_pos, val_pos=val_pos, val_neg=val_neg, test_pos=test_pos, test_neg=test_neg,
                cold_nodes=cold, cold_pos=cold_pos, cold_cold_pos=E[:, both_cold], all_true_edges=E,
                cold_neg=cold_neg, homophily=hom, **masks)


@torch.no_grad()
def embed_minilm(texts, bs=256):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    return torch.from_numpy(m.encode(texts, batch_size=bs, show_progress_bar=False, convert_to_numpy=True,
                                     normalize_embeddings=True)).float()


def tokenize_roberta(texts, L=64, tokenizer_name="roberta-base", *, with_stats=False):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    if L < tok.num_special_tokens_to_add():
        raise ValueError("max_length must accommodate special tokens")
    ids = torch.full((len(texts), L), tok.pad_token_id, dtype=torch.int32)
    original = removed = truncated = 0
    for start in range(0, len(texts), 1024):
        batch = texts[start:start + 1024]
        if with_stats:
            lengths = tok(batch, add_special_tokens=False, verbose=False, return_length=True)["length"]
            capacity = L - tok.num_special_tokens_to_add()
            dropped = [max(0, length - capacity) for length in lengths]
            original += sum(lengths)
            removed += sum(dropped)
            truncated += sum(count > 0 for count in dropped)
        enc = tok(batch, truncation=True, max_length=L, padding="max_length")["input_ids"]
        ids[start:start + len(enc)] = torch.tensor(enc, dtype=torch.int32)
    if not with_stats:
        return ids
    return ids, dict(original_tokens=original, removed_tokens=removed, truncated_documents=truncated,
                     token_fraction_removed=removed / max(1, original),
                     document_fraction_truncated=truncated / max(1, len(texts)))


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(name, L=64, tokenizer_name="roberta-base", split_seed=0):
    """Return the verified cache path for an exact preprocessing request."""
    from transformers import AutoTokenizer

    os.makedirs(PROC, exist_ok=True)
    raw = Path(DIVERGE_DIR) / f"{name}.pt"
    tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    tokenizer_hash = hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()
    metadata = dict(dataset=name, tokenizer_name=tokenizer_name, tokenizer_hash=tokenizer_hash,
                    max_length=L, split_seed=split_seed, preprocessing_hash=file_hash(__file__),
                    raw_data_hash=file_hash(raw))
    fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    metadata["fingerprint"] = fingerprint
    out = Path(PROC) / f"{name}-{fingerprint}.pt"
    if out.exists():
        load(name, cache=out, expected_metadata=metadata)
        return out
    d = build_split(name, seed=split_seed)
    legacy = Path(PROC) / f"{name}.pt"
    previous = load(name) if legacy.exists() else {}
    if previous.get("texts") == d["texts"] and "emb" in previous:
        d["emb"] = previous["emb"]
        d["embedding_source"] = f"legacy:{legacy.name}"
    else:
        d["emb"] = embed_minilm(d["texts"])
        d["embedding_source"] = "sentence-transformers/all-MiniLM-L6-v2"
    d["tokens"], d["truncation"] = tokenize_roberta(d["texts"], L, tokenizer_name, with_stats=True)
    d["tokenizer_ids"] = dict(pad=tok.pad_token_id, mask=tok.mask_token_id,
                              special=tok.all_special_ids)
    d["cache_metadata"] = metadata
    fd, temporary = tempfile.mkstemp(dir=PROC, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(d, temporary)
        os.replace(temporary, out)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return out


def load(name, *, cache=None, expected_metadata=None):
    d = torch.load(cache or Path(PROC) / f"{name}.pt", weights_only=False, map_location="cpu")
    if cache is not None:
        meta = d["cache_metadata"]
        digest = hashlib.sha256(json.dumps({k: v for k, v in meta.items() if k != "fingerprint"},
                                           sort_keys=True).encode()).hexdigest()
        if (meta["dataset"] != name or tuple(d["tokens"].shape) != (d["num_nodes"], meta["max_length"])
                or digest != meta["fingerprint"] or Path(cache).stem != f"{name}-{digest}"
                or (expected_metadata is not None and meta != expected_metadata)):
            raise ValueError(f"Invalid preprocessing cache: {cache}")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "citeseer", "pubmed", "wikics", "instagram", "reddit"])
    ap.add_argument("--length", type=int, default=64)
    ap.add_argument("--tokenizer", default="roberta-base")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--publish-legacy-default", action="store_true",
                    help="Create the historical cache path if missing")
    a = ap.parse_args()
    for nm in a.datasets:
        cache = prepare(nm, a.length, a.tokenizer, a.split_seed)
        legacy = Path(PROC) / f"{nm}.pt"
        if (a.publish_legacy_default or (a.length, a.tokenizer, a.split_seed) == (64, "roberta-base", 0)) and not legacy.exists():
            os.link(cache, legacy)
        print(cache, load(nm, cache=cache)["truncation"])
