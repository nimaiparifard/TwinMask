"""Validation probes on fixed embeddings, before graph classification."""
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F
from torch_geometric.utils import to_undirected

from twinmask.data import ROOT, load
from twinmask.phase0 import train_return_model


def rank(x):
    singular = torch.linalg.svdvals(x - x.mean(0))
    probability = singular / singular.sum().clamp_min(1e-12)
    return float((-torch.special.xlogy(probability, probability).sum()).exp())


def cka(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    return float((x.T @ y).square().sum() / ((x.T @ x).norm()*(y.T @ y).norm()).clamp_min(1e-12))


def run(args):
    name = args.dataset
    d = load(name)
    original = d["emb"].float()
    representations = {"minilm": original}
    model, x, _, _ = train_return_model(
        name, "joint", args.seed, epochs=args.updates, hid=args.width,
        lr=args.lr, wd=args.wd, lam_e=args.edge_weight, negative_ratio=args.negative_ratio,
        select_lp=False, embedding_loss=args.embedding_loss, supervised_weight=args.supervised_weight)
    with torch.no_grad():
        zero = torch.zeros(d["num_nodes"], device=x.device)
        _, h = model.encode(x, zero, zero[:1], to_undirected(d["train_pos"].to(x.device)))
        representations["phase0"] = h.cpu().float()
        # The reconstruction head is an output in the same space as the source embeddings.
        noisy = .5**.5*x + .5**.5*torch.randn(x.shape, device=x.device,
                                             generator=torch.Generator(device=x.device).manual_seed(args.seed))
        hx, _ = model.encode(noisy, torch.full_like(zero, .5), zero[:1], to_undirected(d["train_pos"].to(x.device)))
        rec = model.x0(hx, noisy, torch.full_like(zero, .5)).cpu()
        reconstructed = rec * (original.std(0)+1e-6) + original.mean(0)
        representations["phase0_reconstruction"] = reconstructed
    historical = Path(ROOT, "checkpoints", f"emb_{name}_joint_s{args.seed}.pt")
    if historical.exists():
        representations["phase1_historical"] = torch.load(historical, map_location="cpu", weights_only=True).float()
    y, tr, va = d["y"], d["train_mask"], d["val_mask"]
    vo = np.flatnonzero(va.numpy())
    if len(vo) > args.val_cap:
        vo = np.sort(np.random.default_rng(args.seed).choice(vo, args.val_cap, replace=False))
    results, predictions, errors = {}, [], []
    for key, features in representations.items():
        train, dev = features[tr], features[vo]
        scaler = StandardScaler().fit(train)
        probe = LogisticRegression(max_iter=1000, random_state=args.seed).fit(scaler.transform(train), y[tr])
        pred = torch.from_numpy(probe.predict(scaler.transform(dev)))
        hit = pred == y[vo]
        predictions.append(hit)
        errors.append((~hit).float())
        normalized = F.normalize(features)
        near = (normalized[vo] @ normalized[tr].T).topk(min(5, int(tr.sum())), dim=1).indices
        neighbor_label = y[tr][near].mode(dim=1).values
        label_match = y[vo][:, None] == y[vo][None, :]
        similarity = normalized[vo] @ normalized[vo].T
        off_diag = ~torch.eye(len(vo), dtype=torch.bool)
        same = similarity[label_match & off_diag]
        different = similarity[~label_match & off_diag]
        results[key] = dict(linear_accuracy=float(hit.float().mean()),
                            knn_accuracy=float((neighbor_label == y[vo]).float().mean()),
                            effective_rank=rank(dev), cka_with_minilm=cka(dev, original[vo]),
                            cosine_with_minilm=float(F.cosine_similarity(dev, original[vo]).mean())
                            if dev.shape[-1] == original.shape[-1] else None,
                            class_separation=float(same.mean()-different.mean()) if len(same) and len(different) else None)
    correlations = torch.corrcoef(torch.stack(errors))
    ensemble_checkpoint = Path(ROOT, "checkpoints", "research_ensemble", f"{name}_42.pt")
    ensemble = None
    if ensemble_checkpoint.exists():
        saved = torch.load(ensemble_checkpoint, map_location="cpu", weights_only=True)
        ensemble = {key: dict(oracle_accuracy=float((v.argmax(-1) == saved["labels"]).any(0).float().mean()))
                    for key, v in saved["members"].items()}
    return dict(metrics=results, validation_nodes=vo.tolist(),
                error_correlation=[[float(v) if torch.isfinite(v) else None for v in row] for row in correlations],
                oracle_accuracy=float(torch.stack(predictions).any(0).float().mean()),
                historical_ensemble_test_oracles=ensemble)
