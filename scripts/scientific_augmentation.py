"""Paired training interventions for joint text and link reconstruction."""
from hashlib import sha256
from copy import copy
import json
from pathlib import Path
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn import functional as F

from scripts.research_ensemble import noise_view, schedule
from scripts.research_twinmask import Case, MASK, OTHER, PAD, corruption
from scripts.research_twinmask_v5 import IsolatedTwin, text_loss
from scripts.research_twinmask_v6 import SEARCH_SPLIT, measure, stage_cases, train
from scripts.scientific_v6 import (config_for, shared_data, supervision_pool,
                                   transfer_development_split)
from twinmask.audit_protocol import keys
from twinmask.data import ROOT, sample_negatives


TOKENIZER = Path(ROOT) / "hf_models" / "all-distilroberta-v1"
EXTERNAL = {"mlm", "edge", "graph", "joint"}
VIEWS = {"paraphrase", "consistency"}
TEXT_VIEWS = VIEWS | {"sentence_shuffle"}
CONTROLS = {"delete", "replace", "shuffle"}
NEGATIVES = {"dynamic", "hard"}
EDGE_CONTROLS = {"edge_baseline", "edge_conditional"}
UNMODIFIED = {"baseline", "independent"} | EDGE_CONTROLS


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def candidate_texts(path, originals, count, seed, sources=None):
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list):
        raise ValueError("Expected a list of title/abstract records")
    titles = {normalize(re.split(r"\s+abstract\s*:", re.sub(r"^title\s*:\s*", "", s,
              flags=re.I), maxsplit=1, flags=re.I)[0]) for s in originals}
    seen = {normalize(s) for s in originals}
    abstracts = {normalize(parts[1]) for s in originals
                 if len(parts := re.split(r"\babstract\s*:", s, maxsplit=1, flags=re.I)) > 1}
    eligible = []
    for row in rows:
        source = row.get("source") or "unknown"
        if sources is not None and source not in sources:
            continue
        title = row.get("title") or ""
        abstract = row.get("abstract") or ""
        text = f"Title: {title.strip()} Abstract: {abstract.strip()}"
        key = normalize(text)
        title_key, abstract_key = normalize(title), normalize(abstract)
        if (len(abstract.strip()) < 200 or not title_key or key in seen
                or title_key in titles or abstract_key in abstracts):
            continue
        seen.add(key)
        titles.add(title_key)
        abstracts.add(abstract_key)
        eligible.append((text, source))
    if not eligible:
        raise ValueError(f"No eligible augmentation documents in {path}")
    order = np.random.default_rng(seed).permutation(len(eligible))[:count]
    return [eligible[i] for i in order], len(eligible)


def development_data(args):
    short = copy(args)
    short.length = min(args.length, 16)
    return shared_data(short) if args.split_seed == SEARCH_SPLIT else transfer_development_split(short)


def bag(ids, vocab):
    counts = torch.zeros((len(ids), vocab), device=ids.device)
    counts.scatter_add_(1, ids, (ids > OTHER).float())
    return F.normalize(counts)


class Augmentation:
    def __init__(self, arm, args, tokenizer, external, views, shared, pool):
        self.arm, self.args, self.tokenizer = arm, args, tokenizer
        self.external, self.views = external, views
        self.info = {}
        self.shared, self.original_pool = shared, pool
        self.negative_bank = self.edge_pool = None

    def encode(self, texts, vocabulary):
        length = self.args.length
        raw = torch.cat([
            self.tokenizer(texts[i:i+512], padding="max_length", truncation=True, max_length=length+2,
                           return_tensors="pt").input_ids[:, 1:length+1]
            for i in range(0, len(texts), 512)
        ]).to(vocabulary.device)
        lookup = torch.full((50265,), OTHER, dtype=torch.long, device=vocabulary.device)
        lookup[vocabulary] = torch.arange(3, len(vocabulary)+3, device=vocabulary.device)
        return lookup[raw].masked_fill((raw <= 2) | (raw >= 50264), PAD)

    def bind(self, make, ids, fit):
        self.ids, self.fit = ids, fit
        if self.arm == "diffusion":
            self.alphas = schedule(ids.device)
        if self.arm in NEGATIVES:
            self.prepare_negatives(len(make.vocabulary)+3)
        if self.arm == "sentence_shuffle":
            rng = np.random.default_rng(self.args.seed)
            originals = self.shared[0]["texts"]
            self.views = {}
            for node in fit.cpu().tolist():
                sentences = re.split(r"(?<=[.!?])\s+", originals[node].strip())
                if len(sentences) > 1:
                    order = rng.permutation(len(sentences))
                    if (order == np.arange(len(order))).all():
                        order = np.roll(order, 1)
                    self.views[str(node)] = [" ".join(sentences[i] for i in order)]
        if self.arm in TEXT_VIEWS or (self.arm == "joint" and self.views):
            fit_set = set(fit.cpu().tolist())
            pairs = [(int(node), view) for node, texts in self.views.items()
                     if int(node) in fit_set for view in texts]
            if not pairs:
                raise ValueError("No text views for training nodes")
            rows, texts = zip(*pairs)
            self.view_rows = torch.tensor(rows, device=ids.device)
            self.view_ids = self.encode(list(texts), make.vocabulary)
            self.info["training_views"] = len(rows)
        if self.arm in EXTERNAL:
            self.extra = self.encode(self.external, make.vocabulary)
            self.extra = self.extra[(self.extra > OTHER).any(1)]
            if not len(self.extra):
                raise ValueError("External documents have no tokens in the training vocabulary")
            self.info["external_documents"] = len(self.extra)
        if self.arm in {"edge", "graph", "joint"}:
            vocab = len(make.vocabulary)+3
            similarities = bag(self.extra, vocab) @ bag(ids[fit], vocab).T
            confidence, indices = similarities.topk(min(len(fit), self.args.synthetic_degree), dim=1)
            keep = confidence >= self.args.synthetic_threshold
            rows = torch.arange(len(self.extra), device=ids.device)[:, None].expand_as(indices)
            self.links = torch.stack((fit[indices[keep]], rows[keep]+len(ids)))
            self.confidence = confidence[keep].clamp(0, 1)
            self.info["candidate_links"] = self.links.shape[1]
            if not self.links.numel():
                raise ValueError("No synthetic connections passed the threshold")

    def prepare_negatives(self, vocab):
        data, base, positives, negatives = self.shared[:4]
        n, device = len(self.ids), self.ids.device
        fit = self.fit.cpu()
        fit = fit[~torch.isin(fit, data["cold_nodes"])]
        raw_path = Path(ROOT) / "data" / "references" / f"{self.args.dataset}.pt"
        truth = data.get("all_true_edges")
        if truth is None:
            truth = torch.load(raw_path, map_location="cpu", weights_only=True)
        excluded = set().union(*(keys(edges, n) for edges in (truth, base, *positives, *negatives)),
                               *(keys(data[name], n) for name in ("val_neg", "test_neg", "cold_neg")))
        size = self.args.negative_bank_size
        original_negatives = negatives[0].shape[1]
        if size < original_negatives:
            raise ValueError(f"Negative bank size must be at least {original_negatives}")
        rng = np.random.default_rng(self.args.split_seed+907)
        bank = sample_negatives(n, size*(4 if self.arm == "hard" else 1), excluded, rng, fit.numpy()).to(device)
        if self.arm == "hard":
            vectors = bag(self.ids[fit.to(device)], vocab)
            index = torch.full((n,), -1, device=device, dtype=torch.long)
            index[fit.to(device)] = torch.arange(len(fit), device=device)
            values = torch.cat([(vectors[index[a]]*vectors[index[b]]).sum(1)
                                for a, b in bank.split(2048, dim=1)])
            selected = values.topk(size).indices
            bank = bank[:, selected]
            self.info["mean_negative_cosine"] = float(values[selected].mean())
        self.negative_bank = bank
        bank_keys = bank[0]*n+bank[1]
        if self.original_pool is not None:
            self.edge_pool = torch.cat((self.original_pool, bank_keys))
        self.info.update(negative_bank_size=size, eligible_training_nodes=len(fit),
                         negative_bank_hash=sha256(bank.cpu().contiguous().numpy().tobytes()).hexdigest())

    def rng(self, step, stream):
        return torch.Generator(device=self.ids.device).manual_seed(
            self.args.seed*4049 + step*31 + stream)

    def training_case(self, case, step):
        arm = self.arm
        if (step <= self.args.augmentation_warmup
                or arm not in CONTROLS | TEXT_VIEWS | NEGATIVES | {"graph", "joint"}):
            return case
        ids, context, base = case.ids, case.context, case.base
        pairs = case.pairs
        if self.negative_bank is not None:
            negative = case.labels == 0
            subset = torch.randperm(self.negative_bank.shape[1], device=ids.device,
                                    generator=self.rng(step, 5))[:int(negative.sum())]
            pairs = pairs.clone()
            pairs[:, negative] = self.negative_bank[:, subset]
        if arm in CONTROLS | TEXT_VIEWS or (arm == "joint" and self.views):
            rng = self.rng(step, 1)
            altered = ids.clone()
            if arm in TEXT_VIEWS or arm == "joint":
                # Group by original node and select independently from its available views.
                order = torch.randperm(len(self.view_rows), generator=rng, device=ids.device)
                last = torch.full((len(ids),), -1, device=ids.device, dtype=torch.long)
                last.scatter_reduce_(0, self.view_rows[order],
                                     torch.arange(len(order), device=ids.device), reduce="amax")
                rows = self.fit[(last[self.fit] >= 0) &
                                (torch.rand(len(self.fit), device=ids.device, generator=rng)
                                 < self.args.view_probability)]
                views = self.view_ids[order[last[rows]]]
                altered[rows] = torch.where((ids[rows] > OTHER) & (views > OTHER), views, ids[rows])
                ids = altered
                context = altered
                context = torch.where(torch.isin(torch.arange(len(ids), device=ids.device), rows)[:, None],
                                      context, case.context)
            else:
                view = ids[self.fit]
                change = ((view > OTHER) & ~case.mask[self.fit] &
                          (torch.rand(view.shape, device=ids.device, generator=rng)
                           < self.args.view_probability))
                if arm == "delete":
                    replacement = PAD
                elif arm == "replace":
                    replacement = torch.randint(3, int(ids.max())+1, view.shape, device=ids.device, generator=rng)
                else:
                    order = (torch.rand(view.shape, device=ids.device, generator=rng) +
                             (view <= OTHER)).argsort(dim=1)
                    replacement = view.gather(1, order)
                    change &= replacement > OTHER
                altered[self.fit] = torch.where(change, replacement, view)
                context = case.context.clone()
                context[self.fit] = altered[self.fit]
        mask = case.mask
        if arm in {"graph", "joint"}:
            ids, context = (torch.cat((value, self.extra)) for value in (ids, context))
            mask = torch.cat((mask, torch.zeros_like(self.extra, dtype=torch.bool)))
            base = torch.cat((base, self.links), 1)
        return Case(context, ids, mask, pairs, case.labels, case.edge_mask, base, case.rates)

    def losses(self, model, case, state, lx, la, edge_query, step):
        if step <= self.args.augmentation_warmup:
            return lx, la
        arm, weight = self.arm, self.args.augmentation_weight
        if arm in {"mlm", "joint"}:
            rng = self.rng(step, 2)
            mask = corruption(self.extra > OTHER, case.rates[0], rng)
            rows, cols = mask.nonzero(as_tuple=True)
            order = torch.randperm(len(rows), device=rows.device, generator=rng)[:self.args.query_batch]
            rows, cols = rows[order], cols[order]
            local = model.encode_text(self.extra.masked_fill(mask, MASK))
            local = local + model.shared_adapter(local)
            lx = lx + weight*text_loss(model.token(local[rows, cols]), self.extra[rows, cols]).mean()
        if arm in {"edge", "joint", "edge_mixup"}:
            rng = self.rng(step, 3)
            ids, base = state[0], case.base
            if arm == "edge_mixup":
                pairs = case.pairs[:, edge_query]
                targets = case.labels[edge_query].float()
            else:
                index = torch.randperm(len(self.confidence), device=self.ids.device,
                                       generator=rng)[:self.args.query_batch]
                pairs = self.links[:, index]
                targets = .5 + .5*self.confidence[index]
                if arm == "edge":
                    ids = torch.cat((ids, self.extra))
                else:
                    # The pseudo-target links must be hidden from their own objective.
                    base = base[:, :-self.links.shape[1]]
            _, semantic, structure, adjacency, _ = model.streams(
                ids, case.pairs, state[1], base, case.clocks(state))
            src, dst = adjacency
            count = torch.bincount(dst, minlength=len(ids)).clamp_min(1)
            neighbors = torch.zeros_like(semantic).index_add_(0, dst, semantic[src])/count[:, None]
            a, b = pairs
            cross = (semantic[a]+semantic[b]+neighbors[a]+neighbors[b])*model.fusion/4
            left, right = structure[a], structure[b]
            if arm == "edge_mixup":
                order = torch.randperm(len(targets), device=ids.device, generator=rng)
                amount = self.args.mixup_coefficient
                left, right, cross, targets = (
                    torch.lerp(value, value[order], amount) for value in (left, right, cross, targets)
                )
            logits = model.edge_scores(left, right, cross)
            if len(targets):
                la = la + weight*F.binary_cross_entropy_with_logits(logits, targets)
        if arm == "consistency":
            changed = (case.ids[self.fit] != self.ids[self.fit]).any(1)
            rows = self.fit[changed]
            if len(rows):
                augmented = state[0][rows]
                original = self.ids[rows].masked_fill(case.mask[rows], MASK)
                local = model.encode_text(augmented)
                visible = (augmented > OTHER)[..., None]
                pooled = ((local + model.shared_adapter(local))*visible).sum(1) / visible.sum(1).clamp_min(1)
                with torch.no_grad():
                    ref = model.encode_text(original)
                    visible = (original > OTHER)[..., None]
                    ref_pooled = ((ref + model.shared_adapter(ref))*visible).sum(1) / visible.sum(1).clamp_min(1)
                valid = (pooled.norm(dim=1) > 0) & (ref_pooled.norm(dim=1) > 0)
                if valid.any():
                    lx = lx + weight*(1-F.cosine_similarity(pooled[valid], ref_pooled[valid])).mean()
        if arm in {"noise", "mixup", "diffusion"}:
            rng = self.rng(step, 4)
            rows, cols = case.x_index
            order = torch.randperm(len(rows), device=rows.device, generator=rng)[:self.args.query_batch]
            rows, cols = rows[order], cols[order]
            local = model.encode_text(state[0][rows])[torch.arange(len(rows), device=rows.device), cols]
            local = local + model.shared_adapter(local)
            truth = self.ids[rows, cols]
            if arm == "noise":
                noise = torch.randn(local.shape, device=local.device, generator=rng)
                extra_loss = text_loss(model.token(local+self.args.representation_noise*noise), truth)
            elif arm == "mixup":
                shuffled = torch.randperm(len(rows), device=rows.device, generator=rng)
                amount = self.args.mixup_coefficient
                logits = model.token((1-amount)*local+amount*local[shuffled])
                extra_loss = (1-amount)*text_loss(logits, truth)+amount*text_loss(logits, truth[shuffled])
            else:
                noise = torch.randn(local.shape, device=local.device, generator=rng)
                time = torch.randint(1, self.args.diffusion_timestep+1, (len(local), 1),
                                     device=local.device, generator=rng)
                extra_loss = text_loss(model.token(noise_view(local, self.alphas[time], noise)), truth)
            lx = lx + weight*extra_loss.mean()
        return lx, la


@torch.no_grad()
def node_probe(model, make, shared, nodes):
    data, base = shared[:2]
    ids = make(1, (0., 0.), nodes[1], torch.Generator(device=nodes[0].device)).ids
    y = data["y"].reshape(-1).cpu().numpy()
    if not all(data.get(f"{part}_mask") is not None for part in ("train", "val", "test")):
        raise ValueError("Node classification requires the dataset's public masks")
    fit, dev, test = (data[f"{part}_mask"].flatten().bool().cpu().numpy()
                      for part in ("train", "val", "test"))
    if (fit & dev).any() or (fit & test).any() or (dev & test).any():
        raise ValueError("Overlapping node classification masks")
    base = base.to(ids.device)
    _, semantic, structure, adjacency, _ = model.streams(
        ids, base[:, :0], ids.new_empty(0), base, (0., 0.))
    src, dst = adjacency
    count = torch.bincount(dst, minlength=len(ids)).clamp_min(1)
    neighbor = torch.zeros_like(semantic).index_add_(0, dst, semantic[src])/count[:, None]
    features = torch.cat((semantic, structure, neighbor), 1).cpu().numpy()
    scaler = StandardScaler().fit(features[fit])
    x = scaler.transform(features)
    probe = LogisticRegression(max_iter=1000).fit(x[fit], y[fit])
    result = dict(train_nodes=int(fit.sum()), validation_nodes=int(dev.sum()), test_nodes=int(test.sum()))
    for name, mask in (("validation", dev), ("test", test)):
        pred = probe.predict(x[mask])
        result[name] = dict(accuracy=float(np.mean(pred == y[mask])),
                            macro_f1=float(f1_score(y[mask], pred, average="macro", zero_division=0)))
    return result


def run(args):
    from transformers import AutoTokenizer

    shared = development_data(args)
    config = config_for(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool, pool_info = supervision_pool(args, shared)
    if pool is not None:
        pool = pool.to(device)
    arms = args.augmentation_arms or ["independent", "baseline", "delete", "replace", "shuffle",
                                     "noise", "mixup", "mlm", "edge", "graph"]
    if len(set(arms)) != len(arms):
        raise ValueError("Augmentation arms must be unique")
    if args.augmentation_edge_only and set(arms).intersection(
        {"mlm", "joint", "noise", "mixup", "diffusion", "consistency", "independent"}
    ):
        raise ValueError("These augmentation arms require joint text and edge training")
    if NEGATIVES.intersection(arms) and args.negative_budget is not None:
        raise ValueError("Dynamic and hard negatives set their budget with --negative-bank-size")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    data = shared[0]
    # A cache can end sooner than the requested experiment window.
    overlap = min(config.length, data["tokens"].shape[1]-2)
    examples = tokenizer(data["texts"][:32], padding="max_length", truncation=True,
                         max_length=overlap+2, return_tensors="pt").input_ids
    if not torch.equal(examples[:, 1:overlap+1], data["tokens"][:32, 1:overlap+1]):
        raise ValueError("Local tokenizer disagrees with graph token cache")
    if config.length > overlap:
        texts = data["texts"]
        batches = [tokenizer(texts[i:i+512], padding="max_length", truncation=True,
                             max_length=config.length+2, return_tensors="pt").input_ids
                   for i in range(0, len(texts), 512)]
        shared = (dict(data, tokens=torch.cat(batches)), *shared[1:])
    candidates, eligible_count = [], 0
    if EXTERNAL.intersection(arms):
        if args.augmentation_data is None:
            raise ValueError("External augmentation arms require --augmentation-data")
        candidates, eligible_count = candidate_texts(args.augmentation_data, data["texts"],
                                                      args.synthetic_count, args.split_seed,
                                                      args.augmentation_source)
    views = json.loads(args.text_views.read_text(encoding="utf-8-sig")) if args.text_views else {}
    if not isinstance(views, dict) or any(
        not key.isdecimal() or not 0 <= int(key) < len(data["texts"])
        or not isinstance(texts, list)
        or any(not isinstance(view, str) or not view.strip() for view in texts)
        for key, texts in views.items()
    ):
        raise ValueError("Expected a JSON object mapping dataset node IDs to nonempty paraphrase strings")
    if VIEWS.intersection(arms) and not views:
        raise ValueError("Paraphrase and consistency arms require --text-views")

    def factory(make, vocab, cfg, family):
        return IsolatedTwin(vocab, cfg.width, family, depth=cfg.depth, length=cfg.length,
                            dropout=cfg.dropout, fusion=cfg.fusion, text_encoder=cfg.text_encoder,
                            share_adapter=True).to(device)

    results = {}
    for arm in arms:
        print(f"Training augmentation arm {arm}", flush=True)
        augmentation = (None if arm in UNMODIFIED else
                        Augmentation(arm, args, tokenizer, [text for text, _ in candidates], views, shared, pool))
        directions = {"independent": (0., 0.), "edge_baseline": (0., 0.),
                      "edge_conditional": (0., 1.)}.get(arm, (1., 1.))
        best_edge = {}

        def capture_best_edge(model, step, validation):
            if validation["edge"] < best_edge.get("score", float("inf")):
                best_edge.update(score=validation["edge"], step=step,
                                 parameters={k: v.detach().to("cpu", copy=True)
                                             for k, v in model.state_dict().items()})

        model, (make, nodes, _), history = train(
            shared, args.split_seed, args.seed, "twinmask", config, device, args.updates,
            model_factory=factory, directions=directions, fixed_steps=True, diagnostic=True,
            milestones=(32, 64, 100, 160, 300), common_prefix=args.length, edge_target_pool=pool,
            track_edge_repeats=True, augmentation=augmentation,
            single_task="edge" if args.augmentation_edge_only or arm in EDGE_CONTROLS else None,
            checkpoint_observer=capture_best_edge if args.augmentation_holdout else None)
        curve = history["curve"]
        by_step = {row["step"]: row["dev"]["edge"] for row in curve}
        metrics = measure(model, stage_cases(make, nodes, args.split_seed, device, 1),
                          common_prefix=args.length, calibration=True)
        results[arm] = dict(metrics=metrics, history=history, classification=node_probe(model, make, shared, nodes),
                            augmentation=augmentation.info if augmentation else {},
                            best_development_edge=min(by_step.values()),
                            best_development_edge_step=min(by_step, key=by_step.get),
                            late_overfitting=by_step[300]-by_step[100] if {100, 300} <= by_step.keys() else None)
        if args.augmentation_holdout:
            holdout = stage_cases(make, nodes, args.split_seed, device, 2)
            results[arm]["holdout"] = measure(model, holdout, common_prefix=args.length, calibration=True)
            model.load_state_dict(best_edge["parameters"])
            results[arm]["best_edge_checkpoint_holdout"] = dict(
                step=best_edge["step"],
                metrics=measure(model, holdout, common_prefix=args.length, calibration=True))
        print(f"{arm}: edge BCE {metrics['edge']:.5f}, text CE {metrics['text']:.5f}, "
              f"node test accuracy {results[arm]['classification']['test']['accuracy']:.4f}", flush=True)
        del model
    if len({arm["history"]["initialization_hash"] for arm in results.values()}) != 1:
        raise RuntimeError("Augmentation arms did not share initialization")
    edge_exposure = {tuple(r["edges_sampled"] for r in arm["history"]["curve"]) for arm in results.values()}
    text_exposure = {tuple(r["tokens_sampled"] for r in arm["history"]["curve"])
                     for name, arm in results.items() if name not in EDGE_CONTROLS}
    if len(edge_exposure) != 1 or len(text_exposure) > 1:
        raise RuntimeError("Real reconstruction target exposure differed across augmentation arms")
    return dict(evaluation="development", arms=results, split_audit=shared[4],
                source_counts={source: sum(s == source for _, s in candidates) for _, source in candidates},
                eligible_external_documents=eligible_count,
                candidate_hash=sha256(json.dumps(candidates).encode()).hexdigest(), **pool_info)
