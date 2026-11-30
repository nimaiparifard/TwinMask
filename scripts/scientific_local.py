"""Run local language models as frozen features or aligned contextual encoders."""
from collections import OrderedDict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from scripts.research_twinmask import PAD
from scripts.research_twinmask_v5 import IsolatedTwin
from scripts.scientific_v6 import fit_panel, shared_data
from twinmask.data import DIVERGE_DIR, ROOT, load

ROBERTA = Path(ROOT, "hf_models", "all-distilroberta-v1")


def preflight(path):
    from safetensors import safe_open

    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"No model config in {path}")
    json.loads((path / "config.json").read_text(encoding="utf-8"))
    tokenizer_assets = ("tokenizer.json", "tokenizer.model", "spiece.model", "vocab.txt")
    if not any((path / file).is_file() for file in tokenizer_assets) and not (
        (path / "vocab.json").is_file() and (path / "merges.txt").is_file()
    ):
        raise FileNotFoundError(f"No tokenizer assets in {path}")
    indexes = sorted(path.glob("*.safetensors.index.json")) or sorted(path.glob("pytorch_model*.bin.index.json"))
    if indexes:
        index = json.loads(indexes[0].read_text(encoding="utf-8"))
        weights = [path / name for name in sorted(set(index["weight_map"].values()))]
    else:
        weights = [file for file in (path / "model.safetensors", path / "pytorch_model.bin") if file.exists()]
    if not weights:
        raise FileNotFoundError(f"No complete weights file or shard index in {path}")
    for file in weights:
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(f"Missing checkpoint shard {file}")
        if file.suffix == ".safetensors":
            with safe_open(file, framework="pt") as reader:
                if not reader.keys():
                    raise ValueError(f"Empty checkpoint shard {file}")
    return dict(path=str(path), weights=[dict(name=weight.name, size=weight.stat().st_size,
                                              mtime_ns=weight.stat().st_mtime_ns) for weight in weights])


def discover(root):
    for config in sorted(root.rglob("config.json")):
        path = config.parent
        if not any(part.startswith(".") for part in path.relative_to(root).parts):
            yield path


def load_backbone(path, args):
    from transformers import AutoConfig, AutoModel, AutoTokenizer, BitsAndBytesConfig

    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    dtype = torch.bfloat16
    common = dict(local_files_only=True, trust_remote_code=False, torch_dtype=dtype)
    if args.backbone_mode == "random":
        model = AutoModel.from_config(config, torch_dtype=dtype).to("cuda")
    elif args.backbone_mode == "qlora":
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=dtype)
        model = AutoModel.from_pretrained(path, **common, quantization_config=quant, device_map={"": 0})
    else:
        model = AutoModel.from_pretrained(path, **common).to("cuda")
    if args.backbone_mode in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if args.backbone_mode == "qlora":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        model = get_peft_model(model, LoraConfig(r=args.lora_rank, lora_alpha=args.lora_rank*args.lora_alpha,
                                              target_modules=args.lora_targets.split(","),
                                              lora_dropout=args.dropout))
    elif args.backbone_mode == "frozen":
        model.requires_grad_(False).eval()
    else:
        # Keep trainable parameters in FP32 for AdamW, with BF16 autocast below.
        model.float()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return model, tok


class AlignedText(nn.Module):
    def __init__(self, backbone, tokenizer, vocabulary, args):
        super().__init__()
        from transformers import AutoTokenizer

        self.backbone = backbone
        self.frozen = args.backbone_mode == "frozen"
        self.chunk = args.encoder_batch
        native = backbone.config.model_type
        self.causal = native not in {"roberta", "bert", "deberta", "deberta-v2", "distilbert", "xlm-roberta"}
        canonical = AutoTokenizer.from_pretrained(ROBERTA, local_files_only=True)
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        self.empty_id = next((i for i in (tokenizer.mask_token_id, tokenizer.unk_token_id,
                                        tokenizer.eos_token_id, tokenizer.bos_token_id) if i is not None), 0)
        # Align before contextual encoding. The input mask maps to a constant independent of the target.
        vocab = vocabulary.cpu().tolist()
        direct = native == "roberta" and tokenizer.get_vocab() == canonical.get_vocab()
        if direct:
            pieces = [[i] for i in vocab]
        else:
            words = [canonical.convert_tokens_to_string([t]) for t in canonical.convert_ids_to_tokens(vocab)]
            pieces = tokenizer(words, add_special_tokens=False, verbose=False)["input_ids"]
        pieces = [[self.empty_id], [self.pad_id], [self.empty_id]] + [p or [self.empty_id] for p in pieces]
        width = max(map(len, pieces))
        packed = torch.full((len(pieces), width), self.pad_id, dtype=torch.long)
        for i, row in enumerate(pieces):
            packed[i, :len(row)] = torch.tensor(row)
        self.register_buffer("pieces", packed, persistent=False)
        self.register_buffer("lengths", torch.tensor([len(row) for row in pieces]), persistent=False)
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.limit = args.cache_mib * 1024**2
        native_limit = min(getattr(backbone.config, "max_position_embeddings", 16384), tokenizer.model_max_length)
        self.max_positions = native_limit - (2 if native == "roberta" else 0)

    def encode(self, ids):
        parts, lengths = self.pieces[ids], self.lengths[ids]
        lengths = lengths.masked_fill(ids == PAD, 0)
        offsets = lengths.cumsum(-1)
        active = torch.arange(parts.shape[-1], device=ids.device) < lengths.unsqueeze(-1)
        width = max(1, int(offsets[:, -1].max()))
        if width > self.max_positions:
            raise ValueError(f"Aligned prompt length {width} exceeds model capacity {self.max_positions}")
        positions = offsets.unsqueeze(-1) - lengths.unsqueeze(-1) + torch.arange(parts.shape[-1], device=ids.device)
        native = torch.full((len(ids), width), self.pad_id, device=ids.device, dtype=torch.long)
        row = active.nonzero(as_tuple=True)[0]
        native[row, positions[active]] = parts[active]
        attn = torch.arange(width, device=ids.device) < offsets[:, -1, None].clamp_min(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.backbone(input_ids=native, attention_mask=attn).last_hidden_state
        gather = (offsets-1).clamp_min(0).unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
        return hidden.gather(1, gather).masked_fill((ids == PAD).unsqueeze(-1), 0)

    def both_directions(self, ids):
        forward = self.encode(ids)
        if not self.causal:
            return forward
        backward = self.encode(ids.flip(1)).flip(1)
        return torch.cat((forward, backward), -1)

    def forward(self, ids):
        if self.frozen:
            key = (tuple(ids.shape), sha256(ids.cpu().contiguous().numpy().tobytes()).digest())
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key].to(ids.device)
            self.backbone.eval()
            with torch.no_grad():
                out = torch.cat([self.both_directions(block).cpu() for block in ids.split(self.chunk)])
            size = out.numel() * out.element_size()
            if size <= self.limit:
                while self.cache_bytes + size > self.limit:
                    _, old = self.cache.popitem(last=False)
                    self.cache_bytes -= old.numel() * old.element_size()
                self.cache[key] = out
                self.cache_bytes += size
            return out.to(ids.device)
        return torch.cat([checkpoint(self.both_directions, block, use_reentrant=False)
                          if self.training else self.both_directions(block) for block in ids.split(self.chunk)])


class LocalTwin(IsolatedTwin):
    def __init__(self, path, args, vocabulary, vocab, config, family):
        super().__init__(vocab, config.width, family, depth=config.depth, length=config.length,
                         dropout=config.dropout, fusion=config.fusion)
        backbone, tokenizer = load_backbone(path, args)
        self.local_encoder = AlignedText(backbone, tokenizer, vocabulary, args)
        self.pretrained_projection = nn.Linear(backbone.config.hidden_size * (2 if self.local_encoder.causal else 1),
                                              config.width)
        del self.emb, self.position, self.local

    def encode_text(self, ids):
        return self.pretrained_projection(self.local_encoder(ids).float())


@torch.no_grad()
def features(path, args):
    from twinmask.common import _lr, lp_metrics
    from twinmask.phase0 import train_return_model

    if args.backbone_mode != "frozen":
        raise ValueError("The feature comparison uses frozen backbones")
    model, tokenizer = load_backbone(path, args)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError(f"Tokenizer for {path} needs a padding or end-of-sequence token")
        tokenizer.pad_token = tokenizer.eos_token
    d = load(args.dataset)
    matrices = []
    for i in range(0, d["num_nodes"], args.encoder_batch):
        batch = tokenizer(d["texts"][i:i+args.encoder_batch], max_length=args.length,
                          truncation=True, padding=True, return_tensors="pt").to("cuda")
        mask = batch["attention_mask"].unsqueeze(-1)
        h = model(**batch).last_hidden_state.float()
        matrices.append(F.normalize((h*mask).sum(1)/mask.sum(1).clamp_min(1)).cpu())
    emb = torch.cat(matrices)
    del model
    data = dict(d, emb=emb)
    with torch.enable_grad():
        denoiser, x, _, _ = train_return_model(args.dataset, "joint", args.seed, epochs=args.updates,
                                                data=data, select_lp=False)
    from torch_geometric.utils import to_undirected

    zero = torch.zeros(len(x), device=x.device)
    _, transformed = denoiser.encode(x, zero, zero[:1], to_undirected(d["train_pos"].to(x.device)))
    y, tr, va = (d[k].numpy() for k in ("y", "train_mask", "val_mask"))
    rows = {}
    for name, matrix in (("raw", emb), ("phase0", transformed.cpu())):
        h = F.normalize(matrix)
        def score(pairs):
            return (h[pairs[0]] * h[pairs[1]]).sum(-1)

        acc, f1 = _lr(matrix.numpy(), y, tr, va, args.seed)
        rows[name] = dict(val_accuracy=acc, val_macro_f1=f1,
                          val_link=lp_metrics(score(d["val_pos"]), score(d["val_neg"])))
    if args.variant == "ensemble":
        from scripts.research_ensemble import run as ensemble

        with torch.enable_grad():
            rows["v1_historical_split"] = ensemble(args.dataset, args.seed, args.updates, torch.device("cuda"),
                                                    f"scientific_audit/{args.tag}", data=data)
    if args.variant == "bridge":
        with torch.enable_grad():
            rows["matched_diverge_bridge"] = bridge(d, emb, transformed, args)
    return rows


def bridge(data, raw, diffusion, args):
    """Hold the encoder, GNN implementation, edges, labels and optimization fixed."""
    from torch_geometric.utils import to_undirected

    root = Path(os.environ.get("TWINMASK_DIVERGE_DIR", str(Path(DIVERGE_DIR).parent)))
    if not (root / "common" / "gnn.py").exists():
        raise FileNotFoundError(f"DIVERGE's GNNEncoder is absent from {root}")
    sys.path.insert(0, str(root))
    from common.gnn import GNNEncoder

    pairs = to_undirected(data["train_pos"].to("cuda"), num_nodes=data["num_nodes"])
    y, tr, va = (data[k].to("cuda") for k in ("y", "train_mask", "val_mask"))
    probabilities = {}
    for name, features in (("raw", raw), ("phase0", diffusion)):
        torch.manual_seed(args.seed)
        x = features.detach().to("cuda")
        x = (x-x[tr].mean(0))/x[tr].std(0).clamp_min(1e-5)
        model = GNNEncoder(x.shape[1], args.width, len(data["label_names"]), args.depth,
                           "SAGE", args.dropout).to("cuda")
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        for _ in range(args.updates):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x, pairs)[tr], y[tr]).backward()
            opt.step()
        with torch.no_grad():
            probabilities[name] = model.eval()(x, pairs)[va].softmax(-1)
    probabilities["uniform_mix"] = (probabilities["raw"] + probabilities["phase0"]) / 2
    return {name: dict(accuracy=float((prob.argmax(-1) == y[va]).float().mean()),
                       nll=float(F.nll_loss(prob.clamp_min(1e-12).log(), y[va])))
            for name, prob in probabilities.items()}


def run(args):
    if args.model is None:
        available = {}
        for path in (ROBERTA, *discover(args.models)):
            try:
                available[str(path)] = dict(status="ready", **preflight(path))
            except (OSError, ValueError, RuntimeError) as error:
                available[str(path)] = dict(status="incomplete", reason=str(error))
            except Exception as error:
                # Safetensors errors are distinct from Python I/O errors.
                from safetensors import SafetensorError

                if not isinstance(error, SafetensorError):
                    raise
                available[str(path)] = dict(status="incomplete", reason=str(error))
        return available
    metadata = preflight(args.model)
    if args.variant in ("features", "bridge", "ensemble"):
        return dict(model=metadata, metrics=features(args.model, args))
    shared = shared_data(args)

    def factory(make, vocab, config, family):
        return LocalTwin(args.model, args, make.vocabulary, vocab, config, family).to("cuda")

    value = fit_panel(args, shared, factory, mask_bank=4 if args.backbone_mode == "frozen" else None)
    return dict(model=metadata, canonical_labels="RoBERTa", metrics=value)
