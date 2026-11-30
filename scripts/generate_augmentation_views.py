"""Generate offline paraphrases exclusively for a V6 development training split."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from scripts.scientific_augmentation import development_data, normalize
from scripts.research_twinmask_v6 import SEARCH_SPLIT


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="pubmed")
    parser.add_argument("--split-seed", type=int, default=SEARCH_SPLIT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if min(args.count, args.views, args.batch) < 1 or args.split_seed in (3107, 3137):
        parser.error("Use positive counts and a development split")
    if args.output.exists():
        parser.error("Output already exists")

    args.length, args.locked_split = 16, None
    data, _, _, _, audit, *nodes = development_data(args)
    n = len(data["texts"])
    fit = (nodes[0][0] if nodes else torch.randperm(
        n, generator=torch.Generator().manual_seed(args.split_seed+17))[:int(n*.6)])
    order = torch.randperm(len(fit), generator=torch.Generator().manual_seed(args.seed))
    selected = fit[order[:args.count]].tolist()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32
    ).to(device).eval()
    result = {}
    for start in range(0, len(selected), args.batch):
        indices = selected[start:start+args.batch]
        prompts = []
        for node in indices:
            source = data["texts"][node]
            excerpt = " ".join(source.split()[:100])
            messages = [{"role": "user", "content":
                         "Paraphrase the research excerpt below in English. Preserve facts, named entities, "
                         "numbers and uncertainty. Reword and restructure the sentences without adding claims. "
                         "Return only the rewritten excerpt, without a heading.\n\n"+excerpt}]
            if tok.chat_template:
                prompts.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            else:
                prompts.append(
                    "Rewrite the excerpt without changing facts or adding claims.\n\n"
                    "Excerpt: We evaluated the method using three independent samples. "
                    "The results suggest a small increase.\n"
                    "Paraphrase: Three separate samples were used to evaluate the method. "
                    "The findings indicate a slight increase.\n\n"
                    "Excerpt: The samples were collected in May. The reason for the difference remains uncertain.\n"
                    "Paraphrase: Collection of the samples took place in May. "
                    "It is still unclear what explains the difference.\n\n"
                    f"Excerpt: {excerpt}\nParaphrase:")
        tokens = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        with torch.inference_mode():
            generated = model.generate(**tokens, max_new_tokens=170, do_sample=True, top_p=.9,
                                       temperature=.65, num_return_sequences=args.views,
                                       pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(generated[:, tokens.input_ids.shape[1]:], skip_special_tokens=True)
        for j, node in enumerate(indices):
            source = normalize(data["texts"][node])
            seen, accepted = set(), []
            options = texts[j*args.views:(j+1)*args.views]
            for raw in options:
                text = " ".join(raw.split("\n\n", 1)[0].split())
                key = normalize(text)
                if len(key.split()) < 16 or key in source or key in seen:
                    continue
                seen.add(key)
                accepted.append(text)
            if accepted:
                result[node] = accepted
        print(f"Processed {min(start+args.batch, len(selected))}/{len(selected)} training documents", flush=True)
    if not result:
        raise RuntimeError("Model returned no usable views")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload+"\n")
    args.output.with_suffix(args.output.suffix+".metadata.json").write_text(json.dumps({
        "dataset": args.dataset, "split_seed": args.split_seed, "seed": args.seed,
        "split_hash": audit["split_hash"], "model": str(args.model.resolve()),
        "prompt_format": "chat" if tok.chat_template else "few-shot completion",
        "requested_documents": len(selected), "accepted_documents": len(result),
        "accepted_views": sum(map(len, result.values())),
        "content_sha256": sha256((payload+"\n").encode()).hexdigest(),
    }, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
