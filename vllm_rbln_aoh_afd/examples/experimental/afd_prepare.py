import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

from afd_common import digest, write_json
from afd_diverse_corpus import PlainHTML

RECIPES = Path(__file__).with_name("afd_data") / "workloads.json"


def corpus(args):
    from transformers import AutoTokenizer

    recipe = json.loads(RECIPES.read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        recipe["model_id"], revision=recipe["revision"], local_files_only=True
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    args.source_dir.mkdir(parents=True, exist_ok=True)
    bodies, records = {}, []
    count = recipe["workloads"][args.workload]["requests"]
    for lane, row in enumerate(recipe["requests"][:count]):
        book = row["source_url"].rsplit("/", 1)[1]
        html = row["download_url"].endswith((".html", ".htm"))
        source = args.source_dir / f"source-{book}.{'html' if html else 'txt'}"
        if book not in bodies:
            if not source.exists():
                if not args.download:
                    raise FileNotFoundError(
                        f"missing {source.name}; supply --source-dir or --download"
                    )
                request = urllib.request.Request(
                    row["download_url"], headers={"User-Agent": "AFD-reproduction/1.0"}
                )
                with urllib.request.urlopen(request, timeout=60) as response:
                    raw = response.read()
                if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
                    raise ValueError(
                        "download differs from the pinned source; supply the "
                        "original source bytes"
                    )
                source.write_bytes(raw)
            raw = source.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
                raise ValueError(f"source hash mismatch: {source.name}")
            text = raw.decode("utf-8-sig")
            if html:
                parser = PlainHTML()
                parser.feed(text)
                text = "\n".join(parser.parts)
            start = re.search(
                r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n", text
            )
            end = re.search(r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text)
            if not start or not end:
                raise ValueError("source body boundaries are missing")
            bodies[book] = tokenizer.encode(
                text[start.end() : end.start()], add_special_tokens=False
            )
        begin = row["body_token_offset"]
        ids = bodies[book][begin : begin + recipe["prompt_tokens"]]
        prompt = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        if (
            digest(ids) != row["prompt_ids_sha256"]
            or hashlib.sha256(prompt.encode()).hexdigest() != row["prompt_sha256"]
        ):
            raise ValueError(f"pinned excerpt changed at lane {lane}")
        if tokenizer.encode(prompt, add_special_tokens=False) != ids:
            raise ValueError("tokenizer round trip changed the excerpt")
        filename = f"prompt-{lane:02d}.txt"
        (args.output_dir / filename).write_bytes(prompt.encode())
        records.append(
            row
            | dict(
                request_id=f"document-{lane:02d}",
                prompt_file=filename,
                prompt_token_ids=ids,
            )
        )
    data = {
        k: recipe[k]
        for k in ("model_id", "revision", "prompt_tokens", "generated_tokens")
    }
    data.update(schema="afd.request_batch.v1", requests=records)
    write_json(args.output_dir / "requests.json", data)


def capture(manifest, output, threads):
    import torch
    from afd_common import _resolve_local_snapshot
    from afd_request_batch import RequestBatch, file_sha256
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, Qwen2MoeForCausalLM

    if output.exists():
        raise FileExistsError(output)
    batch = RequestBatch(manifest)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    snapshot = _resolve_local_snapshot(batch.data["model_id"], batch.data["revision"])
    batch.validate_tokenizer(
        AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    )
    model = Qwen2MoeForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    ).eval()
    captures, first_tokens = [], []
    for ids in batch.prompt_ids:
        values, step = {}, [0]
        hooks = []
        for layer, block in enumerate(model.model.layers):

            def record(module, inputs, layer=layer, step=step, values=values):
                phase = "prefill" if step[0] == 0 else "decode"
                values[f"{phase}.{layer}"] = (
                    inputs[0][0, :128].to(torch.bfloat16).clone().contiguous()
                )

            hooks.append(block.mlp.register_forward_pre_hook(record))
        try:
            with torch.inference_mode():
                current = torch.tensor([ids], dtype=torch.int64)
                mask = torch.ones_like(current)
                cache = None
                for index in range(2):
                    step[0] = index
                    result = model(
                        input_ids=current,
                        attention_mask=mask,
                        past_key_values=cache,
                        use_cache=True,
                        output_attentions=False,
                        output_hidden_states=False,
                        output_router_logits=False,
                        logits_to_keep=1,
                        return_dict=True,
                    )
                    if index == 0:
                        token = int(result.logits[0, -1].argmax())
                        first_tokens.append(token)
                        current = torch.tensor([[token]], dtype=torch.int64)
                        mask = torch.cat(
                            (mask, torch.ones((1, 1), dtype=torch.int64)), dim=1
                        )
                        cache = result.past_key_values
                del result, cache
        finally:
            for hook in hooks:
                hook.remove()
        captures.append(values)
    tensors = {key: torch.stack([row[key] for row in captures]) for key in captures[0]}
    metadata = dict(
        schema="afd.warmup.v3",
        model_id=batch.data["model_id"],
        revision=batch.data["revision"],
        config_sha256=file_sha256(snapshot / "config.json"),
        input_ids_sha256=digest(batch.prompt_ids),
        first_token_ids=json.dumps(first_tokens),
    )
    save_file(tensors, str(output), metadata=metadata)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("corpus")
    p.add_argument("--workload", choices=("b24", "b54"), required=True)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    p = sub.add_parser("warmup")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.action == "corpus":
        corpus(args)
    else:
        if args.threads < 1:
            parser.error("positive CPU thread count required")
        capture(args.manifest, args.output, args.threads)


if __name__ == "__main__":
    main()
