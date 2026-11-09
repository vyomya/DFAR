"""Run the structured (v2) critic on a GenEval-style run and write benchmark.py-ready cases.

Without --adapter this is the TRAINING-FREE structured critic (base Qwen3-VL + RULES_V2);
with --adapter it loads a LoRA checkpoint from train_critic.py. Invalid or unparseable
responses become `review` (image kept), exactly like create_instructions.py.
Resumable: rerun the same command and finished images are skipped.
"""
import argparse
import json
import time
from pathlib import Path

from create_instructions import collect
from critic_schema import RULES_V2, parse_response, render


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="Folder of <prompt>/metadata.jsonl + samples/*.png")
    p.add_argument("--out", type=Path, required=True, help="Output cases JSON (for benchmark.py --mode qwen)")
    p.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--revision", default=None)
    p.add_argument("--adapter", type=Path, help="LoRA checkpoint folder from train_critic.py")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--limit", type=int, default=0, help="Smoke test only")
    a = p.parse_args()

    items = collect(a.run, None)
    if a.limit:
        items = items[:a.limit]
    results = json.loads(a.out.read_text()) if a.out.exists() else []
    done = {(r["prompt_id"], r["sample_id"]) for r in results}
    config_path = a.out.with_suffix(".config.json")

    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        a.model, revision=a.revision, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", low_cpu_mem_usage=True)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()
    processor = AutoProcessor.from_pretrained(a.model, revision=a.revision)
    config = {"model": a.model, "revision": a.revision, "adapter": str(a.adapter.resolve()) if a.adapter else None,
              "torch": torch.__version__, "transformers": transformers.__version__, "do_sample": False,
              "max_new_tokens": a.max_new_tokens, "rules": RULES_V2, "run": str(a.run.resolve()), "schema": "v2"}
    if config_path.exists():
        old = json.loads(config_path.read_text())
        if {k: old.get(k) for k in config} != config:
            raise SystemExit(f"Cannot resume {a.out}: settings differ from the earlier run")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2))

    for case in items:
        if (case["prompt_id"], case["sample_id"]) in done:
            continue
        messages = [{"role": "user", "content": [
            {"type": "image", "image": case["image_path"]},
            {"type": "text", "text": RULES_V2 + "\nOriginal prompt: " + case["original_prompt"]}]}]
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to(model.device)
        start = time.perf_counter()
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
        raw = processor.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        try:
            d = parse_response(raw)
            instruction = render(d["edits"]) if d["decision"] == "edit" else None
            status = "ok"
        except (ValueError, KeyError, TypeError) as error:
            d = {"decision": "review", "edits": [], "error": str(error)}
            instruction, status = None, "invalid_output"
        results.append({**case, "decision": d["decision"], "instruction": instruction,
                        "edit_type": d["edits"][0]["type"] if d["edits"] else None,
                        "diagnosis": d, "status": status, "raw_response": raw,
                        "generation_seconds": time.perf_counter() - start})
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(results, indent=2))
        tmp.replace(a.out)
        print(f'{case["prompt_id"]}/{case["sample_id"]}: {d["decision"]} | {instruction}', flush=True)
    print(f"Saved {len(results)} cases to {a.out}")


if __name__ == "__main__":
    main()
