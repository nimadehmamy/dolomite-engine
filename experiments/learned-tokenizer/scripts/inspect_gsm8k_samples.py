#!/usr/bin/env python3
"""Inspect actual side-by-side GSM8K-CoT generations from unsharded checkpoints on BlueVela.

Uses the exact same `ExactLUTCompact4kTokenizer` / `AutoTokenizer` and `lm-evaluation-harness`
8-shot GSM8K-CoT prompt so you can visually audit model reasoning, answer formatting (`####`),
and verify there is zero weirdness or shortcutting.

Usage (on BlueVela GPU node or interactive srun):
  python experiments/learned-tokenizer/scripts/inspect_gsm8k_samples.py \
    --limit 8 \
    /proj/dmfexp/nima/checkpoints/learned_tokenizer_32B/lt_400M_bpe_cl100k/unsharded_step61070 \
    /proj/dmfexp/nima/checkpoints/learned_tokenizer_32B/lt_400M_compact4k_conv_s1/unsharded_step58111 \
    /proj/dmfexp/nima/checkpoints/learned_tokenizer_32B/lt_400M_byte_s4_hybrid_unet/unsharded_step72479
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import torch

LT_DIR = Path(__file__).resolve().parent
REPO_ROOT = LT_DIR.parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(LT_DIR))

import lm_engine.hf_models  # noqa: F401, E402
from transformers import AutoModelForCausalLM  # noqa: E402
from exact_compact4k_tokenizer import load_eval_tokenizer  # noqa: E402

# Canonical 4-shot CoT prefix (compact version of GSM8K-CoT few-shot prompt)
FEWSHOT_PREFIX = """Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6.

Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5.

Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39.

Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?
Answer: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8.

"""

FALLBACK_PROBLEMS = [
    (
        "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?",
        "18",
    ),
    (
        "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
        "3",
    ),
    (
        "Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in repairs. This increased the value of the house by 150%. How much profit did he make?",
        "70000",
    ),
    (
        "James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters does he run a week?",
        "540",
    ),
    (
        "Every day, Wendi feeds each of her chickens three cups of mixed chicken feed, containing seeds, mealworms and vegetables to help keep them healthy. She gives the chickens their feed in three separate meals. In the morning, she gives her flock of chickens 15 cups of feed. In the afternoon, she gives her chickens another 25 cups of feed. How many cups of feed does she need to give her chickens in the final meal of the day if the size of Wendi's flock is 20 chickens?",
        "20",
    ),
    (
        "Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them?",
        "64",
    ),
]


def load_gsm8k_problems(limit: int) -> list[tuple[str, str]]:
    try:
        from datasets import load_dataset

        ds = load_dataset("gsm8k", "main", split="test")
        probs = []
        for i in range(min(limit, len(ds))):
            q = ds[i]["question"]
            ans_m = re.search(r"####\s*(-?[\d,\.]+)", ds[i]["answer"])
            gold = ans_m.group(1).replace(",", "") if ans_m else ds[i]["answer"]
            probs.append((q, gold))
        return probs
    except Exception as exc:
        print(f"[inspect_gsm8k] Could not load HF gsm8k offline ({exc}); using {min(limit, len(FALLBACK_PROBLEMS))} canonical test problems.")
        return FALLBACK_PROBLEMS[:limit]


def extract_last_num(text: str) -> str:
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else ""


@torch.inference_mode()
def run_checkpoint(ckpt: Path, problems: list[tuple[str, str]], device: str, max_gen_chars: int = 450) -> list[str]:
    tok = load_eval_tokenizer(ckpt)
    model = AutoModelForCausalLM.from_pretrained(str(ckpt), torch_dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()
    strides = getattr(model.config, "strides", [1])
    total_stride = int(math.prod(strides))
    # Approximate token budget matching ~450 chars across cl100k (~110 tok), compact4k (~160 tok), bytes (~450 tok)
    bpt = float(getattr(model.config, "bytes_per_token", 4.4))
    max_new = min(512, max(128, int(round(max_gen_chars / max(bpt, 1.0)))))

    outputs = []
    for q, _ in problems:
        prompt = f"{FEWSHOT_PREFIX}Question: {q}\nAnswer:"
        ids = tok.encode(prompt, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        gen = model.generate(inp, max_new_tokens=max_new, temperature=0.0, use_cache=True)
        new_ids = gen[0, len(ids) :].tolist()
        text = tok.decode(new_ids, skip_special_tokens=True)
        # Cut at next "Question:" or double newline (matching lm_eval gsm8k_cot `until` stop)
        for stop in ("\nQuestion:", "\n\nQuestion:", "\n\n"):
            if stop in text:
                text = text.split(stop, 1)[0]
        outputs.append(text.strip())
    del model
    torch.cuda.empty_cache()
    print(f"[done] {ckpt.parent.name} (tok={type(tok).__name__}, stride={total_stride}, max_new={max_new})", flush=True)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    problems = load_gsm8k_problems(args.limit)
    all_outs = {ckpt.parent.name: run_checkpoint(ckpt, problems, args.device) for ckpt in args.checkpoints}

    for i, (q, gold) in enumerate(problems):
        print("\n" + "=" * 90)
        print(f"PROBLEM {i + 1} (Gold = {gold}): {q}")
        print("=" * 90)
        for name, outs in all_outs.items():
            pred = extract_last_num(outs[i])
            ok = "OK" if pred == gold else "MISS"
            print(f"[{name}] ({ok}, pred={pred!r}):\n  {outs[i]}")


if __name__ == "__main__":
    main()
