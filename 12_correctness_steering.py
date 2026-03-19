#!/usr/bin/env python3
"""
Activation steering experiment: inject correctness direction during generation.

Tests whether the correctness direction extracted by script 11 causally
improves pass@1 on HumanEval (in-distribution) and MBPP (out-of-distribution).

Requires: directions/qwen2.5-coder-32b/correctness_layer*.pt (from script 11)

Usage:
    python 12_correctness_steering.py                         # Full run (HumanEval + MBPP)
    python 12_correctness_steering.py --benchmark humaneval   # HumanEval only
    python 12_correctness_steering.py --benchmark mbpp        # MBPP only
    python 12_correctness_steering.py --dry-run               # Verify pipeline without model
    python 12_correctness_steering.py --status                # Check progress
"""

import argparse
import ast
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
import gc
import random
from datetime import datetime
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm
from datasets import load_dataset

from config import (
    get_profile,
    SEED,
    HUMANEVAL_MAX_TOKENS,
    STEERING_ALPHAS,
)
from model_utils import (
    load_model_and_tokenizer,
    find_direction_file,
    get_directions_dir,
    ActivationSteerer,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_PATH = Path("logs")
LOG_PATH.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH / "steering_run.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_TAG = "qwen2.5-coder-32b"
OUTPUT_DIR = Path("results/latent_adaptors")
RESULTS_PATH = OUTPUT_DIR / "steering_results.json"
PRIMARY_LAYER = 48


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Correctness steering experiment")
    p.add_argument("--dry-run", action="store_true",
                    help="Load direction + datasets, verify pipeline, skip model")
    p.add_argument("--status", action="store_true",
                    help="Print progress from checkpoint and exit")
    p.add_argument("--model", default=MODEL_TAG, help="Model profile tag")
    p.add_argument("--layer", type=int, default=PRIMARY_LAYER,
                    help=f"Steering layer (default: {PRIMARY_LAYER})")
    p.add_argument("--benchmark", default="both",
                    choices=["humaneval", "mbpp", "both"],
                    help="Which benchmark(s) to run")
    p.add_argument("--alphas", default=None, type=str,
                    help="Override alphas, comma-separated (e.g. '0.5,1.0,2.0')")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Code execution
# ---------------------------------------------------------------------------
def execute_solution(solution_code: str, test_code: str, timeout: int = 10) -> bool:
    """Execute solution against test cases in a sandboxed subprocess."""
    full_code = solution_code + "\n" + test_code + "\n"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(full_code)
        tmp_path = f.name
    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            timeout=timeout,
            text=True,
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False
    finally:
        os.unlink(tmp_path)


def check_python_parseable(code: str) -> bool:
    """Check if code is syntactically valid Python."""
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


# ---------------------------------------------------------------------------
# Code extraction
# ---------------------------------------------------------------------------
def _extract_from_markdown(text: str) -> str | None:
    """Try to extract code from markdown fenced blocks."""
    if "```python" in text:
        blocks = text.split("```python")
        if len(blocks) > 1:
            return blocks[1].split("```")[0].strip()

    if "```" in text:
        blocks = text.split("```")
        if len(blocks) > 1:
            code = blocks[1].strip()
            if code.startswith("python\n"):
                code = code[7:]
            return code

    return None


def extract_code_humaneval(generated_text: str, problem: dict) -> str:
    """
    Extract function from generated text for HumanEval.

    HumanEval test cases call the function by name, so the final code must
    include the full function definition (signature from the prompt + body).
    """
    entry_point = problem["entry_point"]

    code = _extract_from_markdown(generated_text)
    if code is not None:
        if f"def {entry_point}" in code:
            return code
        # Model returned just the body -- prepend the prompt signature
        return problem["prompt"] + code

    # No markdown -- check if raw text has the function def
    if f"def {entry_point}" in generated_text:
        return generated_text

    # Fallback: prepend the prompt (function signature + docstring) to raw output
    return problem["prompt"] + generated_text


def extract_code_mbpp(generated_text: str, problem: dict) -> str:
    """
    Extract function from generated text for MBPP.

    MBPP prompts are task descriptions (not function signatures), so the model
    must produce the full function. No signature prepending needed.
    """
    code = _extract_from_markdown(generated_text)
    if code is not None:
        return code

    # Raw text as-is
    return generated_text


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
def build_humaneval_prompt(problem: dict, tokenizer) -> str:
    """Build chat-formatted prompt for a HumanEval problem."""
    user_msg = (
        "Complete the following Python function. "
        "Return ONLY the complete function implementation, no explanations.\n\n"
        f"{problem['prompt']}"
    )
    messages = [{"role": "user", "content": user_msg}]
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )


def build_mbpp_prompt(problem: dict, tokenizer) -> str:
    """Build chat-formatted prompt for an MBPP problem."""
    user_msg = (
        f"{problem['text']}\n\n"
        "Write a Python function to solve this. "
        "Return ONLY the function implementation, no explanations."
    )
    messages = [{"role": "user", "content": user_msg}]
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------
def load_checkpoint() -> dict:
    """Load existing results checkpoint, or return empty structure."""
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH) as f:
            return json.load(f)
    return {}


def save_checkpoint(data: dict):
    """Save results checkpoint."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(data, f, indent=2)


def condition_key(benchmark: str, condition_name: str, alpha: float) -> str:
    """Unique key for a (benchmark, condition, alpha) run."""
    return f"{benchmark}__{condition_name}__alpha={alpha}"


# ---------------------------------------------------------------------------
# Single-condition runner
# ---------------------------------------------------------------------------
def run_condition(
    model,
    tokenizer,
    problems: list,
    benchmark_name: str,
    direction: torch.Tensor | None,
    alpha: float,
    condition_name: str,
    layer: int,
    max_tokens: int,
) -> dict:
    """
    Run one (benchmark, condition, alpha) sweep.

    direction=None and alpha=0 for baseline (no steering hook).
    Greedy decoding (do_sample=False) at all alpha levels.
    """
    first_device = next(model.parameters()).device
    label = f"{condition_name}_alpha={alpha}"
    log.info("  [%s] Running %s (%d problems)...", benchmark_name, label, len(problems))

    n_pass = 0
    n_parseable = 0
    total_length = 0
    per_problem = []

    for problem in tqdm(problems, desc=label, leave=False):
        # Build prompt
        if benchmark_name == "humaneval":
            formatted = build_humaneval_prompt(problem, tokenizer)
        else:
            formatted = build_mbpp_prompt(problem, tokenizer)

        inputs = tokenizer(formatted, return_tensors="pt")
        input_ids = inputs.input_ids.to(first_device)
        prompt_len = input_ids.shape[1]

        # Generate: baseline (no hook) or steered
        if alpha == 0.0 or direction is None:
            with torch.no_grad():
                output_ids = model.generate(
                    input_ids,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
        else:
            steerer = ActivationSteerer(model, layer_idx=layer, direction=direction, alpha=alpha)
            with steerer, torch.no_grad():
                output_ids = model.generate(
                    input_ids,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

        generated_text = tokenizer.decode(
            output_ids[0][prompt_len:], skip_special_tokens=True
        )

        # Extract code and evaluate
        if benchmark_name == "humaneval":
            full_code = extract_code_humaneval(generated_text, problem)
            test_code = problem["test"]
            task_id = problem["task_id"]
        else:
            full_code = extract_code_mbpp(generated_text, problem)
            test_code = "\n".join(problem["test_list"])
            task_id = str(problem["task_id"])

        passed = execute_solution(full_code, test_code)
        parseable = check_python_parseable(full_code)

        if passed:
            n_pass += 1
        if parseable:
            n_parseable += 1
        total_length += len(generated_text)

        per_problem.append({
            "task_id": task_id,
            "passed": passed,
            "parseable": parseable,
            "generated_length": len(generated_text),
        })

        del input_ids, output_ids
        torch.cuda.empty_cache()

    n_total = len(problems)
    pass_at_1 = n_pass / n_total if n_total > 0 else 0.0
    coherence = n_parseable / n_total if n_total > 0 else 0.0
    avg_length = total_length / n_total if n_total > 0 else 0.0

    result = {
        "benchmark": benchmark_name,
        "condition": condition_name,
        "alpha": alpha,
        "pass_at_1": pass_at_1,
        "n_pass": n_pass,
        "n_total": n_total,
        "coherence": coherence,
        "avg_length": avg_length,
        "per_problem": per_problem,
    }

    log.info(
        "    pass@1=%d/%d (%.1f%%), coherence=%.1f%%, avg_len=%.0f",
        n_pass, n_total, 100 * pass_at_1, 100 * coherence, avg_length,
    )
    return result


# ---------------------------------------------------------------------------
# Status printer
# ---------------------------------------------------------------------------
def print_status():
    if not RESULTS_PATH.exists():
        print(f"No results at {RESULTS_PATH}")
        return

    with open(RESULTS_PATH) as f:
        data = json.load(f)

    conditions = data.get("conditions", [])
    if not conditions:
        print("Results file exists but contains no conditions.")
        return

    # Group by benchmark
    benchmarks = {}
    for c in conditions:
        b = c["benchmark"]
        benchmarks.setdefault(b, []).append(c)

    for bench, conds in benchmarks.items():
        print(f"\n{'='*65}")
        print(f"  {bench.upper()}")
        print(f"{'='*65}")
        print(f"  {'Condition':<30} {'pass@1':>8} {'Coherence':>10} {'Avg Len':>8}")
        print(f"  {'-'*30} {'-'*8} {'-'*10} {'-'*8}")
        for c in sorted(conds, key=lambda x: (x["condition"], x["alpha"])):
            label = f"{c['condition']}_alpha={c['alpha']}"
            print(
                f"  {label:<30} {c['pass_at_1']:>8.1%}"
                f" {c['coherence']:>10.1%}"
                f" {c['avg_length']:>8.0f}"
            )

    # Summary
    print(f"\n  Results file: {RESULTS_PATH}")
    if "metadata" in data:
        meta = data["metadata"]
        print(f"  Model: {meta.get('model_id', 'N/A')}")
        print(f"  Layer: {meta.get('layer', 'N/A')}")
        if "completed_at" in meta:
            print(f"  Completed: {meta['completed_at']}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.status:
        print_status()
        return

    alphas = (
        [float(x) for x in args.alphas.split(",")]
        if args.alphas
        else list(STEERING_ALPHAS)
    )

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # ----- Load direction -----
    directions_dir = get_directions_dir(args.model)
    direction_path = find_direction_file("correctness", args.layer, directions_dir)
    saved = torch.load(str(direction_path), weights_only=False)
    direction = saved["direction"]
    direction = direction / direction.norm()  # ensure unit norm
    log.info(
        "Loaded direction: %s (AUROC=%.4f, layer=%d, shape=%s)",
        direction_path.name, saved.get("auroc", 0), args.layer, tuple(direction.shape),
    )

    # Random direction for negative control (same dimensionality, unit norm)
    torch.manual_seed(SEED)
    random_direction = torch.randn_like(direction)
    random_direction = random_direction / random_direction.norm()

    # ----- Build condition schedule -----
    # alpha=0 is always baseline (no steering, greedy)
    # Correctness direction at each alpha
    # Random control at alpha=2.0 and 4.0
    conditions = []
    conditions.append((0.0, None, "baseline"))
    for a in alphas:
        conditions.append((a, direction, "correctness"))
    conditions.append((2.0, random_direction, "random_control"))
    conditions.append((4.0, random_direction, "random_control"))

    # ----- Dry run -----
    if args.dry_run:
        log.info("=== DRY RUN ===")
        log.info("Direction shape: %s", tuple(direction.shape))
        log.info("Layer: %d", args.layer)
        log.info("Alphas: %s", alphas)
        log.info("Conditions (%d):", len(conditions))
        for alpha, _, cname in conditions:
            log.info("  %s alpha=%.1f", cname, alpha)

        if args.benchmark in ("humaneval", "both"):
            ds = load_dataset("openai/openai_humaneval", split="test")
            log.info("HumanEval: %d problems", len(ds))
            for i, p in enumerate(ds):
                if i < 3:
                    log.info("  [%s] %s", p["task_id"], p["entry_point"])

        if args.benchmark in ("mbpp", "both"):
            ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
            log.info("MBPP (sanitized): %d problems", len(ds))
            for i, p in enumerate(ds):
                if i < 3:
                    log.info("  [%s] %s", p["task_id"], p["text"][:80])

        log.info("DRY RUN COMPLETE — pipeline verified")
        return

    # ----- Load model -----
    profile = get_profile(args.model)
    model, tokenizer = load_model_and_tokenizer(profile)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    log.info("Model loaded: %s", profile["model_id"])

    # ----- Load checkpoint for resume -----
    checkpoint = load_checkpoint()
    done_keys = set()
    existing_conditions = checkpoint.get("conditions", [])
    for c in existing_conditions:
        dk = condition_key(c["benchmark"], c["condition"], c["alpha"])
        done_keys.add(dk)

    if done_keys:
        log.info("Resuming: %d conditions already completed", len(done_keys))

    # ----- Determine benchmarks to run -----
    benchmarks_to_run = []
    if args.benchmark in ("humaneval", "both"):
        benchmarks_to_run.append("humaneval")
    if args.benchmark in ("mbpp", "both"):
        benchmarks_to_run.append("mbpp")

    # ----- Main loop -----
    start_time = time.time()
    new_conditions = 0

    for bench_name in benchmarks_to_run:
        if bench_name == "humaneval":
            ds = load_dataset("openai/openai_humaneval", split="test")
        else:
            ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")

        problems = list(ds)
        log.info("\n%s: %d problems", bench_name.upper(), len(problems))

        for alpha, dir_vec, cond_name in conditions:
            ck = condition_key(bench_name, cond_name, alpha)
            if ck in done_keys:
                log.info("  Skipping %s (already done)", ck)
                continue

            result = run_condition(
                model, tokenizer, problems, bench_name,
                dir_vec, alpha, cond_name, args.layer, HUMANEVAL_MAX_TOKENS,
            )

            existing_conditions.append(result)
            done_keys.add(ck)
            new_conditions += 1

            # Save checkpoint after each condition
            checkpoint["conditions"] = existing_conditions
            checkpoint["metadata"] = {
                "model_id": profile["model_id"],
                "model_tag": args.model,
                "layer": args.layer,
                "alphas": alphas,
                "seed": SEED,
                "max_tokens": HUMANEVAL_MAX_TOKENS,
                "last_updated": datetime.now().isoformat(),
            }
            save_checkpoint(checkpoint)

            gc.collect()
            torch.cuda.empty_cache()

    elapsed = time.time() - start_time
    checkpoint["metadata"]["completed_at"] = datetime.now().isoformat()
    checkpoint["metadata"]["elapsed_minutes"] = elapsed / 60
    save_checkpoint(checkpoint)

    log.info("=" * 60)
    log.info(
        "COMPLETE. %d conditions total (%d new this run). Elapsed: %.1f minutes.",
        len(existing_conditions), new_conditions, elapsed / 60,
    )
    log.info("Results saved to %s", RESULTS_PATH)

    print_status()


if __name__ == "__main__":
    main()
