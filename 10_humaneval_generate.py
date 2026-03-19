#!/usr/bin/env python3
"""
Generate multiple solutions per HumanEval problem and label PASS/FAIL.

Creates contrastive pairs for correctness direction extraction (script 11).
Generates N=20 solutions per problem using Qwen2.5-Coder-32B-Instruct at
temperature=0.8, executes each against HumanEval test cases in a sandboxed
subprocess, and saves results with checkpoint/resume support.

Usage:
    python 10_humaneval_generate.py                    # Full run
    python 10_humaneval_generate.py --dry-run           # Dataset loading only
    python 10_humaneval_generate.py --status             # Check progress
    python 10_humaneval_generate.py --n-samples 5        # Fewer samples (fast test)
"""

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import random
import gc
from pathlib import Path
from datetime import datetime

from config import (
    get_profile,
    SEED,
    HUMANEVAL_N_SAMPLES,
    HUMANEVAL_TEMPERATURE,
    HUMANEVAL_MAX_TOKENS,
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
        logging.FileHandler(LOG_PATH / "humaneval_generate.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_TAG = "qwen2.5-coder-32b"
OUTPUT_DIR = Path("results/latent_adaptors")
CHECKPOINT_PATH = OUTPUT_DIR / "humaneval_solutions.json"
EXEC_TIMEOUT = 10  # seconds per solution execution


def parse_args():
    p = argparse.ArgumentParser(description="HumanEval solution generator")
    p.add_argument("--dry-run", action="store_true",
                    help="Load dataset only, skip model loading and generation")
    p.add_argument("--status", action="store_true",
                    help="Print progress from checkpoint and exit")
    p.add_argument("--n-samples", type=int, default=HUMANEVAL_N_SAMPLES,
                    help=f"Solutions per problem (default: {HUMANEVAL_N_SAMPLES})")
    p.add_argument("--model", default=MODEL_TAG, help="Model profile tag")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------
def load_humaneval():
    """Load HumanEval dataset from HuggingFace."""
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    log.info("Loaded HumanEval: %d problems", len(ds))
    return ds


# ---------------------------------------------------------------------------
# Code extraction from LLM output
# ---------------------------------------------------------------------------
# Regex for ```python ... ``` blocks (non-greedy, DOTALL for multiline)
_CODE_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)
# Fallback: generic ``` ... ``` blocks
_GENERIC_BLOCK_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)


def extract_code(generated_text: str, problem: dict) -> str:
    """
    Extract executable code from LLM-generated text combined with the
    HumanEval problem prompt.

    HumanEval test cases call the function by name via check(entry_point),
    so we need the full function definition (prompt + body).

    Handles several common model output patterns:
    1. Code in ```python ... ``` markdown blocks
    2. Code in generic ``` ... ``` blocks
    3. Model returns full function definition (with def line)
    4. Model returns just the function body
    5. Model repeats the prompt/signature then adds the body
    """
    entry_point = problem["entry_point"]
    prompt = problem["prompt"]

    # --- Strategy 1: Extract from ```python ... ``` blocks ---
    matches = _CODE_BLOCK_RE.findall(generated_text)
    if matches:
        code = matches[0].strip()
        return _assemble_solution(code, entry_point, prompt)

    # --- Strategy 2: Extract from generic ``` ... ``` blocks ---
    matches = _GENERIC_BLOCK_RE.findall(generated_text)
    if matches:
        code = matches[0].strip()
        # Skip language tag if present (e.g., "python\n...")
        if code.startswith("python\n"):
            code = code[len("python\n"):]
        return _assemble_solution(code, entry_point, prompt)

    # --- Strategy 3: Raw text (no markdown) ---
    return _assemble_solution(generated_text.strip(), entry_point, prompt)


def _assemble_solution(code: str, entry_point: str, prompt: str) -> str:
    """
    Combine extracted code with the problem prompt to form a complete solution.

    If the code already contains the full function definition, use it as-is.
    Otherwise, prepend the prompt (which contains the function signature + docstring).
    """
    # If the extracted code already has the function definition, use it directly
    if f"def {entry_point}" in code:
        # The model may have repeated the prompt -- find the function def and
        # take everything from there to avoid duplicate imports, etc.
        # But if there are imports before the def, keep those too.
        return code

    # The model returned just the body -- prepend the prompt
    # The prompt typically ends with the docstring, so the body
    # should be indented to match
    return prompt + code


def _truncate_after_function(code: str, entry_point: str) -> str:
    """
    Truncate code after the target function ends.

    Models sometimes generate additional functions, classes, or test code
    after the requested function. We detect when indentation returns to
    top-level (non-empty, non-comment line with no indentation) after the
    function body has started.
    """
    lines = code.split("\n")
    in_function = False
    body_started = False
    result_lines = []

    for line in lines:
        if f"def {entry_point}" in line:
            in_function = True
            result_lines.append(line)
            continue

        if in_function:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                if line[0:1] not in (" ", "\t") and not line.startswith("def "):
                    # Top-level non-blank, non-comment line after function started
                    if body_started:
                        break
                if line.startswith("    ") or line.startswith("\t") or stripped == "":
                    body_started = True

            result_lines.append(line)
        else:
            result_lines.append(line)

    return "\n".join(result_lines)


# ---------------------------------------------------------------------------
# Sandboxed execution
# ---------------------------------------------------------------------------
def execute_solution(
    solution_code: str,
    test_code: str,
    entry_point: str,
    timeout: int = EXEC_TIMEOUT,
) -> dict:
    """
    Execute a solution against HumanEval test cases in a sandboxed subprocess.

    The test program follows the official HumanEval pattern:
        solution_code + test_code + "check(entry_point)"

    Returns dict with:
        - passed: bool
        - error: str or None (stderr on failure)
    """
    # Assemble the full test program following the official pattern:
    # 1. Solution code (function definition)
    # 2. Test code (defines check(candidate) with assertions)
    # 3. Call check() with the entry_point function
    full_code = (
        solution_code + "\n\n"
        + test_code + "\n"
        + f"check({entry_point})\n"
    )

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, prefix="humaneval_"
    ) as f:
        f.write(full_code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, "-u", tmp_path],
            capture_output=True,
            timeout=timeout,
            text=True,
            # Restrict environment to reduce attack surface
            env={
                "PATH": os.environ.get("PATH", ""),
                "HOME": os.environ.get("HOME", ""),
                "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
            },
        )
        if result.returncode == 0:
            return {"passed": True, "error": None}
        else:
            # Capture last line of stderr for debugging
            stderr = result.stderr.strip()
            last_line = stderr.split("\n")[-1] if stderr else "unknown error"
            return {"passed": False, "error": last_line[:200]}

    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "timeout"}
    except Exception as e:
        return {"passed": False, "error": str(e)[:200]}
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
def build_prompt(problem: dict, tokenizer) -> str:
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


# ---------------------------------------------------------------------------
# Status display
# ---------------------------------------------------------------------------
def print_status(checkpoint_path: Path):
    """Print progress summary from checkpoint file."""
    if not checkpoint_path.exists():
        print(f"No checkpoint at {checkpoint_path}")
        return

    with open(checkpoint_path) as f:
        data = json.load(f)

    n_problems = len(data)
    n_solutions = sum(len(p["solutions"]) for p in data)
    n_pass = sum(
        sum(1 for s in p["solutions"] if s["passed"])
        for p in data
    )
    n_fail = n_solutions - n_pass
    mixed = sum(
        1 for p in data
        if any(s["passed"] for s in p["solutions"])
        and any(not s["passed"] for s in p["solutions"])
    )
    all_pass = sum(
        1 for p in data
        if all(s["passed"] for s in p["solutions"])
    )
    all_fail = sum(
        1 for p in data
        if all(not s["passed"] for s in p["solutions"])
    )

    print(f"\n{'='*60}")
    print(f"  HumanEval Solution Generation — Progress Report")
    print(f"{'='*60}")
    print(f"  Checkpoint : {checkpoint_path}")
    print(f"  Problems   : {n_problems} / 164  ({100*n_problems/164:.1f}%)")
    print(f"  Solutions  : {n_solutions} ({n_pass} PASS, {n_fail} FAIL)")
    print(f"  Pass rate  : {100*n_pass/n_solutions:.1f}%")
    print(f"  Mixed (usable for DiffMean): {mixed}")
    print(f"  All-pass (excluded): {all_pass}")
    print(f"  All-fail (excluded): {all_fail}")
    print(f"{'='*60}\n")

    # Show per-problem breakdown for first few
    if n_problems > 0 and n_problems <= 10:
        for p in data:
            tag = "mixed" if p["n_pass"] > 0 and p["n_fail"] > 0 else (
                "all-pass" if p["n_fail"] == 0 else "all-fail"
            )
            print(f"  {p['task_id']}: {p['n_pass']}/{len(p['solutions'])} PASS  [{tag}]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.status:
        print_status(CHECKPOINT_PATH)
        return

    random.seed(SEED)

    # Load dataset
    ds = load_humaneval()

    if args.dry_run:
        log.info("=== DRY RUN MODE ===")
        log.info("Problems: %d, would generate %d samples each", len(ds), args.n_samples)
        log.info("Total solutions: %d", len(ds) * args.n_samples)
        log.info("")
        for i, problem in enumerate(ds):
            if i < 5:
                log.info("  [%s] entry_point=%s", problem["task_id"], problem["entry_point"])
                log.info("    prompt (first 80 chars): %s", problem["prompt"][:80].replace("\n", "\\n"))
                test_preview = problem["test"][:80].replace("\n", "\\n")
                log.info("    test  (first 80 chars): %s", test_preview)

                # Verify test assembly works
                dummy_code = problem["prompt"] + problem["canonical_solution"]
                exec_result = execute_solution(
                    dummy_code, problem["test"], problem["entry_point"]
                )
                status = "PASS" if exec_result["passed"] else f"FAIL ({exec_result['error']})"
                log.info("    canonical solution test: %s", status)
                log.info("")

        # Summary stats
        log.info("Verifying canonical solutions against test cases...")
        n_canonical_pass = 0
        for problem in ds:
            code = problem["prompt"] + problem["canonical_solution"]
            result = execute_solution(code, problem["test"], problem["entry_point"])
            if result["passed"]:
                n_canonical_pass += 1
        log.info("Canonical solutions passing: %d/%d", n_canonical_pass, len(ds))
        log.info("DRY RUN COMPLETE")
        return

    # --- GPU-dependent imports (deferred so --dry-run / --status work without torch) ---
    import torch
    import numpy as np
    from model_utils import load_model_and_tokenizer

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # Load checkpoint
    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH) as f:
            all_results = json.load(f)
        done_ids = {r["task_id"] for r in all_results}
        log.info("Resuming from checkpoint: %d problems already done", len(done_ids))
    else:
        all_results = []
        done_ids = set()

    def save_checkpoint():
        tmp_path = str(CHECKPOINT_PATH) + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(all_results, f, indent=2)
        os.replace(tmp_path, str(CHECKPOINT_PATH))

    # Load model

    profile = get_profile(args.model)
    model, tokenizer = load_model_and_tokenizer(profile)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    first_device = next(model.parameters()).device

    log.info(
        "Generating %d solutions per problem at temperature=%.1f",
        args.n_samples, HUMANEVAL_TEMPERATURE,
    )
    start_time = time.time()

    for idx, problem in enumerate(ds):
        task_id = problem["task_id"]
        if task_id in done_ids:
            continue

        # Build prompt
        formatted = build_prompt(problem, tokenizer)
        inputs = tokenizer(formatted, return_tensors="pt")
        input_ids = inputs.input_ids.to(first_device)
        prompt_len = input_ids.shape[1]

        solutions = []
        for sample_idx in range(args.n_samples):
            with torch.no_grad():
                output_ids = model.generate(
                    input_ids,
                    max_new_tokens=HUMANEVAL_MAX_TOKENS,
                    do_sample=True,
                    temperature=HUMANEVAL_TEMPERATURE,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            generated_text = tokenizer.decode(
                output_ids[0][prompt_len:], skip_special_tokens=True
            )
            full_code = extract_code(generated_text, problem)

            exec_result = execute_solution(
                full_code, problem["test"], problem["entry_point"]
            )

            solutions.append({
                "sample_idx": sample_idx,
                "generated_text": generated_text,
                "full_code": full_code,
                "passed": exec_result["passed"],
                "error": exec_result["error"],
            })

            del output_ids
            torch.cuda.empty_cache()

        n_pass = sum(1 for s in solutions if s["passed"])
        n_fail = len(solutions) - n_pass

        problem_record = {
            "task_id": task_id,
            "entry_point": problem["entry_point"],
            "prompt": problem["prompt"],
            "test": problem["test"],
            "canonical_solution": problem["canonical_solution"],
            "n_pass": n_pass,
            "n_fail": n_fail,
            "solutions": solutions,
        }

        all_results.append(problem_record)
        done_ids.add(task_id)
        save_checkpoint()

        del input_ids
        gc.collect()
        torch.cuda.empty_cache()

        elapsed = time.time() - start_time
        n_done = len(done_ids)
        n_total = len(ds)
        remaining = n_total - n_done
        rate = n_done / (elapsed / 60) if elapsed > 0 else 0

        eta_str = f"~{remaining/rate:.0f}m remaining" if rate > 0 else ""
        log.info(
            "[%d/%d] %s: %d/%d PASS  (%s%.0fm elapsed%s)",
            n_done, n_total, task_id,
            n_pass, len(solutions),
            "mixed" if (n_pass > 0 and n_fail > 0) else (
                "all-pass" if n_fail == 0 else "all-fail"
            ),
            elapsed / 60,
            f", {eta_str}" if eta_str else "",
        )

    elapsed = time.time() - start_time
    log.info("=" * 60)
    log.info(
        "COMPLETE. %d problems, %d solutions, %.1f minutes.",
        len(all_results),
        sum(len(p["solutions"]) for p in all_results),
        elapsed / 60,
    )

    # Write completion marker
    marker = OUTPUT_DIR / "generation_complete.txt"
    marker.write_text(
        f"Completed at {datetime.now().isoformat()}\n"
        f"Total problems: {len(all_results)}\n"
        f"Elapsed: {elapsed/60:.1f} minutes\n"
    )

    print_status(CHECKPOINT_PATH)


if __name__ == "__main__":
    main()
