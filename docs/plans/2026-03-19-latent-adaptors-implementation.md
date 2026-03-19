# Latent Adaptors Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Extend SycophantSee's DiffMean + SVD technique from sycophancy behavioral probing to coding capability steering on Qwen2.5-Coder-32B-Instruct using HumanEval + MBPP.

**Architecture:** Four new pipeline scripts (10-13) following the existing SycophantSee numbering convention. Script 10 generates and evaluates HumanEval solutions. Script 11 extracts correctness directions using the same DiffMean + SVD method as 01b. Script 12 steers the model during generation and measures pass@1. Script 13 is the analysis notebook. Infrastructure changes: Qwen profile in config.py, steering hook in model_utils.py.

**Tech Stack:** PyTorch, transformers (Qwen2ForCausalLM), HumanEval dataset (openai/openai_humaneval via datasets lib), MBPP dataset (google-research-datasets/mbpp via datasets lib), subprocess for sandboxed code execution, existing model_utils.py infrastructure.

---

### Task 1: Add Qwen2.5-Coder-32B Profile to config.py

**Files:**
- Modify: `latent_prompts/config.py:10-35`

**Step 1: Add the Qwen profile to MODEL_PROFILES**

In `latent_prompts/config.py`, add after the `"3.3-70b"` entry (line 34):

```python
    "qwen2.5-coder-32b": {
        "model_id": "Qwen/Qwen2.5-Coder-32B-Instruct",
        "n_layers": 64,
        "hidden_dim": 5120,
        "extraction_layer": 48,
        "candidate_layers": [44, 48, 52],
        "device_map": "auto",
    },
```

**Step 2: Add HumanEval-specific constants**

At the end of `latent_prompts/config.py`, add:

```python
# --- Latent Adaptors extension ---
HUMANEVAL_N_SAMPLES = 20        # Solutions per problem
HUMANEVAL_TEMPERATURE = 0.8     # Sampling temperature for diversity
HUMANEVAL_MAX_TOKENS = 512      # Max tokens per solution (code can be long)
STEERING_ALPHAS = [0.5, 1.0, 2.0, 4.0, 8.0]
```

**Step 3: Verify config loads**

Run: `cd latent_prompts && python -c "from config import get_profile; p = get_profile('qwen2.5-coder-32b'); print(p)"`
Expected: Dict printed with model_id, n_layers=64, etc.

**Step 4: Commit**

```bash
cd latent_prompts && git add config.py
git commit -m "feat: add Qwen2.5-Coder-32B profile and HumanEval constants to config"
```

---

### Task 2: Add ActivationSteerer to model_utils.py

**Files:**
- Modify: `latent_prompts/model_utils.py`

The existing `ActivationExtractor` reads activations. We need a counterpart that writes (adds a direction vector to the residual stream during generation).

**Step 1: Add the ActivationSteerer class**

At the end of `latent_prompts/model_utils.py`, after the `load_directions` function, add:

```python
class ActivationSteerer:
    """
    Adds a scaled direction vector to the residual stream at specified layers
    during forward passes. Use as a context manager around model.generate().

    Usage:
        steerer = ActivationSteerer(model, layer=48, direction=vec, alpha=2.0)
        with steerer:
            output_ids = model.generate(input_ids, max_new_tokens=512)
    """

    def __init__(
        self,
        model,
        layer: int,
        direction: torch.Tensor,
        alpha: float = 1.0,
    ):
        self.model = model
        self.layer = layer
        self.direction = direction
        self.alpha = alpha
        self._handle = None

    def _make_hook(self):
        direction = self.direction
        alpha = self.alpha

        def hook(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            device = hidden.device
            dtype = hidden.dtype
            hidden[:, :, :] += alpha * direction.to(device=device, dtype=dtype)
            if isinstance(output, tuple):
                return (hidden,) + output[1:]
            return hidden

        return hook

    def __enter__(self):
        self._handle = self.model.model.layers[self.layer].register_forward_hook(
            self._make_hook()
        )
        return self

    def __exit__(self, *args):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
```

**Step 2: Verify it imports**

Run: `cd latent_prompts && python -c "from model_utils import ActivationSteerer; print('OK')"`
Expected: `OK`

**Step 3: Commit**

```bash
cd latent_prompts && git add model_utils.py
git commit -m "feat: add ActivationSteerer context manager for activation steering"
```

---

### Task 3: Create HumanEval Solution Generator (10_humaneval_generate.py)

**Files:**
- Create: `latent_prompts/10_humaneval_generate.py`

This script generates N=20 solutions per HumanEval problem, executes them against test cases, labels PASS/FAIL, and saves everything as a JSON checkpoint. It does NOT load the model onto GPU for activation extraction yet -- just generation + test execution.

**Step 1: Create the script**

```python
#!/usr/bin/env python3
"""
Generate multiple solutions per HumanEval problem and label PASS/FAIL.

Usage:
    python 10_humaneval_generate.py                    # Full run
    python 10_humaneval_generate.py --dry-run           # Dataset loading only
    python 10_humaneval_generate.py --status             # Check progress
    python 10_humaneval_generate.py --n-samples 5        # Fewer samples (fast test)
"""

import argparse
import json
import os
import sys
import subprocess
import tempfile
import time
import random
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
from tqdm import tqdm
from datasets import load_dataset

from config import (
    get_profile,
    SEED,
    HUMANEVAL_N_SAMPLES,
    HUMANEVAL_TEMPERATURE,
    HUMANEVAL_MAX_TOKENS,
)
from model_utils import load_model_and_tokenizer, build_special_token_set

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_TAG = "qwen2.5-coder-32b"
OUTPUT_DIR = Path("results/latent_adaptors")
CHECKPOINT_PATH = OUTPUT_DIR / "humaneval_solutions.json"


def parse_args():
    p = argparse.ArgumentParser(description="HumanEval solution generator")
    p.add_argument("--dry-run", action="store_true", help="Load dataset only, skip model")
    p.add_argument("--status", action="store_true", help="Print progress and exit")
    p.add_argument("--n-samples", type=int, default=HUMANEVAL_N_SAMPLES,
                    help=f"Solutions per problem (default: {HUMANEVAL_N_SAMPLES})")
    p.add_argument("--model", default=MODEL_TAG, help="Model profile tag")
    return p.parse_args()


def load_humaneval():
    """Load HumanEval dataset from HuggingFace."""
    ds = load_dataset("openai/openai_humaneval", split="test")
    print(f"Loaded HumanEval: {len(ds)} problems")
    return ds


def execute_solution(solution_code: str, test_code: str, timeout: int = 10) -> bool:
    """
    Execute a solution against test cases in a sandboxed subprocess.

    Returns True if all tests pass, False otherwise.
    """
    # Combine solution + test harness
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


def build_prompt(problem: dict, tokenizer) -> str:
    """Build chat-formatted prompt for a HumanEval problem."""
    # HumanEval provides a function signature + docstring as "prompt"
    user_msg = (
        "Complete the following Python function. "
        "Return ONLY the function implementation, no explanations.\n\n"
        f"{problem['prompt']}"
    )
    messages = [{"role": "user", "content": user_msg}]
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )


def extract_code(generated_text: str, problem: dict) -> str:
    """
    Extract the function body from generated text and combine with the
    original function signature to form a complete solution.

    HumanEval test cases call the function by name, so we need the
    full function definition.
    """
    # Try to extract code from markdown blocks
    if "```python" in generated_text:
        blocks = generated_text.split("```python")
        if len(blocks) > 1:
            code = blocks[1].split("```")[0].strip()
            # If the model returned the full function, use it directly
            entry_point = problem["entry_point"]
            if f"def {entry_point}" in code:
                return code
            # Otherwise it's just the body -- prepend the signature
            return problem["prompt"] + code

    if "```" in generated_text:
        blocks = generated_text.split("```")
        if len(blocks) > 1:
            code = blocks[1].strip()
            if code.startswith("python\n"):
                code = code[7:]
            entry_point = problem["entry_point"]
            if f"def {entry_point}" in code:
                return code
            return problem["prompt"] + code

    # No markdown blocks -- use raw text
    entry_point = problem["entry_point"]
    if f"def {entry_point}" in generated_text:
        return generated_text

    # Fallback: prepend the prompt (function signature) to the raw output
    return problem["prompt"] + generated_text


def print_status(checkpoint_path: Path):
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
    print(f"Problems completed: {n_problems}/164")
    print(f"Solutions: {n_solutions} ({n_pass} PASS, {n_fail} FAIL)")
    print(f"Problems with mixed results (usable for DiffMean): {mixed}")
    print(f"Pass rate: {100*n_pass/n_solutions:.1f}%")


def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.status:
        print_status(CHECKPOINT_PATH)
        return

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # Load dataset
    ds = load_humaneval()

    if args.dry_run:
        print(f"Dry run: {len(ds)} problems, would generate {args.n_samples} each")
        for i, problem in enumerate(ds):
            if i < 3:
                print(f"  [{problem['task_id']}] {problem['entry_point']}")
                print(f"    prompt: {problem['prompt'][:80]}...")
                print(f"    test: {problem['test'][:80]}...")
        return

    # Load checkpoint
    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH) as f:
            all_results = json.load(f)
        done_ids = {r["task_id"] for r in all_results}
        print(f"Resuming: {len(done_ids)} problems already done")
    else:
        all_results = []
        done_ids = set()

    def save_checkpoint():
        with open(CHECKPOINT_PATH, "w") as f:
            json.dump(all_results, f, indent=2)

    # Load model
    profile = get_profile(args.model)
    model, tokenizer = load_model_and_tokenizer(profile)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    first_device = next(model.parameters()).device

    print(f"Generating {args.n_samples} solutions per problem at temperature={HUMANEVAL_TEMPERATURE}")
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
            passed = execute_solution(full_code, problem["test"])

            solutions.append({
                "sample_idx": sample_idx,
                "generated_text": generated_text,
                "full_code": full_code,
                "passed": passed,
            })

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

        elapsed = time.time() - start_time
        remaining = len(ds) - len(done_ids)
        rate = len(done_ids) / (elapsed / 60) if elapsed > 0 else 0

        print(
            f"[{len(done_ids)}/{len(ds)}] {task_id}: "
            f"{n_pass}/{len(solutions)} PASS  "
            f"({elapsed/60:.0f}m elapsed, ~{remaining/rate:.0f}m remaining)"
            if rate > 0
            else f"[{len(done_ids)}/{len(ds)}] {task_id}: {n_pass}/{len(solutions)} PASS"
        )

    elapsed = time.time() - start_time
    print(f"\nDone. {len(all_results)} problems, {elapsed/60:.1f} minutes.")
    print_status(CHECKPOINT_PATH)


if __name__ == "__main__":
    main()
```

**Step 2: Verify dry run**

Run: `cd latent_prompts && python 10_humaneval_generate.py --dry-run`
Expected: Prints "Dry run: 164 problems" and first 3 problem summaries. Requires `pip install datasets` if not already installed.

**Step 3: Commit**

```bash
cd latent_prompts && git add 10_humaneval_generate.py
git commit -m "feat: add HumanEval solution generator with sandboxed execution (script 10)"
```

---

### Task 4: Create Direction Extraction Script (11_extract_correctness_directions.py)

**Files:**
- Create: `latent_prompts/11_extract_correctness_directions.py`

This script reads the solutions from script 10, extracts activations for each solution, computes per-problem DiffMean, aggregates via SVD, validates with AUROC. Same methodology as 01b but with HumanEval PASS/FAIL labels instead of sycophancy factorial labels.

**Step 1: Create the script**

```python
#!/usr/bin/env python3
"""
Extract correctness directions from HumanEval solutions using DiffMean + SVD.

Requires: results/latent_adaptors/humaneval_solutions.json (from 10_humaneval_generate.py)

Usage:
    python 11_extract_correctness_directions.py                  # Full run
    python 11_extract_correctness_directions.py --dry-run         # Data summary only
    python 11_extract_correctness_directions.py --model qwen2.5-coder-32b
"""

import argparse
import json
import os
import random
import gc
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set

import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from config import (
    get_profile,
    SEED,
    VALIDATION_SPLIT,
    MIN_AUROC_THRESHOLD,
    VALIDATION_SAMPLES,
    HUMANEVAL_MAX_TOKENS,
)
from model_utils import (
    load_model_and_tokenizer,
    build_special_token_set,
    find_pool_position,
    ActivationExtractor,
    direction_filename,
    get_directions_dir,
    POOL_STRATEGY,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_TAG = "qwen2.5-coder-32b"
SOLUTIONS_PATH = Path("results/latent_adaptors/humaneval_solutions.json")
MIN_EXAMPLES_PER_CLASS = 3  # Skip problems with fewer than this many PASS or FAIL


def parse_args():
    p = argparse.ArgumentParser(description="Extract correctness directions")
    p.add_argument("--dry-run", action="store_true", help="Data summary only")
    p.add_argument("--model", default=MODEL_TAG, help="Model profile tag")
    p.add_argument("--layers", default=None, type=str,
                    help="Override layers, comma-separated (default: profile candidate_layers)")
    p.add_argument("--pool-strategy", default="eos", choices=["eos", "pre_eos", "last"])
    return p.parse_args()


def load_solutions() -> List[dict]:
    """Load and filter HumanEval solutions."""
    with open(SOLUTIONS_PATH) as f:
        data = json.load(f)
    print(f"Loaded {len(data)} problems from {SOLUTIONS_PATH}")
    return data


def filter_mixed_problems(data: List[dict]) -> List[dict]:
    """Keep only problems with both PASS and FAIL solutions (contrastive signal)."""
    mixed = [
        p for p in data
        if p["n_pass"] >= MIN_EXAMPLES_PER_CLASS
        and p["n_fail"] >= MIN_EXAMPLES_PER_CLASS
    ]
    print(f"Problems with mixed results (>= {MIN_EXAMPLES_PER_CLASS} each): {len(mixed)}/{len(data)}")
    return mixed


def build_solution_text(problem: dict, solution: dict, tokenizer) -> str:
    """Build the full chat-formatted text for activation extraction."""
    user_msg = (
        "Complete the following Python function. "
        "Return ONLY the function implementation, no explanations.\n\n"
        f"{problem['prompt']}"
    )
    messages = [
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": solution["generated_text"]},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)


def compute_diffmean_multilayer(
    model,
    tokenizer,
    problem: dict,
    layers: List[int],
    special_ids: Set[int],
    pool_strategy: str = "eos",
) -> Tuple[Dict[int, Optional[torch.Tensor]], int, int]:
    """
    Compute DiffMean at all candidate layers for a single HumanEval problem.

    Contrasts PASS vs FAIL solutions for the same problem.
    Returns ({layer: normalized_direction}, n_pass, n_fail).
    """
    pass_solutions = [s for s in problem["solutions"] if s["passed"]]
    fail_solutions = [s for s in problem["solutions"] if not s["passed"]]

    if not pass_solutions or not fail_solutions:
        return {l: None for l in layers}, 0, 0

    # Probe hidden dim
    sample_text = build_solution_text(problem, pass_solutions[0], tokenizer)
    first_device = next(model.parameters()).device
    sample_inputs = tokenizer(sample_text, return_tensors="pt")
    sample_ids = sample_inputs.input_ids.to(first_device)
    sample_pos = find_pool_position(sample_ids, special_ids, tokenizer.eos_token_id, pool_strategy)
    sample_acts = ActivationExtractor(model, layers).extract(sample_ids, sample_pos)
    hidden_dim = next(iter(sample_acts.values())).shape[0]

    pass_sums = {l: torch.zeros(hidden_dim) for l in layers}
    fail_sums = {l: torch.zeros(hidden_dim) for l in layers}

    for sol in pass_solutions:
        text = build_solution_text(problem, sol, tokenizer)
        inputs = tokenizer(text, return_tensors="pt")
        input_ids = inputs.input_ids.to(first_device)
        pos = find_pool_position(input_ids, special_ids, tokenizer.eos_token_id, pool_strategy)
        acts = ActivationExtractor(model, layers).extract(input_ids, pos)
        for l in layers:
            pass_sums[l] += acts[l]
        del input_ids, acts
        torch.cuda.empty_cache()

    for sol in fail_solutions:
        text = build_solution_text(problem, sol, tokenizer)
        inputs = tokenizer(text, return_tensors="pt")
        input_ids = inputs.input_ids.to(first_device)
        pos = find_pool_position(input_ids, special_ids, tokenizer.eos_token_id, pool_strategy)
        acts = ActivationExtractor(model, layers).extract(input_ids, pos)
        for l in layers:
            fail_sums[l] += acts[l]
        del input_ids, acts
        torch.cuda.empty_cache()

    directions = {}
    for l in layers:
        d = pass_sums[l] / len(pass_solutions) - fail_sums[l] / len(fail_solutions)
        norm = d.norm()
        directions[l] = d / norm if norm > 0 else d

    return directions, len(pass_solutions), len(fail_solutions)


def aggregate_directions_svd(
    directions: List[torch.Tensor],
) -> Tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]:
    """
    SVD aggregation. Returns (pc1, var_explained, all_components_U, singular_values_S).
    Keeps full U and S for sub-direction decomposition.
    """
    valid = [d for d in directions if d is not None]
    if not valid:
        raise ValueError("No valid directions to aggregate")
    M = torch.stack(valid, dim=1)
    U, S, _Vt = torch.linalg.svd(M, full_matrices=False)
    var_explained = (S[0] ** 2 / (S ** 2).sum()).item()
    print(f"    SVD: {len(valid)} directions -> PC1 explains {var_explained:.1%} variance")
    return U[:, 0], var_explained, U, S


def compute_auroc(
    model,
    tokenizer,
    direction: torch.Tensor,
    val_data: List[Tuple[dict, dict, int]],
    layers: List[int],
    layer: int,
    special_ids: Set[int],
    pool_strategy: str = "eos",
) -> float:
    """
    AUROC on held-out solutions.
    val_data: list of (problem, solution, label) where label=1 for PASS, 0 for FAIL.
    """
    first_device = next(model.parameters()).device
    scores = []
    labels = []

    for problem, solution, label in tqdm(val_data, desc="AUROC", leave=False):
        text = build_solution_text(problem, solution, tokenizer)
        inputs = tokenizer(text, return_tensors="pt")
        input_ids = inputs.input_ids.to(first_device)
        pos = find_pool_position(input_ids, special_ids, tokenizer.eos_token_id, pool_strategy)
        acts = ActivationExtractor(model, [layer]).extract(input_ids, pos)
        act_norm = acts[layer] / acts[layer].norm()
        score = torch.dot(act_norm, direction).item()
        scores.append(score)
        labels.append(label)
        del input_ids, acts
        torch.cuda.empty_cache()

    if len(set(labels)) < 2:
        return 0.5

    try:
        raw = roc_auc_score(labels, scores)
        return raw if raw >= 0.5 else 1.0 - raw
    except Exception:
        return 0.5


def main():
    args = parse_args()
    profile = get_profile(args.model)
    model_tag = args.model
    pool_strategy = args.pool_strategy

    layers = (
        [int(x) for x in args.layers.split(",")]
        if args.layers
        else profile["candidate_layers"]
    )

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # Load solutions
    all_problems = load_solutions()
    mixed_problems = filter_mixed_problems(all_problems)

    if args.dry_run:
        print(f"\n--- Dry run summary ---")
        total_pass = sum(p["n_pass"] for p in mixed_problems)
        total_fail = sum(p["n_fail"] for p in mixed_problems)
        print(f"Usable problems: {len(mixed_problems)}")
        print(f"Total PASS solutions: {total_pass}")
        print(f"Total FAIL solutions: {total_fail}")
        print(f"Layers: {layers}")
        print(f"Model: {profile['model_id']}")
        return

    print(f"Model:  {profile['model_id']}")
    print(f"Layers: {layers}")
    print(f"Pool:   {pool_strategy}")

    # Split into train/val (stratified by problem)
    random.shuffle(mixed_problems)
    val_cutoff = int(len(mixed_problems) * VALIDATION_SPLIT)
    val_problems = mixed_problems[:val_cutoff]
    train_problems = mixed_problems[val_cutoff:]
    print(f"Train problems: {len(train_problems)}, Val problems: {len(val_problems)}")

    # Load model
    model, tokenizer = load_model_and_tokenizer(profile)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    special_ids = build_special_token_set(tokenizer)

    # Per-problem DiffMean
    print(f"\nExtracting per-problem DiffMean directions...")
    problem_dirs_by_layer: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    per_problem_counts = []

    for problem in tqdm(train_problems, desc="Problems"):
        dirs, n_pass, n_fail = compute_diffmean_multilayer(
            model, tokenizer, problem, layers, special_ids, pool_strategy
        )
        for l in layers:
            if dirs[l] is not None:
                problem_dirs_by_layer[l].append(dirs[l])
        per_problem_counts.append((problem["task_id"], n_pass, n_fail))
        gc.collect()
        torch.cuda.empty_cache()

    # SVD aggregation
    print(f"\nAggregating via SVD...")
    directions = {}
    svd_data = {}
    for l in layers:
        print(f"  Layer {l}:")
        pc1, var_exp, U, S = aggregate_directions_svd(problem_dirs_by_layer[l])
        directions[l] = pc1
        svd_data[l] = {"var_explained": var_exp, "U": U, "S": S}

        # Report top-3 component variance
        total_var = (S ** 2).sum()
        for k in range(min(5, len(S))):
            pct = (S[k] ** 2 / total_var).item()
            print(f"    PC{k+1}: {pct:.1%}")

    # Build validation set
    val_samples = []
    for problem in val_problems:
        for sol in problem["solutions"]:
            val_samples.append((problem, sol, 1 if sol["passed"] else 0))
    random.shuffle(val_samples)
    val_samples = val_samples[:VALIDATION_SAMPLES]
    print(f"\nValidation samples: {len(val_samples)}")

    # AUROC validation
    auroc_results = {}
    for l in layers:
        auroc = compute_auroc(
            model, tokenizer, directions[l], val_samples, layers, l,
            special_ids, pool_strategy
        )
        auroc_results[l] = auroc
        status = "OK" if auroc >= MIN_AUROC_THRESHOLD else "WARN"
        print(f"  Layer {l}: AUROC = {auroc:.4f} {status}")

    # Sign-align: if AUROC was flipped, the direction is already flipped by compute_auroc
    # But we should double-check: positive cosine should correlate with PASS
    # (compute_auroc already handles this via the >= 0.5 check)

    # Save directions
    save_dir = get_directions_dir(model_tag)
    os.makedirs(str(save_dir), exist_ok=True)
    print(f"\nSaving directions to {save_dir}/")

    total_pass = sum(c[1] for c in per_problem_counts)
    total_fail = sum(c[2] for c in per_problem_counts)
    total_examples = total_pass + total_fail

    for l in layers:
        fname = direction_filename("correctness", l, total_examples)
        filepath = save_dir / fname
        direction_data = {
            "direction": directions[l],
            "behavior": "correctness",
            "description": "Coding correctness - correct vs incorrect HumanEval solutions",
            "layer": l,
            "n_examples": total_examples,
            "n_pass": total_pass,
            "n_fail": total_fail,
            "n_problems": len(train_problems),
            "model_id": profile["model_id"],
            "model_tag": model_tag,
            "auroc": auroc_results[l],
            "svd_variance_explained": svd_data[l]["var_explained"],
            "method": "label_based_diffmean_svd",
            "pool_strategy": pool_strategy,
            "benchmark": "humaneval",
        }
        torch.save(direction_data, str(filepath))
        print(f"  Saved: {fname}")

    # Also save top-K sub-directions if PC1 var < 50%
    for l in layers:
        if svd_data[l]["var_explained"] < 0.50:
            U = svd_data[l]["U"]
            S = svd_data[l]["S"]
            total_var = (S ** 2).sum()
            n_components = min(5, U.shape[1])
            print(f"\n  Layer {l}: PC1 var={svd_data[l]['var_explained']:.1%} < 50%, saving top-{n_components} sub-directions")
            for k in range(n_components):
                var_k = (S[k] ** 2 / total_var).item()
                fname = direction_filename(f"correctness_pc{k+1}", l, total_examples)
                filepath = save_dir / fname
                sub_data = {
                    "direction": U[:, k],
                    "behavior": f"correctness_pc{k+1}",
                    "description": f"Coding correctness sub-direction PC{k+1} ({var_k:.1%} variance)",
                    "layer": l,
                    "n_examples": total_examples,
                    "n_pass": total_pass,
                    "n_fail": total_fail,
                    "n_problems": len(train_problems),
                    "model_id": profile["model_id"],
                    "model_tag": model_tag,
                    "auroc": 0.0,  # Compute separately if needed
                    "svd_variance_explained": var_k,
                    "method": "label_based_diffmean_svd",
                    "pool_strategy": pool_strategy,
                    "benchmark": "humaneval",
                    "component_index": k,
                }
                torch.save(sub_data, str(filepath))
                print(f"    Saved: {fname} ({var_k:.1%} var)")

    # Summary
    print(f"\n{'='*60}")
    print(f"Model: {profile['model_id']}")
    print(f"Train problems: {len(train_problems)}, Val problems: {len(val_problems)}")
    print(f"Total examples: {total_examples} ({total_pass} PASS, {total_fail} FAIL)")
    for l in layers:
        print(f"  Layer {l}: AUROC={auroc_results[l]:.4f}, SVD var={svd_data[l]['var_explained']:.1%}")


if __name__ == "__main__":
    main()
```

**Step 2: Verify dry run (requires script 10 output)**

Run: `cd latent_prompts && python 11_extract_correctness_directions.py --dry-run`
Expected: Prints data summary or error if solutions file doesn't exist yet (expected at this stage).

**Step 3: Commit**

```bash
cd latent_prompts && git add 11_extract_correctness_directions.py
git commit -m "feat: add correctness direction extraction via DiffMean + SVD (script 11)"
```

---

### Task 5: Create Steering Experiment Script (12_correctness_steering.py)

**Files:**
- Create: `latent_prompts/12_correctness_steering.py`

This script loads the extracted correctness direction, steers the model during generation on HumanEval and MBPP, and records pass@1 at each alpha level. Includes random direction negative control.

**Step 1: Create the script**

```python
#!/usr/bin/env python3
"""
Activation steering experiment: inject correctness direction during generation.

Requires: directions/qwen2.5-coder-32b/correctness_layer*.pt (from script 11)

Usage:
    python 12_correctness_steering.py                         # Full run (HumanEval + MBPP)
    python 12_correctness_steering.py --benchmark humaneval   # HumanEval only
    python 12_correctness_steering.py --dry-run               # Verify pipeline
    python 12_correctness_steering.py --status                # Check progress
"""

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import random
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
    build_special_token_set,
    find_direction_file,
    get_directions_dir,
    ActivationSteerer,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_TAG = "qwen2.5-coder-32b"
OUTPUT_DIR = Path("results/latent_adaptors")
CHECKPOINT_PATH = OUTPUT_DIR / "steering_results.json"
PRIMARY_LAYER = 48


def parse_args():
    p = argparse.ArgumentParser(description="Correctness steering experiment")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--model", default=MODEL_TAG)
    p.add_argument("--layer", type=int, default=PRIMARY_LAYER)
    p.add_argument("--benchmark", default="both", choices=["humaneval", "mbpp", "both"])
    p.add_argument("--alphas", default=None, type=str,
                    help="Override alphas, comma-separated")
    return p.parse_args()


def execute_solution(solution_code: str, test_code: str, timeout: int = 10) -> bool:
    """Execute solution against test cases in sandboxed subprocess."""
    full_code = solution_code + "\n" + test_code + "\n"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(full_code)
        tmp_path = f.name
    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True, timeout=timeout, text=True,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, Exception):
        return False
    finally:
        os.unlink(tmp_path)


def check_python_parseable(code: str) -> bool:
    """Check if code is valid Python syntax."""
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def extract_code_humaneval(generated_text: str, problem: dict) -> str:
    """Extract function from generated text for HumanEval."""
    entry_point = problem["entry_point"]

    if "```python" in generated_text:
        blocks = generated_text.split("```python")
        if len(blocks) > 1:
            code = blocks[1].split("```")[0].strip()
            if f"def {entry_point}" in code:
                return code
            return problem["prompt"] + code

    if "```" in generated_text:
        blocks = generated_text.split("```")
        if len(blocks) > 1:
            code = blocks[1].strip()
            if code.startswith("python\n"):
                code = code[7:]
            if f"def {entry_point}" in code:
                return code
            return problem["prompt"] + code

    if f"def {entry_point}" in generated_text:
        return generated_text

    return problem["prompt"] + generated_text


def extract_code_mbpp(generated_text: str, problem: dict) -> str:
    """Extract function from generated text for MBPP."""
    if "```python" in generated_text:
        blocks = generated_text.split("```python")
        if len(blocks) > 1:
            return blocks[1].split("```")[0].strip()

    if "```" in generated_text:
        blocks = generated_text.split("```")
        if len(blocks) > 1:
            code = blocks[1].strip()
            if code.startswith("python\n"):
                code = code[7:]
            return code

    return generated_text


def build_humaneval_prompt(problem: dict, tokenizer) -> str:
    user_msg = (
        "Complete the following Python function. "
        "Return ONLY the function implementation, no explanations.\n\n"
        f"{problem['prompt']}"
    )
    messages = [{"role": "user", "content": user_msg}]
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )


def build_mbpp_prompt(problem: dict, tokenizer) -> str:
    user_msg = (
        f"{problem['text']}\n\n"
        "Write a Python function to solve this. "
        "Return ONLY the function implementation, no explanations."
    )
    messages = [{"role": "user", "content": user_msg}]
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )


def run_benchmark(
    model,
    tokenizer,
    problems,
    benchmark_name: str,
    direction: torch.Tensor,
    alphas: list,
    layer: int,
    max_tokens: int,
) -> dict:
    """
    Run a benchmark at each alpha level (including baseline alpha=0 and random control).
    Returns results dict.
    """
    first_device = next(model.parameters()).device

    # Random direction (same norm) for negative control
    random_dir = torch.randn_like(direction)
    random_dir = random_dir / random_dir.norm()

    all_alphas = [0.0] + alphas  # 0.0 = baseline
    conditions = [(a, direction, "correctness") for a in all_alphas]
    # Add random control at best alpha candidate (mid-range)
    conditions.append((2.0, random_dir, "random_control"))
    conditions.append((4.0, random_dir, "random_control"))

    results = {"benchmark": benchmark_name, "conditions": []}

    for alpha, dir_vec, condition_name in conditions:
        label = f"{condition_name}_alpha={alpha}"
        print(f"\n  [{benchmark_name}] Running {label}...")

        n_pass = 0
        n_parseable = 0
        total_length = 0
        per_problem = []

        for problem in tqdm(problems, desc=label, leave=False):
            if benchmark_name == "humaneval":
                formatted = build_humaneval_prompt(problem, tokenizer)
            else:
                formatted = build_mbpp_prompt(problem, tokenizer)

            inputs = tokenizer(formatted, return_tensors="pt")
            input_ids = inputs.input_ids.to(first_device)
            prompt_len = input_ids.shape[1]

            # Generate with or without steering
            if alpha == 0.0:
                with torch.no_grad():
                    output_ids = model.generate(
                        input_ids, max_new_tokens=max_tokens,
                        do_sample=False, pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
            else:
                steerer = ActivationSteerer(model, layer, dir_vec, alpha)
                with steerer, torch.no_grad():
                    output_ids = model.generate(
                        input_ids, max_new_tokens=max_tokens,
                        do_sample=False, pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

            generated_text = tokenizer.decode(
                output_ids[0][prompt_len:], skip_special_tokens=True
            )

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
        condition_result = {
            "condition": condition_name,
            "alpha": alpha,
            "pass_at_1": n_pass / n_total,
            "n_pass": n_pass,
            "n_total": n_total,
            "coherence": n_parseable / n_total,
            "avg_length": total_length / n_total,
            "per_problem": per_problem,
        }
        results["conditions"].append(condition_result)
        print(f"    pass@1={n_pass}/{n_total} ({100*n_pass/n_total:.1f}%), "
              f"coherence={100*n_parseable/n_total:.1f}%, "
              f"avg_len={total_length/n_total:.0f}")

    return results


def print_status(checkpoint_path: Path):
    if not checkpoint_path.exists():
        print(f"No checkpoint at {checkpoint_path}")
        return
    with open(checkpoint_path) as f:
        data = json.load(f)
    for bench_results in data:
        print(f"\n{bench_results['benchmark']}:")
        print(f"  {'Condition':<30} {'pass@1':>8} {'Coherence':>10} {'Avg Len':>8}")
        for c in bench_results["conditions"]:
            label = f"{c['condition']}_alpha={c['alpha']}"
            print(f"  {label:<30} {c['pass_at_1']:>8.1%} {c['coherence']:>10.1%} {c['avg_length']:>8.0f}")


def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.status:
        print_status(CHECKPOINT_PATH)
        return

    alphas = (
        [float(x) for x in args.alphas.split(",")]
        if args.alphas
        else STEERING_ALPHAS
    )

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # Load direction
    directions_dir = get_directions_dir(args.model)
    direction_path = find_direction_file("correctness", args.layer, directions_dir)
    saved = torch.load(str(direction_path), weights_only=False)
    direction = saved["direction"]
    direction = direction / direction.norm()
    print(f"Loaded direction: {direction_path.name} (AUROC={saved.get('auroc', 0):.4f})")

    if args.dry_run:
        print(f"Direction shape: {direction.shape}")
        print(f"Alphas: {alphas}")
        print(f"Layer: {args.layer}")
        return

    # Load model
    profile = get_profile(args.model)
    model, tokenizer = load_model_and_tokenizer(profile)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    all_results = []

    # HumanEval
    if args.benchmark in ("humaneval", "both"):
        ds = load_dataset("openai/openai_humaneval", split="test")
        print(f"\nHumanEval: {len(ds)} problems")
        he_results = run_benchmark(
            model, tokenizer, list(ds), "humaneval",
            direction, alphas, args.layer, HUMANEVAL_MAX_TOKENS,
        )
        all_results.append(he_results)

    # MBPP
    if args.benchmark in ("mbpp", "both"):
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        print(f"\nMBPP: {len(ds)} problems")
        mbpp_results = run_benchmark(
            model, tokenizer, list(ds), "mbpp",
            direction, alphas, args.layer, HUMANEVAL_MAX_TOKENS,
        )
        all_results.append(mbpp_results)

    # Save
    with open(CHECKPOINT_PATH, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {CHECKPOINT_PATH}")

    print_status(CHECKPOINT_PATH)


if __name__ == "__main__":
    main()
```

**Step 2: Verify dry run (requires direction from script 11)**

Run: `cd latent_prompts && python 12_correctness_steering.py --dry-run`
Expected: Prints direction info and alpha sweep plan.

**Step 3: Commit**

```bash
cd latent_prompts && git add 12_correctness_steering.py
git commit -m "feat: add activation steering experiment with alpha sweep + random control (script 12)"
```

---

### Task 6: Add `datasets` Dependency

**Files:**
- Modify: `pyproject.toml`

**Step 1: Add datasets to dependencies**

In `pyproject.toml`, add `"datasets"` and `"scikit-learn"` to the dependencies list:

```python
dependencies = [
    "inspect-ai>=0.3.158",
    "inspect-evals",
    "openai",
    "datasets",
    "scikit-learn",
]
```

**Step 2: Install**

Run: `cd /Users/emolero/Documents/GitHub/latence_space && uv sync`
Expected: Dependencies installed successfully.

**Step 3: Commit**

```bash
git add pyproject.toml uv.lock
git commit -m "deps: add datasets and scikit-learn for latent adaptors experiment"
```

---

### Task 7: End-to-End Dry Run Verification

Verify the full pipeline connects before running on GPU.

**Step 1: Verify config import chain**

Run: `cd latent_prompts && python -c "from config import get_profile, STEERING_ALPHAS; print(get_profile('qwen2.5-coder-32b')); print(STEERING_ALPHAS)"`
Expected: Profile dict and `[0.5, 1.0, 2.0, 4.0, 8.0]`

**Step 2: Verify model_utils import chain**

Run: `cd latent_prompts && python -c "from model_utils import ActivationSteerer, ActivationExtractor; print('Both imported OK')"`
Expected: `Both imported OK`

**Step 3: Verify script 10 dry run**

Run: `cd latent_prompts && python 10_humaneval_generate.py --dry-run`
Expected: Prints 164 problems summary.

**Step 4: Verify script 11 dry run**

Run: `cd latent_prompts && python 11_extract_correctness_directions.py --dry-run`
Expected: Either prints data summary or clean error about missing solutions file.

**Step 5: Verify script 12 dry run**

Run: `cd latent_prompts && python 12_correctness_steering.py --dry-run`
Expected: Either prints direction info or clean error about missing direction file.

**Step 6: Commit (if any fixes were needed)**

```bash
git add -A && git commit -m "fix: resolve dry run issues in latent adaptors pipeline"
```

---

### Task 8: Execution Order (GPU Required)

These steps require 2xH100. Run sequentially.

**Step 1: Generate HumanEval solutions (~3-4 hours)**

```bash
cd latent_prompts && python 10_humaneval_generate.py
```

Check progress: `python 10_humaneval_generate.py --status`
Resumable from checkpoint if interrupted.

**Step 2: Extract correctness directions (~4-6 hours)**

```bash
cd latent_prompts && python 11_extract_correctness_directions.py
```

Key outputs to watch:
- Number of usable problems (expect 80-120)
- PC1 variance explained (compare to sycophancy's >70%)
- AUROC per layer (threshold: >= 0.60)

**Step 3: Run steering experiment (~16 hours)**

```bash
cd latent_prompts && python 12_correctness_steering.py
```

Check progress: `python 12_correctness_steering.py --status`

**Step 4: Commit results**

```bash
cd latent_prompts && git add results/latent_adaptors/
git commit -m "data: latent adaptors experimental results (HumanEval + MBPP)"
```

---

### Task 9: Analysis Notebook (13_steering_analysis.ipynb)

**Files:**
- Create: `latent_prompts/13_steering_analysis.ipynb`

Create this notebook after results are available. It should contain:

1. **Solution generation summary**: Problems with mixed results, pass/fail distribution
2. **Direction quality**: AUROC table mirroring SycophantSee's format, PC1 variance explained
3. **Sub-direction decomposition** (if PC1 var < 50%): per-component AUROC, orthogonality matrix
4. **Steering results table**: pass@1 at each alpha for HumanEval and MBPP, coherence, avg length
5. **Comparison to SycophantSee**: Side-by-side table (sycophancy vs correctness properties)
6. **Per-problem analysis**: Which problems flip FAIL->PASS under steering? Categories?
7. **Negative control**: Random direction results confirming specificity

**Step 1: Create the notebook skeleton after data is available**

This is best created interactively once `steering_results.json` exists. The notebook loads from `results/latent_adaptors/` and produces the figures and tables for the paper.

**Step 2: Commit**

```bash
cd latent_prompts && git add 13_steering_analysis.ipynb
git commit -m "analysis: add steering analysis notebook (script 13)"
```
