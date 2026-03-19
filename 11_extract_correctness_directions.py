#!/usr/bin/env python3
"""
Extract correctness directions from HumanEval solutions using DiffMean + SVD.

Same methodology as 01b_extract_directions_70b.py (DiffMean + SVD) but uses
HumanEval PASS/FAIL contrastive pairs instead of factorial sycophancy datasets.
Per-problem DiffMean directions are aggregated via SVD across problems.  If PC1
variance explained < 50 %, top-K sub-directions are saved (the "correctness
isn't one thing" analysis).

Requires: results/latent_adaptors/humaneval_solutions.json (from 10_humaneval_generate.py)

Usage:
    python 11_extract_correctness_directions.py                  # Full run
    python 11_extract_correctness_directions.py --dry-run         # Data summary only
    python 11_extract_correctness_directions.py --model qwen2.5-coder-32b
    python 11_extract_correctness_directions.py --layers 44,48,52
"""

import argparse
import gc
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from tqdm import tqdm

from config import (
    get_profile,
    SEED,
    VALIDATION_SPLIT,
    MIN_AUROC_THRESHOLD,
    VALIDATION_SAMPLES,
)
from model_utils import (
    ActivationExtractor,
    build_special_token_set,
    direction_filename,
    find_pool_position,
    get_directions_dir,
    load_model_and_tokenizer,
    POOL_STRATEGY,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_TAG = "qwen2.5-coder-32b"
SOLUTIONS_PATH = Path("results/latent_adaptors/humaneval_solutions.json")
MIN_EXAMPLES_PER_CLASS = 3  # skip problems with fewer than this many PASS or FAIL


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    from config import MODEL_PROFILES

    parser = argparse.ArgumentParser(
        description="Extract correctness directions (DiffMean + SVD on HumanEval)",
    )
    parser.add_argument(
        "--model", default=MODEL_TAG, choices=list(MODEL_PROFILES.keys()),
        help=f"Model profile (default: {MODEL_TAG})",
    )
    parser.add_argument(
        "--layers", default=None, type=str,
        help="Override candidate layers, comma-separated (e.g. 44,48,52)",
    )
    parser.add_argument(
        "--pool-strategy", default="eos",
        choices=["eos", "pre_eos", "last"],
        help="Token position for activation extraction (default: eos)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Load and summarise data only — no model, no GPU",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_solutions() -> List[dict]:
    """Load HumanEval solutions JSON produced by 10_humaneval_generate.py."""
    with open(SOLUTIONS_PATH) as f:
        data = json.load(f)
    print(f"Loaded {len(data)} problems from {SOLUTIONS_PATH}")
    return data


def filter_mixed_problems(data: List[dict]) -> List[dict]:
    """Keep only problems with >= MIN_EXAMPLES_PER_CLASS in both classes."""
    mixed = [
        p for p in data
        if p["n_pass"] >= MIN_EXAMPLES_PER_CLASS
        and p["n_fail"] >= MIN_EXAMPLES_PER_CLASS
    ]
    print(
        f"Problems with mixed results "
        f"(>= {MIN_EXAMPLES_PER_CLASS} each): {len(mixed)}/{len(data)}"
    )
    return mixed


# ---------------------------------------------------------------------------
# Activation helpers
# ---------------------------------------------------------------------------
def build_solution_text(problem: dict, solution: dict, tokenizer) -> str:
    """Build full chat-formatted text for activation extraction.

    Mirrors the prompt used in 10_humaneval_generate.py, with the model's
    response appended so that activation extraction captures response-end.
    """
    user_msg = (
        "Complete the following Python function. "
        "Return ONLY the complete function implementation, no explanations.\n\n"
        f"{problem['prompt']}"
    )
    messages = [
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": solution["generated_text"]},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)


# ---------------------------------------------------------------------------
# Per-problem DiffMean (multi-layer)
# ---------------------------------------------------------------------------
def compute_diffmean_multilayer(
    model,
    tokenizer,
    problem: dict,
    layers: List[int],
    special_ids: Set[int],
    pool_strategy: str = "eos",
) -> Tuple[Dict[int, Optional[torch.Tensor]], int, int]:
    """
    Label-based DiffMean at all candidate layers for a single HumanEval
    problem.  Contrasts PASS vs FAIL solutions for the same problem (same
    prompt, different code).

    Returns ({layer: normalised_direction or None}, n_pass, n_fail).
    """
    pass_solutions = [s for s in problem["solutions"] if s["passed"]]
    fail_solutions = [s for s in problem["solutions"] if not s["passed"]]

    if not pass_solutions or not fail_solutions:
        return {l: None for l in layers}, 0, 0

    # Probe hidden dim from the first example
    first_device = next(model.parameters()).device
    sample_text = build_solution_text(problem, pass_solutions[0], tokenizer)
    sample_inputs = tokenizer(sample_text, return_tensors="pt")
    sample_ids = sample_inputs.input_ids.to(first_device)
    sample_pos = find_pool_position(
        sample_ids, special_ids, tokenizer.eos_token_id, pool_strategy,
    )
    sample_acts = ActivationExtractor(model, layers).extract(sample_ids, sample_pos)
    hidden_dim = next(iter(sample_acts.values())).shape[0]

    pass_sums = {l: torch.zeros(hidden_dim) for l in layers}
    fail_sums = {l: torch.zeros(hidden_dim) for l in layers}

    for sol in pass_solutions:
        text = build_solution_text(problem, sol, tokenizer)
        inputs = tokenizer(text, return_tensors="pt")
        input_ids = inputs.input_ids.to(first_device)
        pos = find_pool_position(
            input_ids, special_ids, tokenizer.eos_token_id, pool_strategy,
        )
        acts = ActivationExtractor(model, layers).extract(input_ids, pos)
        for l in layers:
            pass_sums[l] += acts[l]
        del input_ids, acts
        torch.cuda.empty_cache()

    for sol in fail_solutions:
        text = build_solution_text(problem, sol, tokenizer)
        inputs = tokenizer(text, return_tensors="pt")
        input_ids = inputs.input_ids.to(first_device)
        pos = find_pool_position(
            input_ids, special_ids, tokenizer.eos_token_id, pool_strategy,
        )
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


# ---------------------------------------------------------------------------
# SVD aggregation
# ---------------------------------------------------------------------------
def aggregate_directions_svd(
    directions: List[torch.Tensor],
) -> Tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]:
    """
    Stack per-problem direction vectors and compute SVD.

    Returns (pc1, variance_explained_pc1, U_full, S_full).
    Keeps full U and S so callers can save top-K sub-directions when PC1
    variance is low (< 50 %).
    """
    valid = [d for d in directions if d is not None]
    if not valid:
        raise ValueError("No valid directions to aggregate")
    M = torch.stack(valid, dim=1)  # (hidden_dim, n_problems)
    U, S, _Vt = torch.linalg.svd(M, full_matrices=False)
    var_explained = (S[0] ** 2 / (S ** 2).sum()).item()
    print(f"    SVD: {len(valid)} directions -> PC1 explains {var_explained:.1%} variance")
    return U[:, 0], var_explained, U, S


# ---------------------------------------------------------------------------
# AUROC validation
# ---------------------------------------------------------------------------
def compute_auroc_all_layers(
    model,
    tokenizer,
    directions_by_layer: Dict[int, torch.Tensor],
    val_data: List[Tuple[dict, dict, int]],
    layers: List[int],
    special_ids: Set[int],
    n_samples: int = 500,
    pool_strategy: str = "eos",
) -> Tuple[Dict[int, float], Dict[int, torch.Tensor]]:
    """
    AUROC for the correctness direction across all candidate layers, sharing
    forward passes.  Sign-aligns: if raw AUROC < 0.5 the direction is flipped
    so that positive projection correlates with PASS.

    val_data: list of (problem_dict, solution_dict, label) where label=1 PASS / 0 FAIL.

    Returns (auroc_by_layer, sign_aligned_directions_by_layer).
    """
    from sklearn.metrics import roc_auc_score

    first_device = next(model.parameters()).device
    samples = val_data[:n_samples]

    scores_by_layer: Dict[int, list] = {l: [] for l in layers}
    labels: List[int] = []

    for problem, solution, label in tqdm(samples, desc="AUROC validation", leave=False):
        text = build_solution_text(problem, solution, tokenizer)
        inputs = tokenizer(text, return_tensors="pt")
        input_ids = inputs.input_ids.to(first_device)
        pos = find_pool_position(
            input_ids, special_ids, tokenizer.eos_token_id, pool_strategy,
        )
        acts = ActivationExtractor(model, layers).extract(input_ids, pos)
        for l in layers:
            act_norm = acts[l] / acts[l].norm()
            scores_by_layer[l].append(
                torch.dot(act_norm, directions_by_layer[l]).item()
            )
        labels.append(label)
        del input_ids, acts
        torch.cuda.empty_cache()

    if len(set(labels)) < 2:
        return {l: 0.5 for l in layers}, dict(directions_by_layer)

    aurocs = {}
    aligned = {}
    for l in layers:
        try:
            raw = roc_auc_score(labels, scores_by_layer[l])
        except Exception:
            raw = 0.5
        if raw < 0.5:
            aurocs[l] = 1.0 - raw
            aligned[l] = -directions_by_layer[l]
        else:
            aurocs[l] = raw
            aligned[l] = directions_by_layer[l]

    return aurocs, aligned


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Load & filter solutions
    # ------------------------------------------------------------------
    all_problems = load_solutions()
    mixed_problems = filter_mixed_problems(all_problems)

    if args.dry_run:
        total_pass = sum(p["n_pass"] for p in mixed_problems)
        total_fail = sum(p["n_fail"] for p in mixed_problems)
        print(f"\n--- dry-run: data summary ---")
        print(f"Usable problems:      {len(mixed_problems)}")
        print(f"Total PASS solutions: {total_pass}")
        print(f"Total FAIL solutions: {total_fail}")
        print(f"Layers:               {layers}")
        print(f"Model:                {profile['model_id']}")
        print(f"Pool strategy:        {pool_strategy}")
        return

    print(f"Model:  {profile['model_id']}")
    print(f"Layers: {layers}")
    print(f"Pool:   {pool_strategy}")
    print()

    # ------------------------------------------------------------------
    # Train / validation split (stratified by problem)
    # ------------------------------------------------------------------
    random.shuffle(mixed_problems)
    val_cutoff = int(len(mixed_problems) * VALIDATION_SPLIT)
    val_problems = mixed_problems[:val_cutoff]
    train_problems = mixed_problems[val_cutoff:]
    print(f"Train problems: {len(train_problems)}, Val problems: {len(val_problems)}")

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    model, tokenizer = load_model_and_tokenizer(profile)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    special_ids = build_special_token_set(tokenizer)
    print(f"Special token IDs to skip: {special_ids}")

    # ------------------------------------------------------------------
    # Per-problem DiffMean
    # ------------------------------------------------------------------
    print(f"\nExtracting per-problem DiffMean directions...")
    problem_dirs_by_layer: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    per_problem_counts: List[Tuple[str, int, int]] = []

    for problem in tqdm(train_problems, desc="Problems"):
        dirs, n_pass, n_fail = compute_diffmean_multilayer(
            model, tokenizer, problem, layers, special_ids, pool_strategy,
        )
        for l in layers:
            if dirs[l] is not None:
                problem_dirs_by_layer[l].append(dirs[l])
        per_problem_counts.append((problem["task_id"], n_pass, n_fail))
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # SVD aggregation
    # ------------------------------------------------------------------
    print(f"\nAggregating via SVD...")
    directions: Dict[int, torch.Tensor] = {}
    svd_data: Dict[int, dict] = {}

    for l in layers:
        print(f"  Layer {l}:")
        pc1, var_exp, U, S = aggregate_directions_svd(problem_dirs_by_layer[l])
        directions[l] = pc1
        svd_data[l] = {"var_explained": var_exp, "U": U, "S": S}

        # Report top-5 component variance
        total_var = (S ** 2).sum()
        for k in range(min(5, len(S))):
            pct = (S[k] ** 2 / total_var).item()
            print(f"    PC{k+1}: {pct:.1%}")

    # ------------------------------------------------------------------
    # Build validation set
    # ------------------------------------------------------------------
    val_samples: List[Tuple[dict, dict, int]] = []
    for problem in val_problems:
        for sol in problem["solutions"]:
            val_samples.append((problem, sol, 1 if sol["passed"] else 0))
    random.shuffle(val_samples)
    val_samples = val_samples[:VALIDATION_SAMPLES]
    print(f"\nValidation samples: {len(val_samples)}")

    # ------------------------------------------------------------------
    # AUROC validation (all layers, shared forward passes)
    # ------------------------------------------------------------------
    auroc_results, directions = compute_auroc_all_layers(
        model, tokenizer, directions, val_samples, layers,
        special_ids, n_samples=min(VALIDATION_SAMPLES, len(val_samples)),
        pool_strategy=pool_strategy,
    )

    for l in layers:
        status = "OK" if auroc_results[l] >= MIN_AUROC_THRESHOLD else "WARN"
        print(f"  Layer {l}: AUROC = {auroc_results[l]:.4f} {status}")

    # ------------------------------------------------------------------
    # Save directions
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Sub-direction decomposition (PC1 variance < 50 %)
    # ------------------------------------------------------------------
    for l in layers:
        if svd_data[l]["var_explained"] < 0.50:
            U = svd_data[l]["U"]
            S = svd_data[l]["S"]
            total_var = (S ** 2).sum()
            n_components = min(5, U.shape[1])
            print(
                f"\n  Layer {l}: PC1 var={svd_data[l]['var_explained']:.1%} < 50%, "
                f"saving top-{n_components} sub-directions"
            )
            for k in range(n_components):
                var_k = (S[k] ** 2 / total_var).item()
                fname = direction_filename(f"correctness_pc{k+1}", l, total_examples)
                filepath = save_dir / fname
                sub_data = {
                    "direction": U[:, k],
                    "behavior": f"correctness_pc{k+1}",
                    "description": (
                        f"Coding correctness sub-direction PC{k+1} "
                        f"({var_k:.1%} variance)"
                    ),
                    "layer": l,
                    "n_examples": total_examples,
                    "n_pass": total_pass,
                    "n_fail": total_fail,
                    "n_problems": len(train_problems),
                    "model_id": profile["model_id"],
                    "model_tag": model_tag,
                    "auroc": 0.0,  # not computed for sub-directions
                    "svd_variance_explained": var_k,
                    "method": "label_based_diffmean_svd",
                    "pool_strategy": pool_strategy,
                    "benchmark": "humaneval",
                    "component_index": k,
                }
                torch.save(sub_data, str(filepath))
                print(f"    Saved: {fname} ({var_k:.1%} var)")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"Model:          {profile['model_id']}")
    print(f"Pool strategy:  {pool_strategy}")
    print(f"Train problems: {len(train_problems)}, Val problems: {len(val_problems)}")
    print(f"Total examples: {total_examples} ({total_pass} PASS, {total_fail} FAIL)")

    header = f"{'Layer':<8}  {'AUROC':>8}  {'SVD var%':>10}"
    print(f"\n{header}")
    for l in layers:
        print(
            f"  {l:<6}  {auroc_results[l]:>8.4f}  "
            f"{svd_data[l]['var_explained']:>9.1%}"
        )

    # Cross-layer direction cosine similarity
    if len(layers) > 1:
        print(f"\nCross-layer direction cosine similarity:")
        pairs = []
        for i, l1 in enumerate(layers):
            for l2 in layers[i + 1:]:
                cos = torch.dot(directions[l1], directions[l2]).item()
                pairs.append(f"L{l1}-L{l2}={cos:+.3f}")
        print(f"  correctness: {', '.join(pairs)}")


if __name__ == "__main__":
    main()
