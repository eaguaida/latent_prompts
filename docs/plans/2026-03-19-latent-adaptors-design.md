# Latent Adaptors: From Behavioral Probing to Capability Steering

**Date**: 2026-03-19
**Parent paper**: SycophantSee
**Status**: Design

This extension tests whether the DiffMean + SVD technique that disentangles sycophancy subtypes generalizes to coding capability. We extract "correctness disposition" directions from Qwen2.5-Coder-32B-Instruct on HumanEval, validate with AUROC, steer the same model, and test generalization on MBPP.

---

## 1. Motivation

SycophantSee demonstrates that contrastive direction extraction (DiffMean + SVD) can identify separable behavioral subtypes in activation space, with predictive power for downstream outcomes (GA and SyPr predict sycophancy with AUROC 0.81/0.78; SyA does not). The technique relies on the linear representation hypothesis: high-level concepts are encoded as linear directions in the residual stream.

If this holds for coding correctness -- not just behavioral dispositions -- then the same technique becomes a general-purpose tool for latent space engineering. This extension answers: **can we extract directions that predict and causally influence whether a model produces correct code?**

---

## 2. Experimental Setup

### 2.1 Model

**Qwen2.5-Coder-32B-Instruct**

| Parameter | Value |
|-----------|-------|
| Hidden dimension | 5,120 |
| Layers | 64 |
| Attention heads | 40 |
| KV heads | 8 |
| Device map | `auto` (2xH100) |

Model profile to add to `config.py`:

```python
MODEL_PROFILES["qwen2.5-coder-32b"] = {
    "model_id": "Qwen/Qwen2.5-Coder-32B-Instruct",
    "n_layers": 64,
    "hidden_dim": 5120,
    "extraction_layer": 48,          # 75% of 64
    "candidate_layers": [44, 48, 52],  # 69-81% depth
    "device_map": "auto",
}
```

### 2.2 Benchmarks

| Benchmark | Problems | Role |
|-----------|----------|------|
| **HumanEval** | 164 | Direction extraction, validation, in-distribution steering test |
| **MBPP** | 500 | Out-of-distribution generalization test for steering |

### 2.3 Contrastive Pair Construction

**Protocol:**

1. Run Qwen2.5-Coder-32B on all 164 HumanEval problems
2. Generate N=20 solutions per problem with `temperature=0.8` (~3,280 total solutions)
3. Execute each solution against HumanEval test cases, label PASS/FAIL
4. For each problem, construct contrastive pairs: PASS activations vs FAIL activations
5. Exclude problems where the model always passes or always fails (no contrastive signal)

**Why per-problem pairing:** Controls for problem-specific content, isolating the "correctness disposition" signal. This mirrors SycophantSee's factorial design where topic is controlled and only the behavioral label varies.

**Expected yield:** At temperature=0.8, Qwen2.5-Coder-32B should produce a mix of PASS/FAIL for ~80-120 of the 164 problems. Problems with only one outcome are excluded. This gives ~1,600-2,400 usable activation pairs.

**Activation extraction:** Hook-based `ActivationExtractor` at candidate layers [44, 48, 52]. Pool at EOS token (matching SycophantSee 70B methodology).

---

## 3. Direction Extraction

### 3.1 Method: DiffMean + SVD (identical to SycophantSee)

For each usable HumanEval problem and each candidate layer:

```
direction_problem = normalize(mean(activations_PASS) - mean(activations_FAIL))
```

Aggregate per-problem directions via SVD:

```python
M = torch.stack(per_problem_directions, dim=1)  # (5120 x n_problems)
U, S, Vt = torch.linalg.svd(M, full_matrices=False)
pc1 = U[:, 0]  # First principal component
var_explained = (S[0]**2 / (S**2).sum())
```

### 3.2 Sub-Direction Decomposition

If PC1 variance explained is below 50%, retain the top-K principal components (analogous to how sycophancy decomposes into SyA, GA, SyPr). Report:

- Per-component AUROC on held-out solutions
- Pairwise orthogonality between components
- Interpretability: which HumanEval problem categories load most heavily on each component (string manipulation, algorithms, math, etc.)

This is the "correctness isn't one thing" analysis -- the direct parallel to SycophantSee's central finding.

### 3.3 Direction File Format

Same `.pt` format as SycophantSee directions:

```python
{
    "direction": torch.Tensor,        # (5120,) normalized
    "behavior": "correctness",        # or "correctness_pc1", "correctness_pc2"
    "layer": int,
    "n_examples": int,
    "n_pass": int,
    "n_fail": int,
    "n_problems": int,                # How many HumanEval problems contributed
    "model_id": "Qwen/Qwen2.5-Coder-32B-Instruct",
    "auroc": float,
    "svd_variance_explained": float,
    "method": "label_based_diffmean_svd",
    "pool_strategy": "eos",
    "benchmark": "humaneval",
}
```

---

## 4. Validation

### 4.1 Direction Quality (AUROC)

20% held-out solutions (stratified by problem). For each direction and layer:

- Compute cosine similarity between held-out activation and direction
- AUROC predicting PASS vs FAIL
- **Threshold**: >= 0.60 to proceed to steering. Below 0.60 indicates the signal is too weak.

### 4.2 Variance Explained

Report PC1 variance explained. Compare to SycophantSee's sycophancy directions (typically >70%). If coding correctness shows lower variance explained, this itself is a finding about the structural difference between behavioral traits and capabilities in activation space.

### 4.3 Orthogonality (if multiple components)

If retaining top-K components: pairwise cosine similarity matrix. Check whether sub-directions correspond to interpretable coding sub-skills.

### 4.4 Prompt-End vs Response-End (Dual-Point)

Mirror the SycophantSee dual-point methodology:

- **Prompt-end**: Activation at EOS of the prompt (before generation). Does the model's internal state before writing code predict whether the solution will be correct?
- **Response-end**: Activation at the end of the generated solution. Descriptive confirmation.
- **Shift**: Response-end minus prompt-end. How does generation change the signal?

This directly parallels the SyA finding: SyA had high response-end AUROC but chance-level prompt-end AUROC (descriptive but not predictive). Does the same dissociation appear for coding correctness?

---

## 5. Steering Experiment

### 5.1 Within-Model Activation Steering

The causal test. During generation, add a scaled direction vector to the residual stream at the target layer.

**Implementation:** Modify `ActivationExtractor`'s hook mechanism to ADD rather than READ:

```python
def _make_steering_hook(self, layer_idx, direction, alpha):
    def hook(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden[:, :, :] += alpha * direction.to(hidden.device, hidden.dtype)
        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden
    return hook
```

**Protocol:**

1. **Baseline**: Qwen2.5-Coder-32B pass@1 on HumanEval (greedy, `temperature=0`)
2. **Steered**: Same model with direction injection at layer 48
3. **Alpha sweep**: [0.5, 1.0, 2.0, 4.0, 8.0]
4. **Metrics per alpha**:
   - pass@1 on HumanEval (in-distribution)
   - pass@1 on MBPP (out-of-distribution generalization)
   - Coherence: percentage of solutions that parse as valid Python
   - Average solution length (detect degeneration)

### 5.2 Negative Control

Steer with a **random direction** (same norm as the correctness direction) to verify improvements aren't from generic activation perturbation. Report pass@1 at the same alpha values.

### 5.3 Expected Results Table

| Condition | HumanEval pass@1 | MBPP pass@1 | Coherence |
|-----------|-------------------|-------------|-----------|
| Baseline (no steering) | ~85% | ~75% | ~99% |
| Correctness direction (alpha=best) | ? | ? | ? |
| Random direction (alpha=best) | ~85% | ~75% | ? |

**Success criterion**: Any alpha where steered pass@1 exceeds baseline by >= 1% on HumanEval AND shows positive transfer on MBPP, while maintaining coherence >= 95%.

---

## 6. Analysis Plan

### 6.1 Comparison to SycophantSee

Direct comparison table:

| Property | Sycophancy (SyA/GA/SyPr) | Coding Correctness |
|----------|--------------------------|-------------------|
| Validation AUROC | 0.76-0.95 | ? |
| Prediction AUROC (prompt-end) | 0.45-0.81 | ? |
| PC1 variance explained | >70% | ? |
| Number of sub-directions | 3 (SyA, GA, SyPr) | ? |
| Descriptive vs predictive gap | Yes (SyA) | ? |
| Steering effect | N/A (not attempted) | ? |

### 6.2 Per-Problem Analysis

For each HumanEval problem:
- Prompt-end cosine with correctness direction
- Whether the greedy (baseline) solution passes
- Whether the steered solution passes
- Categorize: which problems flip from FAIL to PASS under steering? What do they have in common?

### 6.3 What We Report Regardless of Outcome

- **AUROC high + steering works**: The technique generalizes from behavioral probing to capability steering. Latent Adaptors are viable.
- **AUROC high + steering fails**: The direction is descriptive but not causal for capabilities. Parallels the SyA dissociation -- the model detects the "reasoning opportunity" but steering it doesn't determine the outcome.
- **AUROC low**: Coding correctness doesn't decompose into clean linear directions. This is a finding about the structural difference between behavioral traits and capabilities in latent space.

All three outcomes strengthen the SycophantSee paper by contextualizing when DiffMean + SVD works and when it doesn't.

---

## 7. Infrastructure Reuse

### Directly reusable from SycophantSee

| Component | Source | Adaptation needed |
|-----------|--------|-------------------|
| `ActivationExtractor` | `model_utils.py` | None -- works with any HF model |
| `find_pool_position` | `model_utils.py` | None |
| `build_special_token_set` | `model_utils.py` | None |
| `load_model_and_tokenizer` | `model_utils.py` | None |
| Direction file format | `model_utils.py` | Add `benchmark` field |
| AUROC validation | `01b_extract_directions_70b.py` | Replace sycophancy labels with PASS/FAIL |
| SVD aggregation | `01b_extract_directions_70b.py` | Per-problem instead of per-dataset |
| Checkpoint/resume pattern | `09b_fragility_at_scale.py` | Adapt for HumanEval runs |

### New components needed

| Component | Description |
|-----------|-------------|
| `10_humaneval_generate.py` | Generate N=20 solutions per problem, execute tests, save PASS/FAIL labels |
| `11_extract_correctness_directions.py` | DiffMean + SVD on HumanEval contrastive pairs |
| `12_correctness_steering.py` | Activation steering during generation, alpha sweep |
| `13_steering_analysis.ipynb` | AUROC tables, comparison to sycophancy, per-problem analysis |
| HumanEval execution harness | Sandboxed code execution for test case evaluation |

### Qwen model profile

Add to `config.py:MODEL_PROFILES`.

---

## 8. Hardware & Runtime Estimates

All estimates assume 2xH100 (same as SycophantSee 70B experiments).

| Step | Estimate |
|------|----------|
| Generate 3,280 solutions (164 problems x 20) | ~3-4 hours |
| Execute solutions against test cases | ~10 minutes (CPU) |
| Extract activations for ~2,400 solutions at 3 layers | ~4-6 hours |
| AUROC validation | ~30 minutes |
| Steering sweep (5 alphas x 164 problems) | ~4 hours |
| MBPP steering (5 alphas x 500 problems) | ~12 hours |
| **Total** | **~24-27 hours GPU time** |

---

## 9. Key Risks

| Risk | Mitigation |
|------|------------|
| Model always passes HumanEval (no FAIL examples) | Temperature=0.8 ensures variation. If pass rate >95%, increase temperature or use pass@1 subset |
| Correctness direction has low AUROC | Report as negative finding. Decompose into sub-directions. Compare to sycophancy AUROC |
| Steering degrades coherence before improving pass@1 | Report coherence at each alpha. Use the coherence-preserving alpha range only |
| HumanEval is too small (164 problems) for stable SVD | MBPP generalization test addresses this. Also report bootstrap confidence intervals on AUROC |
| Sandboxed execution is unsafe | Use HumanEval's built-in test harness with subprocess timeout and no network access |

---

## 10. Related Work

| Paper | Relevance |
|-------|-----------|
| Zou et al. (2023), "Representation Engineering" | Foundation for direction extraction and steering |
| AdaRAS (2026) | Reasoning-critical neurons improve HumanEval +2-3% via selective steering |
| "Small Vectors, Big Effects" (2025) | RL-trained steering vectors transfer within model family |
| Chen et al. (NeurIPS 2025), "Model Stitching" | Affine mappings transfer steering vectors cross-scale (future Phase B) |
| Park et al. (ICML 2024), "Linear Representation Hypothesis" | Theoretical grounding for linear directions encoding concepts |
| Vennemeyer et al. (2025), "Sycophancy Is Not One Thing" | DiffMean + SVD method (SycophantSee's foundation) |
