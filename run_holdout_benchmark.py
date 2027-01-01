#!/usr/bin/env python3
"""Zero-Leakage Holdout Benchmark for Multi-Batch SaProt-FSFP.

Trains strictly on `--train_csv`, holds out `--holdout_csv` completely unseen
during meta-training and MCCV, verifies zero variant overlap, and compares up to
4 models side-by-side:
  1. Zero-Shot   (SaProt_650M_PDB)
  2. Quick       (LTR + LoRA, Adam lr=1e-4, MCCV5 Gate-2, K-seed ensemble)
  3. MTL_noMSA   (FOMAML over DMS aux only, SGD lr=5e-3, when --aux_dms_dir has DMS files)
  4. Full_FSFP   (FOMAML over DMS aux + GEMME MSA pseudo-labels, SGD lr=5e-3)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr

from step2_train_and_predict_fsfp import (
    MultiBatchParentDataset,
    SaProtScorer,
    apply_parent_to_seq,
    canonicalize_mutant,
    compile_mutant_tensors,
    compute_multibatch_loss,
    compute_residual_sites,
    eval_multibatch,
    load_aux_tasks,
    run_fomaml_meta_training,
    score_compiled_mutants,
    set_seed,
)


def parse_fasta_entries(path: Path) -> List[Tuple[str, str]]:
    """Read FASTA into [(header, seq), ...]."""
    entries: List[Tuple[str, str]] = []
    cur_header: Optional[str] = None
    cur_seq: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_header is not None:
                entries.append((cur_header, "".join(cur_seq)))
            cur_header = line
            cur_seq = []
        else:
            cur_seq.append(line)
    if cur_header is not None:
        entries.append((cur_header, "".join(cur_seq)))
    return entries


def ensure_msa_and_gemme_aligned(
    wt_aa_seq: str,
    msa_fasta: Optional[Path],
    gemme_csv: Optional[Path],
    compute_gemme_script: Path,
) -> Optional[Path]:
    """Ensure MSA query row 0 matches prepared_wt.json aa_seq and refresh GEMME scores."""
    if gemme_csv is None:
        return None
    if msa_fasta is not None and msa_fasta.exists():
        entries = parse_fasta_entries(msa_fasta)
        if entries:
            hdr0, seq0 = entries[0]
            if seq0 != wt_aa_seq or not gemme_csv.exists():
                if len(seq0) != len(wt_aa_seq):
                    raise RuntimeError(
                        f"MSA row 0 length ({len(seq0)}) != structure WT length ({len(wt_aa_seq)})."
                    )
                if seq0 != wt_aa_seq:
                    diffs = [
                        f"{seq0[i]}{i + 1}{wt_aa_seq[i]}"
                        for i in range(len(wt_aa_seq))
                        if seq0[i] != wt_aa_seq[i]
                    ]
                    print(
                        f"[MSA Align] Detected row-0 mismatch vs prepared_wt.json ({', '.join(diffs)}). "
                        f"Updating {msa_fasta.name} row 0 and recomputing {gemme_csv.name}..."
                    )
                    entries[0] = (hdr0, wt_aa_seq)
                    out_lines: List[str] = []
                    for h, s in entries:
                        out_lines.append(h)
                        out_lines.append(s)
                    msa_fasta.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
                if not compute_gemme_script.exists():
                    raise FileNotFoundError(
                        f"Cannot refresh GEMME CSV: missing {compute_gemme_script}"
                    )
                subprocess.run(
                    [
                        sys.executable,
                        str(compute_gemme_script.resolve()),
                        "--msa_fasta",
                        str(msa_fasta.resolve()),
                        "--out_csv",
                        str(gemme_csv.resolve()),
                    ],
                    check=True,
                )
    if not gemme_csv.exists():
        raise FileNotFoundError(f"GEMME CSV not found: {gemme_csv}")
    return gemme_csv


def read_holdout_csv(
    holdout_csv: Path, wt_aa_seq: str
) -> List[Dict[str, object]]:
    """Load holdout CSV (metric_type in rank/value/value_low) with canonicalized mutants and residual sites."""
    rows: List[Dict[str, object]] = []
    with holdout_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mut_raw = (row.get("mutant") or "").strip()
            if not mut_raw:
                continue
            par_raw = (row.get("parent") or "WT").strip()
            raw_value = float((row.get("raw_score") or "").strip())
            metric_type = (row.get("metric_type") or "rank").strip().lower()
            if metric_type not in {"rank", "value", "value_low"}:
                raise ValueError(f"Unsupported holdout metric_type: {metric_type}")
            mut_pm = canonicalize_mutant(mut_raw, wt_aa_seq)
            par_pm = canonicalize_mutant(par_raw, wt_aa_seq)
            resid_pm = compute_residual_sites(mut_pm, par_pm, wt_aa_seq)
            y_true = raw_value if metric_type == "value" else -raw_value
            rows.append(
                {
                    "mutant_raw": mut_raw,
                    "mutant_canon": mut_pm.name,
                    "parent_canon": par_pm.name,
                    "mut_pm": mut_pm,
                    "par_pm": par_pm,
                    "resid_pm": resid_pm,
                    "metric_type": metric_type,
                    "raw_value": raw_value,
                    "true_rank": int(round(raw_value)) if metric_type == "rank" else 0,
                    "y_true": float(y_true),
                    "is_parent_anchor": resid_pm.is_wt,
                    "note": (row.get("note") or "").strip(),
                }
            )
    if not rows:
        raise ValueError(f"No valid holdout rows in {holdout_csv}")
    # Assign 1-based descending true_rank for numeric value / value_low holdout sets
    if any(r["metric_type"] != "rank" for r in rows):
        order = sorted(range(len(rows)), key=lambda i: -float(rows[i]["y_true"]))
        for rk, idx in enumerate(order, start=1):
            rows[idx]["true_rank"] = rk
    rows.sort(key=lambda r: int(r["true_rank"]))
    return rows


def verify_zero_leakage(
    train_csv: Path, holdout_rows: Sequence[Dict[str, object]], wt_aa_seq: str
) -> None:
    """Assert zero overlap between training mutants and holdout variants, plus report unseen sites."""
    train_canons = set()
    train_positions = set()
    with train_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mut_raw = (row.get("mutant") or "").strip()
            if not mut_raw:
                continue
            pm = canonicalize_mutant(mut_raw, wt_aa_seq)
            train_canons.add(pm.name)
            for pos0, _, _ in pm.sites:
                train_positions.add(pos0 + 1)

    holdout_non_anchor = [r for r in holdout_rows if not r["is_parent_anchor"]]
    overlap = [
        str(r["mutant_canon"])
        for r in holdout_non_anchor
        if str(r["mutant_canon"]) in train_canons
    ]
    if overlap:
        raise RuntimeError(
            f"DATA LEAKAGE DETECTED! Holdout variants found in training CSV: {overlap}"
        )

    resid_positions = []
    unseen_positions = []
    for r in holdout_non_anchor:
        for pos0, _, _ in r["resid_pm"].sites:
            pos1 = pos0 + 1
            resid_positions.append(pos1)
            if pos1 not in train_positions:
                unseen_positions.append(pos1)

    print(
        f"[Isolation Audit] Train unique variants={len(train_canons)} | "
        f"Holdout non-anchor variants={len(holdout_non_anchor)} | Overlap=0 (VERIFIED ZERO LEAKAGE)"
    )
    print(
        f"[Isolation Audit] Holdout residual sites={sorted(set(resid_positions))} | "
        f"Zero-shot unseen sites={sorted(set(unseen_positions))}"
    )


def pairwise_concordance(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Fraction of strictly ordered pairs where prediction agrees with ground truth."""
    n = len(y_true)
    conc = 0.0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            dt = y_true[i] - y_true[j]
            if dt == 0.0:
                continue
            total += 1
            dp = y_pred[i] - y_pred[j]
            if dp * dt > 0.0:
                conc += 1.0
            elif dp == 0.0:
                conc += 0.5
    return conc / max(total, 1)


def compute_ndcg(true_ranks: Sequence[int], y_pred: Sequence[float]) -> float:
    """Compute full-list NDCG using linear relevance = (N + 1 - true_rank)."""
    n = len(true_ranks)
    rels = [float(n + 1 - int(r)) for r in true_ranks]
    order_pred = sorted(range(n), key=lambda i: (-float(y_pred[i]), int(true_ranks[i])))
    order_ideal = sorted(range(n), key=lambda i: -rels[i])

    def dcg(indices: Sequence[int]) -> float:
        return sum(
            ((2.0 ** rels[idx]) - 1.0) / math.log2(pos + 2.0)
            for pos, idx in enumerate(indices)
        )

    idcg = dcg(order_ideal)
    return dcg(order_pred) / idcg if idcg > 0 else 0.0


def compute_ranking_metrics(
    holdout_rows: Sequence[Dict[str, object]], pred_scores: Sequence[float]
) -> Dict[str, float]:
    """Compute Spearman rho, Kendall tau, Pairwise Concordance, NDCG, and Top-3 hit counts."""
    y_true = [float(r["y_true"]) for r in holdout_rows]
    ranks = [int(r["true_rank"]) for r in holdout_rows]
    scores = [float(s) for s in pred_scores]

    rho = float(spearmanr(y_true, scores).statistic)
    tau = float(kendalltau(y_true, scores).statistic)
    if math.isnan(rho):
        rho = 0.0
    if math.isnan(tau):
        tau = 0.0
    conc = pairwise_concordance(y_true, scores)
    ndcg = compute_ndcg(ranks, scores)

    pred_order = sorted(range(len(scores)), key=lambda i: -scores[i])
    top3_true = {i for i, r in enumerate(ranks) if r <= 3}
    top3_pred = set(pred_order[:3])
    top3_hits = len(top3_true & top3_pred)

    return {
        "spearman_rho": rho,
        "kendall_tau": tau,
        "concordance": conc,
        "ndcg": ndcg,
        "top3_hits": int(top3_hits),
    }


def score_holdout_models(
    scorer: SaProtScorer,
    wt_sa_seq: str,
    wt_aa_seq: str,
    holdout_rows: Sequence[Dict[str, object]],
    device: torch.device,
) -> Tuple[List[float], List[float]]:
    """Return (parent_conditioned_scores, wt_additive_scores) for Experiment 3 holdout rows."""
    par_pm = holdout_rows[0]["par_pm"]
    par_sa_seq, par_aa_seq = apply_parent_to_seq(wt_sa_seq, wt_aa_seq, par_pm)

    par_enc = scorer.encode_seq(par_sa_seq, par_aa_seq)
    wt_enc = scorer.encode_seq(wt_sa_seq, wt_aa_seq)

    resid_muts = [r["resid_pm"] for r in holdout_rows]
    full_muts = [r["mut_pm"] for r in holdout_rows]
    compiled_resid = compile_mutant_tensors(resid_muts, device)
    compiled_full = compile_mutant_tensors(full_muts, device)

    with torch.no_grad():
        par_delta = scorer.compute_delta_matrix(*par_enc)
        wt_delta = scorer.compute_delta_matrix(*wt_enc)
        par_scores = score_compiled_mutants(par_delta, compiled_resid).detach().cpu().tolist()
        wt_scores = score_compiled_mutants(wt_delta, compiled_full).detach().cpu().tolist()

    return [float(x) for x in par_scores], [float(x) for x in wt_scores]


def get_fold_subsets(
    dataset: MultiBatchParentDataset, fold_idx: int
) -> Tuple[Dict[str, List[int]], Dict[str, List[int]]]:
    """Extract train/val index dicts for a given 5-fold MCCV split."""
    tr_by_batch: Dict[str, List[int]] = {}
    va_by_batch: Dict[str, List[int]] = {}
    for b in dataset.batches:
        tr_idx, va_idx = b.mccv_splits[fold_idx]
        tr_by_batch[b.batch_id] = list(tr_idx)
        va_by_batch[b.batch_id] = list(va_idx)
    return tr_by_batch, va_by_batch


def make_optimizer(
    scorer: SaProtScorer, use_sgd: bool, adam_lr: float, sgd_lr: float
) -> torch.optim.Optimizer:
    """Symmetric optimizer choice: SGD(lr=0.005) after FOMAML; Adam(lr=1e-4) without meta-init."""
    if use_sgd:
        return torch.optim.SGD(scorer.lora_params, lr=sgd_lr)
    return torch.optim.Adam(scorer.lora_params, lr=adam_lr)


def search_optimal_steps_mccv(
    scorer: SaProtScorer,
    init_lora_state: Sequence[torch.Tensor],
    dataset: MultiBatchParentDataset,
    parent_encs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    use_sgd: bool,
    adam_lr: float,
    sgd_lr: float,
    max_steps: int,
    eval_every: int,
    list_n: int,
    batch_m: int,
    seed: int,
) -> Tuple[int, float]:
    """5-fold MCCV Gate 2 to pick optimal transfer step T* using training batches ONLY."""
    checkpoints = list(range(0, max_steps + 1, eval_every))
    scores_by_step: Dict[int, List[float]] = {s: [] for s in checkpoints}
    n_folds = len(dataset.batches[0].mccv_splits)

    for fold_idx in range(n_folds):
        scorer.load_lora_state(init_lora_state)
        opt = make_optimizer(scorer, use_sgd=use_sgd, adam_lr=adam_lr, sgd_lr=sgd_lr)
        rng = random.Random(seed * 100 + fold_idx)
        tr_sub, va_sub = get_fold_subsets(dataset, fold_idx)

        macro0, _ = eval_multibatch(scorer, dataset, parent_encs, va_sub)
        scores_by_step[0].append(float(macro0))

        for step in range(1, max_steps + 1):
            opt.zero_grad(set_to_none=True)
            loss = compute_multibatch_loss(
                scorer, dataset, parent_encs, tr_sub, list_n=list_n, batch_m=batch_m, rng=rng
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.lora_params, 1.0)
            opt.step()

            if step % eval_every == 0:
                macro_va, _ = eval_multibatch(scorer, dataset, parent_encs, va_sub)
                scores_by_step[step].append(float(macro_va))

    best_step = 0
    best_mean = -1.0
    for step in checkpoints:
        vals = scores_by_step[step]
        mean_val = sum(vals) / len(vals)
        if mean_val > best_mean + 1e-9:
            best_mean = mean_val
            best_step = step
    return best_step, best_mean


def train_ensemble_and_score_holdout(
    scorer: SaProtScorer,
    init_lora_state: Sequence[torch.Tensor],
    dataset: MultiBatchParentDataset,
    parent_encs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    holdout_rows: Sequence[Dict[str, object]],
    wt_sa_seq: str,
    wt_aa_seq: str,
    device: torch.device,
    t_star: int,
    use_sgd: bool,
    adam_lr: float,
    sgd_lr: float,
    list_n: int,
    batch_m: int,
    ensemble_size: int,
    base_seed: int,
    label: str,
) -> Tuple[List[float], List[float]]:
    """Train ensemble_size models on full training CSV for T* steps and average holdout predictions."""
    full_sub = {b.batch_id: list(range(len(b.mutants))) for b in dataset.batches}
    par_preds_all: List[List[float]] = []
    wt_preds_all: List[List[float]] = []

    for m_idx in range(ensemble_size):
        scorer.load_lora_state(init_lora_state)
        opt = make_optimizer(scorer, use_sgd=use_sgd, adam_lr=adam_lr, sgd_lr=sgd_lr)
        rng = random.Random(base_seed + m_idx * 17)

        for _ in range(t_star):
            opt.zero_grad(set_to_none=True)
            loss = compute_multibatch_loss(
                scorer, dataset, parent_encs, full_sub, list_n=list_n, batch_m=batch_m, rng=rng
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.lora_params, 1.0)
            opt.step()

        tr_macro, tr_per_batch = eval_multibatch(scorer, dataset, parent_encs, full_sub)
        batch_summary = " | ".join(
            f"{bid}(conc={c:.3f}, rho={r:.3f})"
            for bid, (c, r) in tr_per_batch.items()
            if r is not None
        )
        print(
            f"[{label} Ensemble {m_idx + 1}/{ensemble_size}] "
            f"Train macro-conc={tr_macro:.4f} | {batch_summary}"
        )
        p_scores, w_scores = score_holdout_models(scorer, wt_sa_seq, wt_aa_seq, holdout_rows, device)
        par_preds_all.append(p_scores)
        wt_preds_all.append(w_scores)

    par_mean = np.mean(np.array(par_preds_all, dtype=np.float64), axis=0).tolist()
    wt_mean = np.mean(np.array(wt_preds_all, dtype=np.float64), axis=0).tolist()
    return [float(x) for x in par_mean], [float(x) for x in wt_mean]


def ranks_from_scores(scores: Sequence[float]) -> List[int]:
    """Convert higher-is-better scores into 1-based predicted ranks (1 = highest score)."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    ranks = [0] * len(scores)
    for rk, idx in enumerate(order, start=1):
        ranks[idx] = rk
    return ranks


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-Leakage Holdout Benchmark for Multi-Batch SaProt-FSFP.")
    parser.add_argument("--wt_json", default="prepared_wt.json")
    parser.add_argument("--train_csv", default="examples/toy_multibatch_assays.csv")
    parser.add_argument("--holdout_csv", default="examples/toy_holdout.csv")
    parser.add_argument("--aux_dms_dir", default="")
    parser.add_argument("--msa_fasta", default="")
    parser.add_argument("--gemme_csv", default="")
    parser.add_argument("--model_name", default="westlake-repl/SaProt_650M_PDB")
    parser.add_argument("--out_dir", default="outputs_holdout_eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_meta_steps", type=int, default=150)
    parser.add_argument("--meta_lr", type=float, default=1e-4)
    parser.add_argument("--inner_steps", type=int, default=5)
    parser.add_argument("--inner_lr", type=float, default=5e-3)
    parser.add_argument("--meta_patience", type=int, default=6)
    parser.add_argument("--aux_list_n", type=int, default=8)
    parser.add_argument("--aux_batch_m", type=int, default=4)
    parser.add_argument("--max_transfer_steps", type=int, default=500)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--adam_lr", type=float, default=1e-4)
    parser.add_argument("--sgd_lr", type=float, default=5e-3)
    parser.add_argument("--list_n", type=int, default=6)
    parser.add_argument("--batch_m", type=int, default=2)
    parser.add_argument("--ensemble_size", type=int, default=5)
    parser.add_argument("--min_aux_rows", type=int, default=40)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    wt_payload = json.loads(Path(args.wt_json).read_text(encoding="utf-8"))
    wt_aa_seq: str = wt_payload["aa_seq"]
    wt_sa_seq: str = wt_payload["sa_seq"]

    train_csv = Path(args.train_csv)
    holdout_csv = Path(args.holdout_csv)
    holdout_rows = read_holdout_csv(holdout_csv, wt_aa_seq)
    verify_zero_leakage(train_csv, holdout_rows, wt_aa_seq)

    gemme_path = ensure_msa_and_gemme_aligned(
        wt_aa_seq=wt_aa_seq,
        msa_fasta=Path(args.msa_fasta) if args.msa_fasta else None,
        gemme_csv=Path(args.gemme_csv) if args.gemme_csv else None,
        compute_gemme_script=Path(__file__).with_name("compute_gemme_from_msa.py"),
    )

    scorer = SaProtScorer(args.model_name, device=device, dtype=dtype, lora_r=16, lora_alpha=16)
    pretrained_state = scorer.clone_lora_state()

    train_ds = MultiBatchParentDataset(train_csv, wt_sa_seq, wt_aa_seq, device=device, seed=args.seed)
    parent_encs = train_ds.unique_parent_encodings(scorer)

    results_scores: Dict[str, List[float]] = {}
    results_wt_scores: Dict[str, List[float]] = {}
    meta_info: Dict[str, Dict[str, float]] = {}
    model_order: List[str] = []

    # 1. Zero-Shot
    print("\n" + "=" * 72)
    print("[Stage 1] Evaluating Zero-Shot (SaProt_650M_PDB) on holdout set...")
    scorer.load_lora_state(pretrained_state)
    zs_par, zs_wt = score_holdout_models(scorer, wt_sa_seq, wt_aa_seq, holdout_rows, device)
    results_scores["Zero-Shot"] = zs_par
    results_wt_scores["Zero-Shot"] = zs_wt
    meta_info["Zero-Shot"] = {"T_star": 0, "mccv5": float("nan")}
    model_order.append("Zero-Shot")

    # 2. Quick (LTR + LoRA)
    print("\n" + "=" * 72)
    print("[Stage 2] Running Quick (LTR+LoRA) MCCV5 Gate-2 + Ensemble...")
    scorer.load_lora_state(pretrained_state)
    t_quick, cv_quick = search_optimal_steps_mccv(
        scorer,
        pretrained_state,
        train_ds,
        parent_encs,
        use_sgd=False,
        adam_lr=args.adam_lr,
        sgd_lr=args.sgd_lr,
        max_steps=args.max_transfer_steps,
        eval_every=args.eval_every,
        list_n=args.list_n,
        batch_m=args.batch_m,
        seed=args.seed,
    )
    print(f"[Quick] Selected T*={t_quick} (MCCV5 macro-concordance={cv_quick:.4f})")
    q_par, q_wt = train_ensemble_and_score_holdout(
        scorer,
        pretrained_state,
        train_ds,
        parent_encs,
        holdout_rows,
        wt_sa_seq,
        wt_aa_seq,
        device,
        t_star=t_quick,
        use_sgd=False,
        adam_lr=args.adam_lr,
        sgd_lr=args.sgd_lr,
        list_n=args.list_n,
        batch_m=args.batch_m,
        ensemble_size=args.ensemble_size,
        base_seed=args.seed,
        label="Quick",
    )
    results_scores["Quick"] = q_par
    results_wt_scores["Quick"] = q_wt
    meta_info["Quick"] = {"T_star": t_quick, "mccv5": cv_quick}
    model_order.append("Quick")

    # 3. MTL_noMSA (FOMAML DMS only, skipped gracefully if --aux_dms_dir is empty)
    aux_dms_dir = Path(args.aux_dms_dir) if args.aux_dms_dir else None
    aux_dms = (
        load_aux_tasks(
            scorer, wt_sa_seq, wt_aa_seq,
            aux_dms_dir=aux_dms_dir, gemme_csv=None, min_aux_rows=args.min_aux_rows,
        )
        if aux_dms_dir and aux_dms_dir.exists()
        else []
    )
    if aux_dms:
        print("\n" + "=" * 72)
        print("[Stage 3] Running MTL_noMSA (FOMAML DMS aux only)...")
        scorer.load_lora_state(pretrained_state)
        mtl_state = run_fomaml_meta_training(scorer, aux_dms, train_ds, parent_encs, args)
        t_mtl, cv_mtl = search_optimal_steps_mccv(
            scorer,
            mtl_state,
            train_ds,
            parent_encs,
            use_sgd=True,
            adam_lr=args.adam_lr,
            sgd_lr=args.sgd_lr,
            max_steps=args.max_transfer_steps,
            eval_every=args.eval_every,
            list_n=args.list_n,
            batch_m=args.batch_m,
            seed=args.seed,
        )
        print(f"[MTL_noMSA] Selected T*={t_mtl} (MCCV5 macro-concordance={cv_mtl:.4f})")
        m_par, m_wt = train_ensemble_and_score_holdout(
            scorer,
            mtl_state,
            train_ds,
            parent_encs,
            holdout_rows,
            wt_sa_seq,
            wt_aa_seq,
            device,
            t_star=t_mtl,
            use_sgd=True,
            adam_lr=args.adam_lr,
            sgd_lr=args.sgd_lr,
            list_n=args.list_n,
            batch_m=args.batch_m,
            ensemble_size=args.ensemble_size,
            base_seed=args.seed,
            label="MTL_noMSA",
        )
        results_scores["MTL_noMSA"] = m_par
        results_wt_scores["MTL_noMSA"] = m_wt
        meta_info["MTL_noMSA"] = {"T_star": t_mtl, "mccv5": cv_mtl}
        model_order.append("MTL_noMSA")
    else:
        print("\n[Stage 3] Skipping MTL_noMSA (no DMS files in --aux_dms_dir).")

    # 4. Full_FSFP (FOMAML DMS + GEMME MSA pseudo-labels, or GEMME-only if DMS dir omitted)
    aux_full = (
        load_aux_tasks(
            scorer, wt_sa_seq, wt_aa_seq,
            aux_dms_dir=aux_dms_dir, gemme_csv=gemme_path, min_aux_rows=args.min_aux_rows,
        )
        if (gemme_path is not None or aux_dms)
        else []
    )
    if aux_full:
        print("\n" + "=" * 72)
        print(f"[Stage 4] Running Full_FSFP (FOMAML over {len(aux_full)} aux task(s))...")
        scorer.load_lora_state(pretrained_state)
        full_state = run_fomaml_meta_training(scorer, aux_full, train_ds, parent_encs, args)
        t_full, cv_full = search_optimal_steps_mccv(
            scorer,
            full_state,
            train_ds,
            parent_encs,
            use_sgd=True,
            adam_lr=args.adam_lr,
            sgd_lr=args.sgd_lr,
            max_steps=args.max_transfer_steps,
            eval_every=args.eval_every,
            list_n=args.list_n,
            batch_m=args.batch_m,
            seed=args.seed,
        )
        print(f"[Full_FSFP] Selected T*={t_full} (MCCV5 macro-concordance={cv_full:.4f})")
        f_par, f_wt = train_ensemble_and_score_holdout(
            scorer,
            full_state,
            train_ds,
            parent_encs,
            holdout_rows,
            wt_sa_seq,
            wt_aa_seq,
            device,
            t_star=t_full,
            use_sgd=True,
            adam_lr=args.adam_lr,
            sgd_lr=args.sgd_lr,
            list_n=args.list_n,
            batch_m=args.batch_m,
            ensemble_size=args.ensemble_size,
            base_seed=args.seed,
            label="Full_FSFP",
        )
        results_scores["Full_FSFP"] = f_par
        results_wt_scores["Full_FSFP"] = f_wt
        meta_info["Full_FSFP"] = {"T_star": t_full, "mccv5": cv_full}
        model_order.append("Full_FSFP")
    else:
        print("\n[Stage 4] Skipping Full_FSFP (provide --gemme_csv and/or --aux_dms_dir).")

    # Compute Summary Metrics (All variants and Non-Anchor variants)
    non_anchor_mask = [i for i, r in enumerate(holdout_rows) if not r["is_parent_anchor"]]
    non_anchor_rows = [holdout_rows[i] for i in non_anchor_mask]
    parent_label = str(holdout_rows[0]["parent_canon"])

    summary_payload: Dict[str, object] = {
        "holdout_parent": parent_label,
        "num_all_variants": len(holdout_rows),
        "num_non_anchor_variants": len(non_anchor_rows),
        "models": {},
    }

    print("\n" + "=" * 96)
    print(f"ZERO-LEAKAGE HOLDOUT BENCHMARK SUMMARY (N={len(holdout_rows)}, non-anchor={len(non_anchor_rows)}, parent={parent_label})")
    print("=" * 96)
    print(
        f"{'Model':<12} {'T*':>4} {'TrainCV':>8} | "
        f"{'All_Rho':>8} {'All_Conc':>9} {'All_Tau':>8} {'NDCG':>7} {'Top3':>5} | "
        f"{'NonAnc_Rho':>10} {'NonAnc_Conc':>11} {'WT_Add_Rho':>10}"
    )
    print("-" * 96)

    pred_ranks_by_model: Dict[str, List[int]] = {}
    for mname in model_order:
        sc = results_scores[mname]
        wsc = results_wt_scores[mname]
        m_all = compute_ranking_metrics(holdout_rows, sc)
        m_non = compute_ranking_metrics(non_anchor_rows, [sc[i] for i in non_anchor_mask]) if non_anchor_rows else m_all
        m_wt = compute_ranking_metrics(holdout_rows, wsc)
        pred_ranks_by_model[mname] = ranks_from_scores(sc)

        t_val = int(meta_info[mname]["T_star"])
        cv_val = meta_info[mname]["mccv5"]
        cv_str = "   N/A  " if math.isnan(cv_val) else f"{cv_val:8.4f}"
        print(
            f"{mname:<12} {t_val:>4} {cv_str} | "
            f"{m_all['spearman_rho']:>8.4f} {m_all['concordance']:>9.4f} "
            f"{m_all['kendall_tau']:>8.4f} {m_all['ndcg']:>7.4f} {m_all['top3_hits']:>3}/3 | "
            f"{m_non['spearman_rho']:>10.4f} {m_non['concordance']:>11.4f} {m_wt['spearman_rho']:>10.4f}"
        )
        summary_payload["models"][mname] = {
            "T_star": t_val,
            "train_mccv5_macro_concordance": None if math.isnan(cv_val) else cv_val,
            "all_variants": m_all,
            "non_anchor_variants": m_non,
            "wt_additive_ablation": m_wt,
        }

    print("\n" + "=" * 96)
    print(f"PER-VARIANT RANKING COMPARISON ON HOLDOUT SET (Parent = {parent_label})")
    print("=" * 96)
    hdr_models = " ".join(f"{m:>14}" for m in model_order)
    print(f"{'True':>4}  {'Mutant':<28} {'Residual':<12} {hdr_models}")
    print("-" * 96)
    for idx, r in enumerate(holdout_rows):
        add_sites = "anchor" if r["is_parent_anchor"] else str(r["resid_pm"].name)
        cells = [f"{results_scores[m][idx]:+7.3f} (#{pred_ranks_by_model[m][idx]})" for m in model_order]
        print(
            f"{r['true_rank']:>4}  {r['mutant_canon']:<28} {add_sites:<12} "
            + " ".join(f"{c:>14}" for c in cells)
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    pred_csv = out_dir / "holdout_predictions.csv"
    with pred_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        csv_hdr = ["true_rank", "mutant", "residual_mutation"]
        for m in model_order:
            key = m.lower().replace("-", "_")
            csv_hdr.extend([f"{key}_score", f"{key}_pred_rank", f"{key}_wt_add_score"])
        writer.writerow(csv_hdr)
        for idx, r in enumerate(holdout_rows):
            res_name = "PARENT_ANCHOR" if r["is_parent_anchor"] else r["resid_pm"].name
            row_vals: List[object] = [r["true_rank"], r["mutant_canon"], res_name]
            for m in model_order:
                row_vals.extend([
                    f"{results_scores[m][idx]:.6f}",
                    pred_ranks_by_model[m][idx],
                    f"{results_wt_scores[m][idx]:.6f}",
                ])
            writer.writerow(row_vals)

    print(f"\n[Done] Wrote metrics & predictions to {out_dir}/")


if __name__ == "__main__":
    main()

