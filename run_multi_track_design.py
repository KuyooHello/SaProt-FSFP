#!/usr/bin/env python3
"""Multi-Track Dual-Ensemble (Quick + Full_FSFP) + WT-Guard Design Pipeline.

Trains both Quick (LTR+LoRA) and Full_FSFP (FOMAML DMS+GEMME) K-seed ensembles
on heterogeneous multi-batch assay tables, computes WT-Guard + dual-model consensus
scores across user-specified parent scaffolds, explores brand-new untested positions,
evaluates multi-site conditional combinations, and exports a unified synthesis shortlist.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from step2_train_and_predict_fsfp import (
    AA20,
    DEFAULT_PROTECTED_POSITIONS,
    MultiBatchParentDataset,
    ParsedMutant,
    SaProtScorer,
    apply_parent_to_seq,
    canonicalize_mutant,
    compute_ca_distance,
    compute_multibatch_loss,
    eval_multibatch,
    load_aux_tasks,
    parse_protected_positions,
    run_fomaml_meta_training,
    scan_single_on_parent,
    set_seed,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    """Ensure MSA query row 0 matches prepared_wt.json aa_seq and refresh GEMME CSV."""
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
                        f"[MSA Align] Row-0 differs from prepared_wt.json ({', '.join(diffs)}). "
                        f"Updating {msa_fasta.name} and recomputing {gemme_csv.name}..."
                    )
                    entries[0] = (hdr0, wt_aa_seq)
                    out_lines: List[str] = []
                    for h, s in entries:
                        out_lines.append(h)
                        out_lines.append(s)
                    msa_fasta.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
                if not compute_gemme_script.exists():
                    raise FileNotFoundError(f"Missing {compute_gemme_script}")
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
    """Use SGD(lr=sgd_lr) after FOMAML initialization; Adam(lr=adam_lr) for Quick."""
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
    """5-fold MCCV Gate 2 to pick optimal transfer step T*."""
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


def train_full_ensemble_states(
    scorer: SaProtScorer,
    init_lora_state: Sequence[torch.Tensor],
    dataset: MultiBatchParentDataset,
    parent_encs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    t_star: int,
    use_sgd: bool,
    adam_lr: float,
    sgd_lr: float,
    list_n: int,
    batch_m: int,
    ensemble_size: int,
    base_seed: int,
    label: str,
) -> List[List[torch.Tensor]]:
    """Train ensemble_size models on all batches for T* steps and return LoRA states."""
    full_sub = {b.batch_id: list(range(len(b.mutants))) for b in dataset.batches}
    states: List[List[torch.Tensor]] = []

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
        states.append(scorer.clone_lora_state())
    return states


def compute_parent_delta_mean(
    scorer: SaProtScorer,
    ensemble_states: Sequence[Sequence[torch.Tensor]],
    parent_pm: ParsedMutant,
    wt_sa_seq: str,
    wt_aa_seq: str,
) -> np.ndarray:
    """Compute ensemble-averaged [L, 20] log-odds delta matrix for a given parent scaffold."""
    p_sa, p_aa = apply_parent_to_seq(wt_sa_seq, wt_aa_seq, parent_pm)
    p_ids, p_mask, p_idxs = scorer.encode_seq(p_sa, p_aa)
    stack = []
    scorer.model.eval()
    with torch.no_grad():
        for st in ensemble_states:
            scorer.load_lora_state(st)
            stack.append(scorer.compute_delta_matrix(p_ids, p_mask, p_idxs).cpu().numpy())
    return np.stack(stack, axis=0).mean(axis=0)


def scan_scaffold_consensus(
    scorer: SaProtScorer,
    full_states: Sequence[Sequence[torch.Tensor]],
    quick_states: Sequence[Sequence[torch.Tensor]],
    parent_pm: ParsedMutant,
    wt_meta: dict,
    tested_names: Set[str],
    all_tested_positions: Set[int],
    protected_positions: Set[int],
    wt_full_mean: np.ndarray,
    wt_quick_mean: np.ndarray,
    verified_elites: Set[str],
    ucb_beta: float,
    min_ca_dist: float,
) -> List[dict]:
    """Score all single additions on parent_pm across Full_FSFP + Quick + WT-Guard."""
    tested_single_like = set(all_tested_positions)
    full_all, _ = scan_single_on_parent(
        scorer, list(full_states), parent_pm, wt_meta, tested_names,
        tested_single_like, protected_positions, ucb_beta, max_per_pos=20,
    )
    quick_all, _ = scan_single_on_parent(
        scorer, list(quick_states), parent_pm, wt_meta, tested_names,
        tested_single_like, protected_positions, ucb_beta, max_per_pos=20,
    )

    wt_guard_mat = 0.5 * (wt_full_mean + wt_quick_mean)
    wt_ranks_by_key: Dict[Tuple[int, int], int] = {}
    wt_flat = sorted(
        (
            (float(wt_guard_mat[r["pos0"], r["aa_idx"]]), r["pos0"], r["aa_idx"])
            for r in full_all
        ),
        key=lambda x: -x[0],
    )
    for rk, (_, p0, a_idx) in enumerate(wt_flat, start=1):
        wt_ranks_by_key[(p0, a_idx)] = rk

    quick_map = {r["full_mutant"]: (rk, r) for rk, r in enumerate(quick_all, start=1)}

    merged: List[dict] = []
    for full_rank, fr in enumerate(full_all, start=1):
        fm = fr["full_mutant"]
        quick_rank, qr = quick_map[fm]
        pos0, aa_idx = int(fr["pos0"]), int(fr["aa_idx"])
        wt_g = float(wt_guard_mat[pos0, aa_idx])
        wt_rk = wt_ranks_by_key[(pos0, aa_idx)]
        epi_shift = float(fr["mean_score"]) - float(wt_full_mean[pos0, aa_idx])
        full_ucb = float(fr["ucb_score"])
        quick_ucb = float(qr["ucb_score"])
        d_ca = fr["min_ca_to_parent"]
        added = str(fr["added_mut"])
        is_elite = added in verified_elites
        clash_lt = (d_ca is not None and d_ca < min_ca_dist)
        dual_pos = (full_ucb > 0.0 and quick_ucb > 0.0)
        consensus = 0.40 * full_rank + 0.40 * quick_rank + 0.20 * wt_rk
        merged.append({
            "added_mut": added,
            "full_mutant": fm,
            "pos": int(fr["pos"]),
            "pos0": pos0,
            "aa_idx": aa_idx,
            "pos_seen_anywhere": int(fr["pos"]) in all_tested_positions,
            "is_verified_elite": is_elite,
            "plddt": float(fr["plddt"]),
            "ca_dist_A": d_ca,
            "clash_lt_5A": clash_lt,
            "allow_clean": (is_elite or (not clash_lt and float(fr["plddt"]) >= 75.0)),
            "full_rank": full_rank,
            "quick_rank": quick_rank,
            "wt_rank": wt_rk,
            "full_mean": float(fr["mean_score"]),
            "full_ucb": full_ucb,
            "quick_mean": float(qr["mean_score"]),
            "quick_ucb": quick_ucb,
            "wt_guard": wt_g,
            "epi_shift_full": epi_shift,
            "dual_positive": dual_pos,
            "consensus_score": consensus,
        })
    return merged


def write_track_csv(path: Path, rows: Sequence[dict]) -> None:
    """Export scaffold consensus scan table to CSV."""
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "consensus_rank", "full_rank", "quick_rank", "wt_rank",
            "added_mut", "full_mutant", "pos", "pos_seen_anywhere", "is_verified_elite",
            "plddt", "ca_dist_to_parent_A", "clash_lt_5A", "dual_positive",
            "full_ucb", "quick_ucb", "wt_guard", "epi_shift_full", "consensus_score",
        ])
        for idx, r in enumerate(rows, start=1):
            d_s = f"{r['ca_dist_A']:.2f}" if r["ca_dist_A"] is not None else "NA"
            w.writerow([
                idx, r["full_rank"], r["quick_rank"], r["wt_rank"],
                r["added_mut"], r["full_mutant"], r["pos"], r["pos_seen_anywhere"], r["is_verified_elite"],
                f"{r['plddt']:.1f}", d_s, r["clash_lt_5A"], r["dual_positive"],
                f"{r['full_ucb']:.5f}", f"{r['quick_ucb']:.5f}", f"{r['wt_guard']:.5f}",
                f"{r['epi_shift_full']:+.5f}", f"{r['consensus_score']:.2f}",
            ])


def diverse_by_pos(rows: Sequence[dict], limit: int) -> List[dict]:
    """Select top rows keeping at most 1 mutation per residue position."""
    picked: List[dict] = []
    seen_pos: Set[int] = set()
    for r in rows:
        if r["pos"] in seen_pos:
            continue
        seen_pos.add(r["pos"])
        picked.append(r)
        if len(picked) >= limit:
            break
    return picked


def parse_allowed_close_pairs(spec: str) -> Set[Tuple[int, int]]:
    """Parse comma-separated 1-based position pairs like '41-42,64-65' into 0-based sorted tuples."""
    out: Set[Tuple[int, int]] = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        a_s, b_s = tok.split("-", 1)
        a, b = int(a_s) - 1, int(b_s) - 1
        out.add((min(a, b), max(a, b)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Track Dual-Ensemble + WT-Guard Design Pipeline.")
    parser.add_argument("--wt_json", default="prepared_wt.json")
    parser.add_argument("--csv", default="examples/toy_multibatch_assays.csv")
    parser.add_argument("--aux_dms_dir", default="")
    parser.add_argument("--msa_fasta", default="")
    parser.add_argument("--gemme_csv", default="")
    parser.add_argument("--model_name", default="westlake-repl/SaProt_650M_PDB")
    parser.add_argument("--out_dir", default="outputs_multi_track")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_meta_steps", type=int, default=150)
    parser.add_argument("--meta_lr", type=float, default=1e-4)
    parser.add_argument("--inner_steps", type=int, default=5)
    parser.add_argument("--inner_lr", type=float, default=5e-3)
    parser.add_argument("--meta_patience", type=int, default=8)
    parser.add_argument("--aux_list_n", type=int, default=12)
    parser.add_argument("--aux_batch_m", type=int, default=6)
    parser.add_argument("--max_transfer_steps", type=int, default=500)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--adam_lr", type=float, default=1e-4)
    parser.add_argument("--sgd_lr", type=float, default=5e-3)
    parser.add_argument("--list_n", type=int, default=4)
    parser.add_argument("--batch_m", type=int, default=6)
    parser.add_argument("--ensemble_size", type=int, default=5)
    parser.add_argument("--protected_positions", default=DEFAULT_PROTECTED_POSITIONS)
    parser.add_argument("--verified_elites", default="")
    parser.add_argument("--track_scaffolds", default="")
    parser.add_argument("--novel_scaffold", default="")
    parser.add_argument("--allowed_close_pairs", default="")
    parser.add_argument("--min_aux_rows", type=int, default=40)
    parser.add_argument("--min_ca_dist", type=float, default=5.0)
    parser.add_argument("--ucb_beta", type=float, default=0.5)
    parser.add_argument("--top_per_track", type=int, default=5)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    wt_meta = json.loads(Path(args.wt_json).read_text(encoding="utf-8"))
    wt_aa_seq: str = wt_meta["aa_seq"]
    wt_sa_seq: str = wt_meta["sa_seq"]
    ca_coords = wt_meta["ca_coords"]

    gemme_path = ensure_msa_and_gemme_aligned(
        wt_aa_seq=wt_aa_seq,
        msa_fasta=Path(args.msa_fasta) if args.msa_fasta else None,
        gemme_csv=Path(args.gemme_csv) if args.gemme_csv else None,
        compute_gemme_script=Path(__file__).with_name("compute_gemme_from_msa.py"),
    )

    scorer = SaProtScorer(args.model_name, device=device, dtype=dtype, lora_r=16, lora_alpha=16)
    pretrained_state = scorer.clone_lora_state()

    dataset = MultiBatchParentDataset(Path(args.csv), wt_sa_seq, wt_aa_seq, device=device, seed=args.seed)
    parent_encs = dataset.unique_parent_encodings(scorer)

    all_tested_positions = {
        s[0] + 1 for pm in dataset.all_tested_mutants.values() for s in pm.sites
    }
    tested_names = set(dataset.all_tested_mutants.keys())
    protected_positions = parse_protected_positions(args.protected_positions)
    elite_tokens = [x.strip() for x in args.verified_elites.split(",") if x.strip()]
    if not elite_tokens:
        elite_tokens = sorted(dataset.positive_singles.keys())
    verified_elites = {canonicalize_mutant(x, wt_aa_seq).name for x in elite_tokens}

    track_scaffolds = [x.strip() for x in args.track_scaffolds.split(",") if x.strip()]
    if not track_scaffolds:
        track_scaffolds = sorted({b.parent_pm.name for b in dataset.batches if not b.parent_pm.is_wt}) or ["WT"]
    novel_scaffold = args.novel_scaffold.strip() or next((x for x in track_scaffolds if x != "WT"), "WT")

    print(
        f"[Dataset Audit] Unique tested variants={len(tested_names)} | "
        f"Mutated positions across all batches ({len(all_tested_positions)}): {sorted(all_tested_positions)}"
    )

    # Train Model A: Quick (LTR + LoRA)
    print("\n" + "=" * 84)
    print("[Training 1/2] Quick (LTR+LoRA) on all batches...")
    scorer.load_lora_state(pretrained_state)
    t_quick, cv_quick = search_optimal_steps_mccv(
        scorer, pretrained_state, dataset, parent_encs,
        use_sgd=False, adam_lr=args.adam_lr, sgd_lr=args.sgd_lr,
        max_steps=args.max_transfer_steps, eval_every=args.eval_every,
        list_n=args.list_n, batch_m=args.batch_m, seed=args.seed,
    )
    print(f"[Quick] Selected T*={t_quick} (MCCV5 macro-concordance={cv_quick:.4f})")
    quick_states = train_full_ensemble_states(
        scorer, pretrained_state, dataset, parent_encs,
        t_star=t_quick, use_sgd=False, adam_lr=args.adam_lr, sgd_lr=args.sgd_lr,
        list_n=args.list_n, batch_m=args.batch_m, ensemble_size=args.ensemble_size,
        base_seed=args.seed, label="Quick",
    )
    quick_pt = out_dir / "quick_ensemble.pt"
    torch.save([[t.cpu() for t in st] for st in quick_states], quick_pt)

    # Train Model B: Full_FSFP (FOMAML over DMS + GEMME when available)
    print("\n" + "=" * 84)
    print("[Training 2/2] Full_FSFP (FOMAML + MCCV5 Gate-2)...")
    scorer.load_lora_state(pretrained_state)
    aux_tasks = load_aux_tasks(
        scorer, wt_sa_seq, wt_aa_seq,
        aux_dms_dir=Path(args.aux_dms_dir) if args.aux_dms_dir else None,
        gemme_csv=gemme_path,
        min_aux_rows=args.min_aux_rows,
    )
    if aux_tasks:
        meta_init = run_fomaml_meta_training(scorer, aux_tasks, dataset, parent_encs, args)
        use_meta_sgd = True
    else:
        print("[Notice] No auxiliary tasks active -> Full_FSFP falls back to LTR+LoRA init.")
        meta_init = pretrained_state
        use_meta_sgd = False

    t_full, cv_full = search_optimal_steps_mccv(
        scorer, meta_init, dataset, parent_encs,
        use_sgd=use_meta_sgd, adam_lr=args.adam_lr, sgd_lr=args.sgd_lr,
        max_steps=args.max_transfer_steps, eval_every=args.eval_every,
        list_n=args.list_n, batch_m=args.batch_m, seed=args.seed,
    )
    print(f"[Full_FSFP] Selected T*={t_full} (MCCV5 macro-concordance={cv_full:.4f})")
    full_states = train_full_ensemble_states(
        scorer, meta_init, dataset, parent_encs,
        t_star=t_full, use_sgd=use_meta_sgd, adam_lr=args.adam_lr, sgd_lr=args.sgd_lr,
        list_n=args.list_n, batch_m=args.batch_m, ensemble_size=args.ensemble_size,
        base_seed=args.seed, label="Full_FSFP",
    )
    full_pt = out_dir / "full_fsfp_ensemble.pt"
    torch.save([[t.cpu() for t in st] for st in full_states], full_pt)

    # Shared WT-Guard matrices
    wt_pm = ParsedMutant(name="WT", sites=(), is_wt=True)
    wt_full_mean = compute_parent_delta_mean(scorer, full_states, wt_pm, wt_sa_seq, wt_aa_seq)
    wt_quick_mean = compute_parent_delta_mean(scorer, quick_states, wt_pm, wt_sa_seq, wt_aa_seq)
    wt_guard_mat = 0.5 * (wt_full_mean + wt_quick_mean)

    shortlist: List[dict] = []
    seen_short: Set[str] = set()

    def _add_short(mut_name: str, trk: str, n_mut: int, fu: float, qu: float, wg: float, reason: str) -> bool:
        if mut_name in seen_short:
            return False
        seen_short.add(mut_name)
        shortlist.append({
            "mutant": mut_name,
            "track": trk,
            "num_mutations": n_mut,
            "full_ucb": fu,
            "quick_ucb": qu,
            "wt_guard": wg,
            "rationale": reason,
        })
        return True

    # Scaffold-conditioned tracks
    for idx_t, sc_str in enumerate(track_scaffolds, start=1):
        sc_pm = canonicalize_mutant(sc_str, wt_aa_seq)
        sc_tag = sc_pm.name.replace(":", "_")
        sc_all = scan_scaffold_consensus(
            scorer, full_states, quick_states, sc_pm, wt_meta, tested_names,
            all_tested_positions, protected_positions, wt_full_mean, wt_quick_mean,
            verified_elites, args.ucb_beta, args.min_ca_dist,
        )
        sc_clean = sorted([r for r in sc_all if r["allow_clean"]], key=lambda x: x["consensus_score"])
        write_track_csv(out_dir / f"track{idx_t}_on_{sc_tag}.csv", sc_clean[:600])
        sc_elites = [r for r in sc_clean if r["is_verified_elite"]]
        sc_div = diverse_by_pos(sc_clean, 10)

        print("\n" + "=" * 96)
        print(f"[Track {idx_t}] Scaffold {sc_pm.name} Top-10 Consensus Additions (1 per position)")
        print(f"{'Full Mutant':<28} {'Add':<7} {'Full(#)':<12} {'Quick(#)':<12} {'WT_Guard':<9} {'pLDDT':<6} {'Status'}")
        print("-" * 96)
        for r in sc_div:
            src = "tested_pos" if r["pos_seen_anywhere"] else "novel_pos"
            print(
                f"{r['full_mutant']:<28} {r['added_mut']:<7} "
                f"{r['full_ucb']:+6.3f}(#{r['full_rank']:<3}) {r['quick_ucb']:+6.3f}(#{r['quick_rank']:<3}) "
                f"{r['wt_guard']:+8.3f} {r['plddt']:<6.1f} {src}"
            )

        added_n = 0
        for r in sc_elites + sc_div:
            note = "verified_elite_partner" if r["is_verified_elite"] else f"consensus_top_pos{r['pos']}"
            n_mut = len(canonicalize_mutant(r["full_mutant"], wt_aa_seq).sites)
            if _add_short(r["full_mutant"], f"Track{idx_t}_{sc_pm.name}", n_mut, r["full_ucb"], r["quick_ucb"], r["wt_guard"], note):
                added_n += 1
                if added_n >= args.top_per_track:
                    break

    # Novel untested-position exploration track
    novel_pm = canonicalize_mutant(novel_scaffold, wt_aa_seq)
    novel_tag = novel_pm.name.replace(":", "_")
    novel_all = scan_scaffold_consensus(
        scorer, full_states, quick_states, novel_pm, wt_meta, tested_names,
        all_tested_positions, protected_positions, wt_full_mean, wt_quick_mean,
        verified_elites, args.ucb_beta, args.min_ca_dist,
    )
    novel_clean = sorted(
        [r for r in novel_all if (not r["pos_seen_anywhere"]) and (not r["clash_lt_5A"]) and r["plddt"] >= 75.0],
        key=lambda x: x["consensus_score"],
    )
    write_track_csv(out_dir / f"track_novel_on_{novel_tag}.csv", novel_clean[:600])
    novel_div = diverse_by_pos(novel_clean, 10)

    print("\n" + "=" * 96)
    print(f"[Novel Track] Scaffold {novel_pm.name} + Untested Positions Top-10")
    print(f"{'Full Mutant':<28} {'Add':<7} {'Full(#)':<12} {'Quick(#)':<12} {'WT_Guard':<9} {'pLDDT':<6} {'CA_Dist'}")
    print("-" * 96)
    for r in novel_div:
        d_s = f"{r['ca_dist_A']:.1f}A" if r["ca_dist_A"] is not None else "NA"
        print(
            f"{r['full_mutant']:<28} {r['added_mut']:<7} "
            f"{r['full_ucb']:+6.3f}(#{r['full_rank']:<3}) {r['quick_ucb']:+6.3f}(#{r['quick_rank']:<3}) "
            f"{r['wt_guard']:+8.3f} {r['plddt']:<6.1f} {d_s}"
        )

    added_nov = 0
    for r in novel_div:
        n_mut = len(canonicalize_mutant(r["full_mutant"], wt_aa_seq).sites)
        note = f"novel_pos(pos={r['pos']}, pLDDT={r['plddt']:.1f})"
        if _add_short(r["full_mutant"], f"Novel_{novel_pm.name}", n_mut, r["full_ucb"], r["quick_ucb"], r["wt_guard"], note):
            added_nov += 1
            if added_nov >= 3:
                break

    # Multi-site exact conditional likelihood track over verified elites + Top-2 novel additions
    novel_full_mean = compute_parent_delta_mean(scorer, full_states, novel_pm, wt_sa_seq, wt_aa_seq)
    novel_quick_mean = compute_parent_delta_mean(scorer, quick_states, novel_pm, wt_sa_seq, wt_aa_seq)
    novel_cond_mat = 0.5 * (novel_full_mean + novel_quick_mean)

    pool_tokens = list(elite_tokens)
    for r in novel_div[:2]:
        if r["added_mut"] not in pool_tokens:
            pool_tokens.append(r["added_mut"])
    pool_sites = [
        canonicalize_mutant(tok, wt_aa_seq).sites[0]
        for tok in pool_tokens
        if len(canonicalize_mutant(tok, wt_aa_seq).sites) == 1
    ]

    allowed_close_pairs = parse_allowed_close_pairs(args.allowed_close_pairs)
    combo_candidates: List[Tuple[ParsedMutant, float, float]] = []
    seen_combo = set(tested_names)
    novel_single_site = novel_pm.sites[0] if len(novel_pm.sites) == 1 else None

    for k in (2, 3, 4):
        for comb in itertools.combinations(pool_sites, k):
            positions = [s[0] for s in comb]
            if len(set(positions)) < k:
                continue
            if any((p + 1) in protected_positions for p in positions):
                continue

            clash = False
            min_d = 999.0
            for i in range(k):
                for j in range(i + 1, k):
                    p_i, p_j = positions[i], positions[j]
                    pair_key = (min(p_i, p_j), max(p_i, p_j))
                    d = compute_ca_distance(ca_coords, p_i, p_j)
                    if d is not None and pair_key not in allowed_close_pairs:
                        min_d = min(min_d, d)
                        if d < args.min_ca_dist:
                            clash = True
                            break
                if clash:
                    break
            if clash:
                continue

            sorted_sites = tuple(sorted(comb, key=lambda x: x[0]))
            cname = ":".join(f"{s[2]}{s[0] + 1}{AA20[s[1]]}" for s in sorted_sites)
            if cname in seen_combo:
                continue
            seen_combo.add(cname)

            if novel_single_site is not None and any(
                s[0] == novel_single_site[0] and s[1] == novel_single_site[1] for s in sorted_sites
            ):
                p0_sc, a_sc, _ = novel_single_site
                pre_score = float(wt_guard_mat[p0_sc, a_sc]) + sum(
                    float(novel_cond_mat[s[0], s[1]]) for s in sorted_sites if s[0] != p0_sc
                )
            else:
                pre_score = sum(float(wt_guard_mat[s[0], s[1]]) for s in sorted_sites)

            combo_candidates.append((ParsedMutant(name=cname, sites=sorted_sites, is_wt=False), min_d, pre_score))

    combo_candidates.sort(key=lambda x: -x[2])
    eval_pool = combo_candidates[:80]

    combo_rows: List[dict] = []
    for c_pm, min_d, pre_sc in eval_pool:
        f_scores = []
        for st in full_states:
            scorer.load_lora_state(st)
            f_scores.append(scorer.score_conditional_multi(wt_sa_seq, wt_aa_seq, c_pm.sites))
        q_scores = []
        for st in quick_states:
            scorer.load_lora_state(st)
            q_scores.append(scorer.score_conditional_multi(wt_sa_seq, wt_aa_seq, c_pm.sites))

        f_mu, f_sd = float(np.mean(f_scores)), float(np.std(f_scores))
        q_mu, q_sd = float(np.mean(q_scores)), float(np.std(q_scores))
        wt_add = sum(float(wt_guard_mat[s[0], s[1]]) for s in c_pm.sites)
        combo_rows.append({
            "mutant": c_pm.name,
            "order": len(c_pm.sites),
            "min_pair_ca_A": min_d,
            "full_mean": f_mu,
            "full_ucb": f_mu + args.ucb_beta * f_sd,
            "quick_mean": q_mu,
            "quick_ucb": q_mu + args.ucb_beta * q_sd,
            "wt_guard": wt_add,
            "pre_score": pre_sc,
        })

    combo_rows.sort(key=lambda r: -r["full_ucb"])
    for idx, r in enumerate(combo_rows, start=1):
        r["full_rank"] = idx
    combo_rows.sort(key=lambda r: -r["quick_ucb"])
    for idx, r in enumerate(combo_rows, start=1):
        r["quick_rank"] = idx
        r["consensus_rank_val"] = 0.5 * r["full_rank"] + 0.5 * r["quick_rank"]
    combo_rows.sort(key=lambda r: r["consensus_rank_val"])

    with (out_dir / "track_multi_combos.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "consensus_rank", "full_rank", "quick_rank", "mutant", "num_mutations",
            "min_pair_ca_A", "full_ucb", "quick_ucb", "full_mean", "quick_mean", "wt_guard_sum",
        ])
        for idx, r in enumerate(combo_rows, start=1):
            d_s = f"{r['min_pair_ca_A']:.2f}" if r["min_pair_ca_A"] < 900 else "NA"
            w.writerow([
                idx, r["full_rank"], r["quick_rank"], r["mutant"], r["order"],
                d_s, f"{r['full_ucb']:.5f}", f"{r['quick_ucb']:.5f}",
                f"{r['full_mean']:.5f}", f"{r['quick_mean']:.5f}", f"{r['wt_guard']:.5f}",
            ])

    print("\n" + "=" * 96)
    print("[Multi-Combo Track] Exact Bidirectional Path-Conditional Consensus Top-10")
    print(f"{'Full Mutant':<30} {'Order':<5} {'Full(#)':<12} {'Quick(#)':<12} {'WT_Sum':<8} {'MinCA'}")
    print("-" * 96)
    for r in combo_rows[:10]:
        d_s = f"{r['min_pair_ca_A']:.1f}A" if r["min_pair_ca_A"] < 900 else "NA"
        print(
            f"{r['mutant']:<30} {r['order']:<5} "
            f"{r['full_ucb']:+6.3f}(#{r['full_rank']:<3}) {r['quick_ucb']:+6.3f}(#{r['quick_rank']:<3}) "
            f"{r['wt_guard']:+7.3f} {d_s}"
        )

    added_c = 0
    for r in combo_rows:
        note = f"{r['order']}-mut_conditional_consensus"
        if _add_short(r["mutant"], "MultiCombo", r["order"], r["full_ucb"], r["quick_ucb"], r["wt_guard"], note):
            added_c += 1
            if added_c >= 3:
                break

    with (out_dir / "next_round_synthesis_shortlist.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["priority", "mutant", "track", "num_mutations", "full_ucb", "quick_ucb", "wt_guard", "rationale"])
        for idx, r in enumerate(shortlist, start=1):
            w.writerow([
                idx, r["mutant"], r["track"], r["num_mutations"],
                f"{r['full_ucb']:.5f}", f"{r['quick_ucb']:.5f}", f"{r['wt_guard']:.5f}", r["rationale"],
            ])

    summary = {
        "train_csv": str(args.csv),
        "track_scaffolds": track_scaffolds,
        "novel_scaffold": novel_pm.name,
        "batches": {bg.batch_id: {"parent": bg.parent_pm.name, "n": len(bg.mutants)} for bg in dataset.batches},
        "unique_tested_variants": len(tested_names),
        "all_tested_positions_1based": sorted(all_tested_positions),
        "quick_T_star": t_quick,
        "quick_mccv5": cv_quick,
        "full_fsfp_T_star": t_full,
        "full_fsfp_mccv5": cv_full,
        "ensemble_size": args.ensemble_size,
        "ensemble_sha256": {
            "quick": sha256_file(quick_pt),
            "full_fsfp": sha256_file(full_pt),
        },
        "shortlist_count": len(shortlist),
    }
    (out_dir / "design_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[Done] All tables and cached weights written to {out_dir}/")


if __name__ == "__main__":
    main()
