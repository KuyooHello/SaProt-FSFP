#!/usr/bin/env python3
"""
Universal Scaffold-Conditioned Round-4 Scanner (e.g. --scaffold A18V).
Reuses optimal T* from outputs_full & outputs_quick (caches LoRA weights to
lora_ensemble.pt for instant future scans), scores all A18V + 1 doubles and
A18V + 2 elite triples across both Full_FSFP and Quick ensembles, and reports
epistasis shift Score(X | scaffold) - Score(X | WT).
"""

import argparse
import csv
import itertools
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
    load_aux_tasks,
    min_ca_distance_to_set,
    parse_protected_positions,
    run_fomaml_meta_training,
    scan_single_on_parent,
    set_seed,
)


def get_or_train_ensemble(
    scorer: SaProtScorer,
    zero_lora_state: List[torch.Tensor],
    dataset: MultiBatchParentDataset,
    parent_encs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    wt_sa_seq: str,
    wt_aa_seq: str,
    model_dir: Path,
    is_meta: bool,
    args: argparse.Namespace,
) -> List[List[torch.Tensor]]:
    """Load cached LoRA ensemble or train using optimal T* saved in run_summary.json."""
    cache_path = model_dir / "lora_ensemble.pt"
    csv_mtime = Path(args.csv).stat().st_mtime
    if cache_path.exists() and cache_path.stat().st_mtime >= csv_mtime:
        print(f"[Cache] Loading saved LoRA ensemble from {cache_path}")
        raw = torch.load(cache_path, map_location=scorer.device)
        return [[t.to(scorer.device, dtype=p.dtype) for t, p in zip(st, scorer.lora_params)] for st in raw]
    elif cache_path.exists():
        print(f"[Cache] Wet-lab CSV is newer than {cache_path}; retraining ensemble to stay consistent.")

    summary_path = model_dir / "run_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}. Run step2_train_and_predict_fsfp.py first.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    target_steps = int(summary["optimal_transfer_steps_T_star"])
    n_seeds = int(summary.get("ensemble_size", 5))

    set_seed(args.seed)
    scorer.load_lora_state(zero_lora_state)

    if is_meta:
        aux_tasks = load_aux_tasks(
            scorer,
            wt_sa_seq,
            wt_aa_seq,
            Path(args.aux_dms_dir) if args.aux_dms_dir else None,
            Path(args.gemme_csv) if args.gemme_csv else None,
            args.min_aux_rows,
        )
        if not aux_tasks:
            raise RuntimeError(f"{model_dir} requires auxiliary tasks (--aux_dms_dir / --gemme_csv).")
        init_state = run_fomaml_meta_training(scorer, aux_tasks, dataset, parent_encs, args)
        opt_label = f"SGD(lr={args.inner_lr})"
    else:
        init_state = [t.detach().clone() for t in zero_lora_state]
        opt_label = f"Adam(lr={args.transfer_lr})"

    print(f"[Train] Building {n_seeds}-seed ensemble for '{model_dir.name}' ({opt_label}, T*={target_steps})...")
    full_map = {bg.batch_id: list(range(len(bg.mutants))) for bg in dataset.batches}
    states: List[List[torch.Tensor]] = []
    for ens_i in range(n_seeds):
        rng = random.Random(args.seed + ens_i * 777)
        scorer.load_lora_state(init_state)
        opt = (
            torch.optim.SGD(scorer.lora_params, lr=args.inner_lr)
            if is_meta
            else torch.optim.Adam(scorer.lora_params, lr=args.transfer_lr)
        )
        for _ in range(target_steps):
            opt.zero_grad()
            loss = compute_multibatch_loss(scorer, dataset, parent_encs, full_map, args.list_n, args.batch_m, rng)
            loss.backward()
            opt.step()
        states.append(scorer.clone_lora_state())

    torch.save([[t.cpu() for t in st] for st in states], cache_path)
    print(f"[Cache] Saved ensemble weights -> {cache_path} (future scaffold scans will take ~2s)")
    return states


def compute_parent_delta_stack(
    scorer: SaProtScorer,
    ensemble_states: List[List[torch.Tensor]],
    parent_pm: ParsedMutant,
    wt_sa_seq: str,
    wt_aa_seq: str,
) -> np.ndarray:
    """Compute [K, L, 20] Eq.(8) score matrix on a given parent scaffold."""
    p_sa, p_aa = apply_parent_to_seq(wt_sa_seq, wt_aa_seq, parent_pm)
    p_ids, p_mask, p_idxs = scorer.encode_seq(p_sa, p_aa)
    stack = []
    scorer.model.eval()
    with torch.no_grad():
        for st in ensemble_states:
            scorer.load_lora_state(st)
            stack.append(scorer.compute_delta_matrix(p_ids, p_mask, p_idxs).cpu().numpy())
    return np.stack(stack, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Conditioned scan on any chosen mutant scaffold (e.g. A18V).")
    parser.add_argument("--scaffold", required=True, help="Target mutant scaffold, e.g. 'A18V' or 'T73A:A18V'.")
    parser.add_argument("--wt_json", default="prepared_wt.json")
    parser.add_argument("--csv", default="examples/toy_multibatch_assays.csv")
    parser.add_argument("--model_name", default="westlake-repl/SaProt_650M_PDB")
    parser.add_argument("--aux_dms_dir", default="")
    parser.add_argument("--gemme_csv", default="")
    parser.add_argument("--full_dir", default="outputs_full")
    parser.add_argument("--quick_dir", default="outputs_quick")
    parser.add_argument("--out_dir", default="outputs_scaffold")

    # Match step2 defaults for deterministic replay
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--list_n", type=int, default=4)
    parser.add_argument("--batch_m", type=int, default=8)
    parser.add_argument("--aux_list_n", type=int, default=16)
    parser.add_argument("--aux_batch_m", type=int, default=8)
    parser.add_argument("--inner_steps", type=int, default=5)
    parser.add_argument("--inner_lr", type=float, default=5e-3)
    parser.add_argument("--meta_lr", type=float, default=1e-4)
    parser.add_argument("--transfer_lr", type=float, default=1e-4)
    parser.add_argument("--max_meta_steps", type=int, default=150)
    parser.add_argument("--meta_patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--protected_positions", default=DEFAULT_PROTECTED_POSITIONS)
    parser.add_argument(
        "--verified_elites",
        default="",
        help="Previously tested key substitutions to evaluate directly on top of --scaffold.",
    )
    parser.add_argument(
        "--triple_pool",
        default="",
        help="Pool of beneficial sites to pair with --scaffold into 3-mutant candidates.",
    )
    parser.add_argument("--min_ca_dist", type=float, default=5.0)
    parser.add_argument("--ucb_beta", type=float, default=0.5)
    parser.add_argument("--max_per_pos", type=int, default=2)
    parser.add_argument("--min_aux_rows", type=int, default=40)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wt_meta = json.loads(Path(args.wt_json).read_text(encoding="utf-8"))
    wt_aa_seq, wt_sa_seq = wt_meta["aa_seq"], wt_meta["sa_seq"]
    ca_coords = wt_meta["ca_coords"]

    scaffold_pm = canonicalize_mutant(args.scaffold, wt_aa_seq)
    if scaffold_pm.is_wt:
        raise ValueError("Please provide a non-WT mutant scaffold such as 'A18V'.")
    tag = scaffold_pm.name.replace(":", "_")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    scorer = SaProtScorer(args.model_name, device=device, dtype=dtype, lora_r=args.lora_r, lora_alpha=args.lora_alpha)
    zero_lora_state = scorer.clone_lora_state()

    dataset = MultiBatchParentDataset(Path(args.csv), wt_sa_seq, wt_aa_seq, device=device, seed=args.seed)
    parent_encs = dataset.unique_parent_encodings(scorer)

    full_states = get_or_train_ensemble(
        scorer, zero_lora_state, dataset, parent_encs, wt_sa_seq, wt_aa_seq,
        Path(args.full_dir), is_meta=True, args=args,
    )
    quick_states = get_or_train_ensemble(
        scorer, zero_lora_state, dataset, parent_encs, wt_sa_seq, wt_aa_seq,
        Path(args.quick_dir), is_meta=False, args=args,
    )

    protected = parse_protected_positions(args.protected_positions)
    tested_names = set(dataset.all_tested_mutants.keys())
    tested_single_pos = {m.sites[0][0] + 1 for m in dataset.all_tested_mutants.values() if len(m.sites) == 1}
    verified_tokens = [x.strip() for x in args.verified_elites.split(",") if x.strip()]
    if not verified_tokens:
        verified_tokens = sorted(dataset.positive_singles.keys())
    verified_set = {canonicalize_mutant(x, wt_aa_seq).name for x in verified_tokens}

    # 1. Scan all scaffold + 1 additions using BOTH Full_FSFP and Quick
    full_all, _ = scan_single_on_parent(
        scorer, full_states, scaffold_pm, wt_meta, tested_names, tested_single_pos,
        protected, args.ucb_beta, args.max_per_pos,
    )
    quick_all, _ = scan_single_on_parent(
        scorer, quick_states, scaffold_pm, wt_meta, tested_names, tested_single_pos,
        protected, args.ucb_beta, args.max_per_pos,
    )

    # Also compute WT-conditioned Full_FSFP deltas for epistasis shift diagnosis: Score(X | scaffold) - Score(X | WT)
    wt_pm = ParsedMutant(name="WT", sites=(), is_wt=True)
    wt_full_mean = compute_parent_delta_stack(scorer, full_states, wt_pm, wt_sa_seq, wt_aa_seq).mean(axis=0)
    wt_quick_mean = compute_parent_delta_stack(scorer, quick_states, wt_pm, wt_sa_seq, wt_aa_seq).mean(axis=0)

    quick_map = {r["full_mutant"]: (rank_i, r) for rank_i, r in enumerate(quick_all, start=1)}
    merged_doubles = []
    for full_rank, fr in enumerate(full_all, start=1):
        fm = fr["full_mutant"]
        qr, qrow = quick_map[fm]
        pos0, aa_idx = fr["pos0"], fr["aa_idx"]
        epi_full = fr["mean_score"] - float(wt_full_mean[pos0, aa_idx])
        epi_quick = qrow["mean_score"] - float(wt_quick_mean[pos0, aa_idx])
        d_ca = fr["min_ca_to_parent"]
        clash = (d_ca is not None and d_ca < args.min_ca_dist)
        merged_doubles.append({
            "added_mut": fr["added_mut"],
            "full_mutant": fm,
            "pos": fr["pos"],
            "pos_status": fr["pos_status"],
            "is_verified_elite": fr["added_mut"] in verified_set,
            "plddt": fr["plddt"],
            "ca_dist_A": d_ca,
            "clash": clash,
            "full_rank": full_rank,
            "quick_rank": qr,
            "avg_rank": 0.5 * (full_rank + qr),
            "full_ucb": fr["ucb_score"],
            "quick_ucb": qrow["ucb_score"],
            "epi_shift_full": epi_full,
            "epi_shift_quick": epi_quick,
        })

    doubles_csv = out_dir / f"scaffold_{tag}_plus_1_doubles.csv"
    with doubles_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "full_rank", "quick_rank", "added_mut", "full_mutant", "pos", "pos_status",
            "is_verified_elite", "plddt", "ca_dist_to_scaffold_A", "clash_lt_5A",
            "full_ucb", "quick_ucb", "epi_shift_full", "epi_shift_quick",
        ])
        for r in merged_doubles:
            w.writerow([
                r["full_rank"], r["quick_rank"], r["added_mut"], r["full_mutant"], r["pos"], r["pos_status"],
                r["is_verified_elite"], r["plddt"],
                f"{r['ca_dist_A']:.2f}" if r["ca_dist_A"] is not None else "NA",
                r["clash"], f"{r['full_ucb']:.5f}", f"{r['quick_ucb']:.5f}",
                f"{r['epi_shift_full']:+.5f}", f"{r['epi_shift_quick']:+.5f}",
            ])

    # Print formatted summaries in terminal
    print("\n" + "=" * 88)
    print(f"[Section A] Scaffold {scaffold_pm.name} + Verified Elite Sites (filtered <{args.min_ca_dist}A clash)")
    print(f"{'Full Mutant':<24} {'FullRk':<8} {'QuickRk':<8} {'Full_UCB':<10} {'Quick_UCB':<10} {'CA_Dist':<9} {'EpiShift(Full)'}")
    print("-" * 88)
    elite_doubles = [r for r in merged_doubles if r["is_verified_elite"] and not r["clash"]]
    for r in sorted(elite_doubles, key=lambda x: x["avg_rank"]):
        d_s = f"{r['ca_dist_A']:.1f}A" if r["ca_dist_A"] is not None else "NA"
        tag_s = " [Dual Consensus]" if (r["full_rank"] <= 30 or r["quick_rank"] <= 30) else ""
        print(f"{r['full_mutant']:<24} #{r['full_rank']:<7} #{r['quick_rank']:<7} {r['full_ucb']:<10.3f} {r['quick_ucb']:<10.3f} {d_s:<9} {r['epi_shift_full']:+.3f}{tag_s}")

    print("\n" + "=" * 88)
    print(f"[Section B] Scaffold {scaffold_pm.name} + Full-Protein Top-12 (1 per position, no clash)")
    print(f"{'Full Mutant':<24} {'FullRk':<8} {'QuickRk':<8} {'Full_UCB':<10} {'Quick_UCB':<10} {'pLDDT':<7} {'CA_Dist':<8} {'Source'}")
    print("-" * 88)
    non_clash = [r for r in merged_doubles if not r["clash"]]
    seen_p = set()
    shown = 0
    for r in sorted(non_clash, key=lambda x: (x["avg_rank"], x["full_rank"])):
        if r["pos"] in seen_p:
            continue
        seen_p.add(r["pos"])
        d_s = f"{r['ca_dist_A']:.1f}A" if r["ca_dist_A"] is not None else "NA"
        src = "tested_pos" if r["pos_status"] == "tested_pos" else "untested_pos"
        print(f"{r['full_mutant']:<24} #{r['full_rank']:<7} #{r['quick_rank']:<7} {r['full_ucb']:<10.3f} {r['quick_ucb']:<10.3f} {r['plddt']:<7.1f} {d_s:<8} {src}")
        shown += 1
        if shown >= 12:
            break

    # 2. Scaffold + 2 elite sites -> conditional multi-mutants across BOTH ensembles
    pool_tokens = [x.strip() for x in args.triple_pool.split(",") if x.strip()]
    if not pool_tokens:
        pool_tokens = list(verified_tokens)
        for r in sorted(non_clash, key=lambda x: (x["avg_rank"], x["full_rank"]))[:8]:
            if r["added_mut"] not in pool_tokens:
                pool_tokens.append(r["added_mut"])
    pool_sites = []
    scaffold_pos_set = {s[0] for s in scaffold_pm.sites}
    for tok in pool_tokens:
        pm = canonicalize_mutant(tok, wt_aa_seq)
        if len(pm.sites) == 1 and pm.sites[0][0] not in scaffold_pos_set:
            pool_sites.append(pm.sites[0])

    triple_cands = []
    for s1, s2 in itertools.combinations(pool_sites, 2):
        if s1[0] == s2[0]:
            continue
        all_sites = tuple(sorted(list(scaffold_pm.sites) + [s1, s2], key=lambda x: x[0]))
        positions = [x[0] for x in all_sites]
        if any((p + 1) in protected for p in positions):
            continue
        dists = [
            compute_ca_distance(ca_coords, positions[i], positions[j])
            for i in range(len(positions)) for j in range(i + 1, len(positions))
        ]
        valid_d = [d for d in dists if d is not None]
        min_d = min(valid_d) if valid_d else 999.0
        if min_d < args.min_ca_dist:
            continue
        cname = ":".join(f"{x[2]}{x[0]+1}{AA20[x[1]]}" for x in all_sites)
        if cname in tested_names:
            continue
        triple_cands.append((ParsedMutant(name=cname, sites=all_sites, is_wt=False), min_d))

    # Score all generated triples conditionally under both Full_FSFP and Quick
    triple_rows = []
    for t_pm, min_d in triple_cands:
        f_scores = []
        for st in full_states:
            scorer.load_lora_state(st)
            f_scores.append(scorer.score_conditional_multi(wt_sa_seq, wt_aa_seq, t_pm.sites))
        q_scores = []
        for st in quick_states:
            scorer.load_lora_state(st)
            q_scores.append(scorer.score_conditional_multi(wt_sa_seq, wt_aa_seq, t_pm.sites))
        f_mu, f_sd = float(np.mean(f_scores)), float(np.std(f_scores))
        q_mu, q_sd = float(np.mean(q_scores)), float(np.std(q_scores))
        triple_rows.append({
            "mutant": t_pm.name,
            "min_ca_A": min_d,
            "full_cond_ucb": f_mu + args.ucb_beta * f_sd,
            "quick_cond_ucb": q_mu + args.ucb_beta * q_sd,
            "full_mean": f_mu,
            "quick_mean": q_mu,
        })

    triple_rows.sort(key=lambda r: -r["full_cond_ucb"])
    for idx, r in enumerate(triple_rows, start=1):
        r["full_rank"] = idx
    triple_rows.sort(key=lambda r: -r["quick_cond_ucb"])
    for idx, r in enumerate(triple_rows, start=1):
        r["quick_rank"] = idx
        r["avg_rank"] = 0.5 * (r["full_rank"] + r["quick_rank"])

    triple_csv = out_dir / f"scaffold_{tag}_elite_triples.csv"
    with triple_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["full_rank", "quick_rank", "mutant", "min_pair_ca_A", "full_cond_ucb", "quick_cond_ucb", "full_mean", "quick_mean"])
        for r in sorted(triple_rows, key=lambda x: x["avg_rank"]):
            w.writerow([
                r["full_rank"], r["quick_rank"], r["mutant"], f"{r['min_ca_A']:.2f}",
                f"{r['full_cond_ucb']:.5f}", f"{r['quick_cond_ucb']:.5f}",
                f"{r['full_mean']:.5f}", f"{r['quick_mean']:.5f}",
            ])

    print("\n" + "=" * 88)
    print(f"[Section C] {scaffold_pm.name} + 2 Elite Sites Conditional Consensus Top-10")
    print(f"{'Multi-Mutant':<28} {'FullRk':<8} {'QuickRk':<8} {'Full_UCB':<10} {'Quick_UCB':<10} {'MinCA'}")
    print("-" * 88)
    for r in sorted(triple_rows, key=lambda x: x["avg_rank"])[:10]:
        print(f"{r['mutant']:<28} #{r['full_rank']:<7} #{r['quick_rank']:<7} {r['full_cond_ucb']:<10.3f} {r['quick_cond_ucb']:<10.3f} {r['min_ca_A']:.1f}A")

    print(f"\n[Done] Exported:\n  - {doubles_csv}\n  - {triple_csv}")


if __name__ == "__main__":
    main()

