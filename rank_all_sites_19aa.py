#!/usr/bin/env python3
"""Full-Protein L x 19 All-Site All-Mutation Landscape & AA-Bias Audit Tool.

Reuses already-trained ensembles (full_fsfp_ensemble.pt & quick_ensemble.pt)
in ~5-8 seconds with zero retraining, evaluates all 19 substitutions at all
requested positions (default: all L residues = L*19 mutations per scaffold)
across one or multiple scaffolds, audits global amino-acid overfitting drift,
and exports complete Excel-ready tables + Lx20 heatmap matrices.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from step2_train_and_predict_fsfp import (
    AA20,
    DEFAULT_PROTECTED_POSITIONS,
    ParsedMutant,
    SaProtScorer,
    apply_parent_to_seq,
    canonicalize_mutant,
    min_ca_distance_to_set,
    parse_protected_positions,
)

AA_TO_IDX = {c: i for i, c in enumerate(AA20)}


def parse_positions_spec(spec: str, length: int) -> List[int]:
    """Parse '18,35,52-55' or 'all' into sorted valid 1-based residue positions."""
    cleaned = spec.strip().lower()
    if cleaned == "all":
        return list(range(1, length + 1))
    out: List[int] = []
    seen: Set[int] = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            a, b = int(a_s), int(b_s)
            lo, hi = min(a, b), max(a, b)
            for p in range(lo, hi + 1):
                if 1 <= p <= length and p not in seen:
                    seen.add(p)
                    out.append(p)
        else:
            p = int(tok)
            if not (1 <= p <= length):
                raise ValueError(f"Position {p} out of bounds [1, {length}].")
            if p not in seen:
                seen.add(p)
                out.append(p)
    if not out:
        raise ValueError(f"No valid positions parsed from '{spec}'.")
    return out


def parse_scaffold_list(raw_scaffolds: str, wt_aa_seq: str) -> List[ParsedMutant]:
    """Parse comma-separated scaffolds (e.g. 'WT,A18V,D52A:A18V')."""
    out: List[ParsedMutant] = []
    for tok in raw_scaffolds.split(","):
        s = tok.strip()
        if not s:
            continue
        if s.upper() in ("WT", "WILDTYPE", "WILD_TYPE"):
            out.append(ParsedMutant(name="WT", sites=(), is_wt=True))
        else:
            out.append(canonicalize_mutant(s, wt_aa_seq))
    if not out:
        raise ValueError(f"No valid scaffold parsed from '{raw_scaffolds}'.")
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_ensemble_pair(model_dir: Path, full_path: Path, quick_path: Path) -> None:
    """Block mixing stale/new ensemble checkpoints if summary JSON records hashes."""
    summary_path = next((model_dir / n for n in ("epistasis_summary.json", "design_summary.json", "run_summary.json") if (model_dir / n).exists()), model_dir / "epistasis_summary.json")
    if not summary_path.exists():
        return
    meta = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    expected = meta.get("ensemble_sha256")
    if not isinstance(expected, dict):
        return
    for label, pth in (("quick", quick_path), ("full_fsfp", full_path)):
        exp_h = expected.get(label)
        if exp_h and sha256_file(pth) != exp_h:
            raise RuntimeError(
                f"Ensemble hash mismatch for {pth.name} vs {summary_path.name}; "
                "refusing to mix mismatched Quick/Full checkpoints. Re-run training cleanly."
            )


def load_ensemble_states(
    cache_path: Path, scorer: SaProtScorer
) -> List[List[torch.Tensor]]:
    """Load saved LoRA ensemble tensors onto scorer device with matching dtype."""
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Missing {cache_path}. Please run run_path_epistasis_design.py or run_multi_track_design.py first."
        )
    raw = torch.load(cache_path, map_location=scorer.device)
    return [
        [t.to(scorer.device, dtype=p.dtype) for t, p in zip(st, scorer.lora_params)]
        for st in raw
    ]


def compute_delta_stack(
    scorer: SaProtScorer,
    states: Sequence[Sequence[torch.Tensor]],
    p_ids: torch.Tensor,
    p_mask: torch.Tensor,
    p_aa_idxs: torch.Tensor,
) -> np.ndarray:
    """Evaluate [K, L, 20] log-odds matrices across ensemble states."""
    stack = []
    scorer.model.eval()
    with torch.no_grad():
        for st in states:
            scorer.load_lora_state(st)
            stack.append(scorer.compute_delta_matrix(p_ids, p_mask, p_aa_idxs).cpu().numpy())
    return np.stack(stack, axis=0)


def load_gemme_matrix(gemme_csv: Optional[Path], wt_aa_seq: str) -> Optional[np.ndarray]:
    """Load GEMME WT-relative scores into an [L, 20] matrix (0.0 at WT AA)."""
    if gemme_csv is None or not gemme_csv.exists():
        return None
    L = len(wt_aa_seq)
    mat = np.zeros((L, 20), dtype=np.float64)
    loaded = 0
    with gemme_csv.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mut = (row.get("mutant") or "").strip()
            val_s = (row.get("DMS_score") or row.get("score") or "").strip()
            if not mut or not val_s or len(mut) < 3:
                continue
            try:
                pos1 = int(mut[1:-1])
                mut_aa = mut[-1].upper()
                if 1 <= pos1 <= L and mut_aa in AA_TO_IDX:
                    mat[pos1 - 1, AA_TO_IDX[mut_aa]] = float(val_s)
                    loaded += 1
            except ValueError:
                continue
    return mat if loaded > 0 else None


def load_tested_lookup(csv_path: Optional[Path], wt_aa_seq: str) -> Dict[str, List[str]]:
    """Map canonical WT-relative mutant name -> list of observed batch annotations."""
    lookup: Dict[str, List[str]] = {}
    if csv_path is None or not csv_path.exists():
        return lookup
    with csv_path.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            mut_raw = (row.get("mutant") or "").strip()
            if not mut_raw:
                continue
            try:
                pm = canonicalize_mutant(mut_raw, wt_aa_seq)
            except Exception:
                continue
            bid = (row.get("batch_id") or "").strip()
            mtype = (row.get("metric_type") or "").strip()
            raw_s = (row.get("raw_score") or "").strip()
            tag = f"{bid}:{mtype}={raw_s}" if mtype == "rank" else f"{bid}:{raw_s}"
            if mtype == "value_low":
                tag = f"{bid}:low={raw_s}"
            lookup.setdefault(pm.name, []).append(tag)
    return lookup


def build_variant_name(
    scaffold_pm: ParsedMutant, pos0: int, mut_aa: str, wt_aa_seq: str
) -> str:
    """Build canonical WT-relative mutant name after replacing residue pos0 on scaffold_pm."""
    site_map: Dict[int, str] = {s[0]: AA20[s[1]] for s in scaffold_pm.sites}
    if mut_aa == wt_aa_seq[pos0]:
        site_map.pop(pos0, None)
    else:
        site_map[pos0] = mut_aa
    if not site_map:
        return "WT"
    tokens = [f"{wt_aa_seq[p]}{p + 1}{aa}" for p, aa in sorted(site_map.items())]
    return ":".join(tokens)


def ranks_desc(values: Sequence[float]) -> List[int]:
    """Convert higher-is-better values to 1-based descending ranks."""
    order = sorted(range(len(values)), key=lambda i: -float(values[i]))
    out = [0] * len(values)
    for rk, idx in enumerate(order, start=1):
        out[idx] = rk
    return out


ALL_MUT_HEADER = [
    "global_rank", "pos", "site_rank", "step_from_scaffold", "full_mutant",
    "wt_aa", "scaffold_aa", "mut_aa",
    "full_ucb", "g_full", "r_full",
    "quick_ucb", "g_quick", "r_quick",
    "debiased_score", "g_debiased", "r_debiased",
    "zeroshot", "evol_score", "r_evol",
    "plddt", "ca_dist_to_scaffold_A", "is_protected_catalytic",
    "tested_history", "judgment",
]


def row_to_all_mut_list(c: dict) -> List[object]:
    """Serialize one mutation dict into ALL_MUT_HEADER column order."""
    d_s = f"{c['ca_dist_A']:.2f}" if c["ca_dist_A"] is not None else "NA"
    return [
        c["global_rank"], c["pos"], c["site_rank"], c["step_from_scaffold"], c["full_mutant"],
        c["wt_aa"], c["scaffold_aa"], c["mut_aa"],
        round(c["full_ucb"], 5), c["g_full"], c["r_full"],
        round(c["quick_ucb"], 5), c["g_quick"], c["r_quick"],
        round(c["debiased"], 5), c["g_deb"], c["r_deb"],
        round(c["zeroshot"], 5), round(c["evol"], 5), c["r_evol"],
        round(c["plddt"], 1), d_s, c["is_protected"],
        c["tested_tags"], c["judgment"],
    ]


def write_csv_rows(path: Path, header: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    """Write UTF-8-BOM CSV for clean Excel compatibility on Windows/macOS."""
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def write_heatmap_csv(
    path: Path,
    matrix: np.ndarray,
    wt_aa_seq: str,
    p_aa: str,
    plddts: Sequence[float],
    positions: Sequence[int],
) -> None:
    """Write [num_pos x 20] matrix CSV (0.0 at scaffold_aa)."""
    header = ["pos", "wt_aa", "scaffold_aa", "plddt"] + list(AA20)
    rows: List[List[object]] = []
    for pos1 in positions:
        pos0 = pos1 - 1
        row: List[object] = [pos1, wt_aa_seq[pos0], p_aa[pos0], round(float(plddts[pos0]), 1)]
        for a_idx in range(20):
            val = 0.0 if AA20[a_idx] == p_aa[pos0] else float(matrix[pos0, a_idx])
            row.append(round(val, 5))
        rows.append(row)
    write_csv_rows(path, header, rows)


def try_export_xlsx(
    xlsx_path: Path,
    summary_header: Sequence[str],
    summary_rows: Sequence[Sequence[object]],
    global_rows: Sequence[Sequence[object]],
    bypos_rows: Sequence[Sequence[object]],
    deb_mat: np.ndarray,
    wt_aa_seq: str,
    p_aa: str,
    plddts: Sequence[float],
    positions: Sequence[int],
) -> bool:
    """Optionally export multi-sheet Excel workbook if openpyxl is installed."""
    try:
        import openpyxl  # type: ignore
    except ImportError:
        return False

    wb = openpyxl.Workbook()
    ws_sum = wb.active
    ws_sum.title = "PerPos_Summary"
    ws_sum.append(list(summary_header))
    for r in summary_rows:
        ws_sum.append(list(r))

    ws_glob = wb.create_sheet("Global_Ranked")
    ws_glob.append(ALL_MUT_HEADER)
    for r in global_rows:
        ws_glob.append(list(r))

    ws_pos = wb.create_sheet("ByPos_AllMutants")
    ws_pos.append(ALL_MUT_HEADER)
    for r in bypos_rows:
        ws_pos.append(list(r))

    ws_mat = wb.create_sheet("Matrix_Lx20_Debiased")
    ws_mat.append(["pos", "wt_aa", "scaffold_aa", "plddt"] + list(AA20))
    for pos1 in positions:
        pos0 = pos1 - 1
        row: List[object] = [pos1, wt_aa_seq[pos0], p_aa[pos0], round(float(plddts[pos0]), 1)]
        for a_idx in range(20):
            val = 0.0 if AA20[a_idx] == p_aa[pos0] else round(float(deb_mat[pos0, a_idx]), 5)
            row.append(val)
        ws_mat.append(row)

    wb.save(xlsx_path)
    return True


def evaluate_scaffold(
    scorer: SaProtScorer,
    pretrained_state: Sequence[torch.Tensor],
    full_states: Sequence[Sequence[torch.Tensor]],
    quick_states: Sequence[Sequence[torch.Tensor]],
    scaffold_pm: ParsedMutant,
    wt_meta: dict,
    target_positions: Sequence[int],
    protected: Set[int],
    tested_lookup: Dict[str, List[str]],
    gemme_wt: Optional[np.ndarray],
    ucb_beta: float,
    out_root: Path,
    print_all: bool,
) -> Path:
    """Evaluate all requested positions x 19 substitutions on one scaffold and export all tables."""
    wt_aa_seq: str = wt_meta["aa_seq"]
    wt_sa_seq: str = wt_meta["sa_seq"]
    ca_coords = wt_meta["ca_coords"]
    plddts = wt_meta["plddt"]
    L = len(wt_aa_seq)

    p_sa, p_aa = apply_parent_to_seq(wt_sa_seq, wt_aa_seq, scaffold_pm)
    p_ids, p_mask, p_aa_idxs = scorer.encode_seq(p_sa, p_aa)

    zs_mat = compute_delta_stack(scorer, [pretrained_state], p_ids, p_mask, p_aa_idxs)[0]
    full_stack = compute_delta_stack(scorer, full_states, p_ids, p_mask, p_aa_idxs)
    quick_stack = compute_delta_stack(scorer, quick_states, p_ids, p_mask, p_aa_idxs)

    full_mean = full_stack.mean(axis=0)
    full_ucb_mat = full_mean + ucb_beta * full_stack.std(axis=0)
    quick_mean = quick_stack.mean(axis=0)
    quick_ucb_mat = quick_mean + ucb_beta * quick_stack.std(axis=0)

    # Global amino-acid drift audit across all L non-parent residues
    non_self_mask = np.ones((L, 20), dtype=bool)
    for pos0 in range(L):
        non_self_mask[pos0, AA_TO_IDX[p_aa[pos0]]] = False

    full_aa_shift = np.zeros(20, dtype=np.float64)
    quick_aa_shift = np.zeros(20, dtype=np.float64)
    for a_idx in range(20):
        m = non_self_mask[:, a_idx]
        full_aa_shift[a_idx] = float((full_mean[m, a_idx] - zs_mat[m, a_idx]).mean())
        quick_aa_shift[a_idx] = float((quick_mean[m, a_idx] - zs_mat[m, a_idx]).mean())

    debiased_mat = (
        0.5 * (full_mean - full_aa_shift[None, :])
        + 0.5 * (quick_mean - quick_aa_shift[None, :])
    )

    f_sorted = sorted([(full_aa_shift[i], AA20[i]) for i in range(20)], key=lambda x: -x[0])
    q_sorted = sorted([(quick_aa_shift[i], AA20[i]) for i in range(20)], key=lambda x: -x[0])

    print("\n" + "=" * 100)
    print(f"[Overfitting / Global AA-Bias Audit] Scaffold = {scaffold_pm.name} (evaluating {len(target_positions)} sites x 19 = {len(target_positions) * 19} mutations)")
    print(
        "  Full_FSFP high-bias Top4: "
        + ", ".join(f"->{aa}({v:+.3f})" for v, aa in f_sorted[:4])
        + " | low-bias Top3: "
        + ", ".join(f"->{aa}({v:+.3f})" for v, aa in f_sorted[-3:])
    )
    print(
        "  Quick     high-bias Top4: "
        + ", ".join(f"->{aa}({v:+.3f})" for v, aa in q_sorted[:4])
        + " | low-bias Top3: "
        + ", ".join(f"->{aa}({v:+.3f})" for v, aa in q_sorted[-3:])
    )
    print("=" * 100)

    parent_pos0s = [s[0] for s in scaffold_pm.sites]
    all_rows: List[dict] = []
    by_pos_cands: Dict[int, List[dict]] = {}

    for pos1 in target_positions:
        pos0 = pos1 - 1
        wt_aa = wt_aa_seq[pos0]
        cur_aa = p_aa[pos0]
        cur_aa_idx = AA_TO_IDX[cur_aa]
        plddt = float(plddts[pos0])
        other_parent_pos = [p for p in parent_pos0s if p != pos0]
        d_ca = min_ca_distance_to_set(ca_coords, pos0, other_parent_pos) if other_parent_pos else None
        is_prot = pos1 in protected

        cands: List[dict] = []
        for a_idx, mut_aa in enumerate(AA20):
            if mut_aa == cur_aa:
                continue
            step_str = f"{cur_aa}{pos1}{mut_aa}"
            full_mut_name = build_variant_name(scaffold_pm, pos0, mut_aa, wt_aa_seq)
            evol_val = (
                float(gemme_wt[pos0, a_idx] - gemme_wt[pos0, cur_aa_idx])
                if gemme_wt is not None
                else float(zs_mat[pos0, a_idx])
            )
            cands.append({
                "pos": pos1,
                "wt_aa": wt_aa,
                "scaffold_aa": cur_aa,
                "mut_aa": mut_aa,
                "step_from_scaffold": step_str,
                "full_mutant": full_mut_name,
                "full_ucb": float(full_ucb_mat[pos0, a_idx]),
                "quick_ucb": float(quick_ucb_mat[pos0, a_idx]),
                "debiased": float(debiased_mat[pos0, a_idx]),
                "zeroshot": float(zs_mat[pos0, a_idx]),
                "evol": evol_val,
                "plddt": plddt,
                "ca_dist_A": d_ca,
                "is_protected": is_prot,
                "tested_tags": "|".join(tested_lookup.get(full_mut_name, [])),
            })

        rf = ranks_desc([c["full_ucb"] for c in cands])
        rq = ranks_desc([c["quick_ucb"] for c in cands])
        rd = ranks_desc([c["debiased"] for c in cands])
        re_ = ranks_desc([c["evol"] for c in cands])

        for i, c in enumerate(cands):
            c["r_full"] = rf[i]
            c["r_quick"] = rq[i]
            c["r_deb"] = rd[i]
            c["r_evol"] = re_[i]
            c["site_consensus"] = 0.35 * rf[i] + 0.25 * rq[i] + 0.25 * rd[i] + 0.15 * re_[i]

            tags: List[str] = []
            if is_prot:
                tags.append("[Protected]")
            if c["tested_tags"]:
                tags.append(f"[Tested:{c['tested_tags']}]")
            if rf[i] <= 4 and rq[i] <= 5 and rd[i] <= 4 and c["full_ucb"] > 0:
                tags.append("[Strong Debiased Consensus]")
            elif (rf[i] <= 3 or rq[i] <= 3) and rd[i] >= 8:
                tags.append("[Potential Global AA-Bias]")
            elif c["full_ucb"] > 0 and c["quick_ucb"] > 0:
                tags.append("[Dual-Positive]")
            else:
                tags.append("[Suboptimal]")
            c["judgment"] = " ".join(tags)

        cands.sort(key=lambda x: (x["site_consensus"], -x["debiased"]))
        for rk, c in enumerate(cands, start=1):
            c["site_rank"] = rk
        by_pos_cands[pos1] = cands
        all_rows.extend(cands)

    # Whole-protein global ranks across all evaluated mutations (e.g. N)
    gf = ranks_desc([c["full_ucb"] for c in all_rows])
    gq = ranks_desc([c["quick_ucb"] for c in all_rows])
    gd = ranks_desc([c["debiased"] for c in all_rows])
    ge = ranks_desc([c["evol"] for c in all_rows])
    for i, c in enumerate(all_rows):
        c["g_full"] = gf[i]
        c["g_quick"] = gq[i]
        c["g_deb"] = gd[i]
        c["g_evol"] = ge[i]
        c["global_consensus"] = 0.35 * gf[i] + 0.25 * gq[i] + 0.25 * gd[i] + 0.15 * ge[i]

    rows_global_sorted = sorted(all_rows, key=lambda x: (x["global_consensus"], -x["debiased"]))
    for rk, c in enumerate(rows_global_sorted, start=1):
        c["global_rank"] = rk

    rows_bypos_sorted: List[dict] = []
    summary_rows: List[List[object]] = []
    pos_hotspot_records: List[dict] = []

    for pos1 in target_positions:
        cands = by_pos_cands[pos1]
        rows_bypos_sorted.extend(cands)
        best = cands[0]
        n_dual_pos = sum(1 for c in cands if c["full_ucb"] > 0 and c["quick_ucb"] > 0)
        d_s = f"{best['ca_dist_A']:.2f}" if best["ca_dist_A"] is not None else "NA"
        top5_s = " > ".join(f"{c['mut_aa']}({c['debiased']:+.2f})" for c in cands[:5])
        all19_s = " > ".join(f"{c['mut_aa']}({c['debiased']:+.2f})" for c in cands)
        summary_rows.append([
            pos1, best["wt_aa"], best["scaffold_aa"], round(best["plddt"], 1), d_s,
            best["is_protected"], n_dual_pos, best["mut_aa"], best["full_mutant"],
            best["global_rank"], round(best["full_ucb"], 5), round(best["quick_ucb"], 5),
            round(best["debiased"], 5), top5_s, all19_s,
        ])
        pos_hotspot_records.append({
            "pos": pos1,
            "wt_aa": best["wt_aa"],
            "scaffold_aa": best["scaffold_aa"],
            "plddt": best["plddt"],
            "is_protected": best["is_protected"],
            "n_dual_pos": n_dual_pos,
            "best": best,
            "top5_s": top5_s,
        })

    # Export files
    scaff_tag = scaffold_pm.name.replace(":", "_")
    scaff_dir = out_root / scaff_tag
    scaff_dir.mkdir(parents=True, exist_ok=True)

    summary_header = [
        "pos", "wt_aa", "scaffold_aa", "plddt", "ca_dist_to_scaffold_A",
        "is_protected_catalytic", "num_dual_positive_AAs", "best_mut_aa", "best_full_mutant",
        "best_global_rank", "best_full_ucb", "best_quick_ucb", "best_debiased",
        "top5_AAs_ranked", "all19_AAs_ordered",
    ]
    global_csv_rows = [row_to_all_mut_list(c) for c in rows_global_sorted]
    bypos_csv_rows = [row_to_all_mut_list(c) for c in rows_bypos_sorted]

    write_csv_rows(scaff_dir / "1_per_position_summary.csv", summary_header, summary_rows)
    write_csv_rows(scaff_dir / "2_all_mutants_global_ranked.csv", ALL_MUT_HEADER, global_csv_rows)
    write_csv_rows(scaff_dir / "3_all_mutants_by_position.csv", ALL_MUT_HEADER, bypos_csv_rows)
    write_heatmap_csv(scaff_dir / "4_heatmap_matrix_Lx20_debiased.csv", debiased_mat, wt_aa_seq, p_aa, plddts, target_positions)
    write_heatmap_csv(scaff_dir / "5_heatmap_matrix_Lx20_full_ucb.csv", full_ucb_mat, wt_aa_seq, p_aa, plddts, target_positions)

    xlsx_path = scaff_dir / f"all_{len(all_rows)}_landscape_{scaff_tag}.xlsx"
    xlsx_ok = try_export_xlsx(
        xlsx_path, summary_header, summary_rows, global_csv_rows, bypos_csv_rows,
        debiased_mat, wt_aa_seq, p_aa, plddts, target_positions,
    )

    # Concise terminal readout (or full per-site printout if <=15 sites or --print_all)
    if len(target_positions) <= 15 or print_all:
        evol_col = "GEMME" if gemme_wt is not None else "Evol"
        for pos1 in target_positions:
            cands = by_pos_cands[pos1]
            c0 = cands[0]
            d_str = f"{c0['ca_dist_A']:.1f}A" if c0["ca_dist_A"] is not None else "NA"
            prot_warn = " [PROTECTED SITE]" if c0["is_protected"] else ""
            print(f"\n>>> Site {pos1} (WT={c0['wt_aa']}, Scaffold={c0['scaffold_aa']}, pLDDT={c0['plddt']:.1f}, CA_dist={d_str}){prot_warn}")
            print(
                f"{'Pos':>3} {'Glob':>5} {'Step':<7} {'FullMutant':<25} {'Full_UCB(r)':<13} "
                f"{'Quick_UCB(r)':<14} {'Debiased(r)':<12} {'ZS':>6} {evol_col:>6}  {'Diagnosis'}"
            )
            print("-" * 114)
            for c in cands:
                f_s = f"{c['full_ucb']:+6.3f}(#{c['r_full']:<2})"
                q_s = f"{c['quick_ucb']:+6.3f}(#{c['r_quick']:<2})"
                d_s = f"{c['debiased']:+6.3f}(#{c['r_deb']:<2})"
                print(
                    f"{c['site_rank']:>3} {c['global_rank']:>5} {c['step_from_scaffold']:<7} {c['full_mutant']:<25} "
                    f"{f_s:<13} {q_s:<14} {d_s:<12} {c['zeroshot']:>+6.2f} {c['evol']:>+6.2f}  {c['judgment']}"
                )
    else:
        unprot_global = [c for c in rows_global_sorted if not c["is_protected"]][:20]
        print(f"\n[{scaffold_pm.name}] Full-protein {len(all_rows)} mutations Debiased Consensus Top-20 (excluding {len(protected)} protected sites):")
        print(f"{'Glob':>4} {'Pos':>4} {'Site':>4} {'Step':<7} {'FullMutant':<26} {'Full_UCB':>9} {'Quick_UCB':>9} {'Debiased':>8} {'pLDDT':>6}  {'Diagnosis'}")
        print("-" * 100)
        for c in unprot_global:
            print(
                f"{c['global_rank']:>4} {c['pos']:>4} #{c['site_rank']:<3} {c['step_from_scaffold']:<7} "
                f"{c['full_mutant']:<26} {c['full_ucb']:>+9.3f} {c['quick_ucb']:>+9.3f} {c['debiased']:>+8.3f} "
                f"{c['plddt']:>6.1f}  {c['judgment']}"
            )

        hotspots = sorted(
            [h for h in pos_hotspot_records if not h["is_protected"]],
            key=lambda h: h["best"]["global_rank"],
        )[:15]
        print(f"\n[{scaffold_pm.name}] Top-15 Saturation Hotspots across {L} sites:")
        print(f"{'Pos':>4} {'WT':>3} {'DualPos':>8} {'BestGlob':>8}  {'Top-5 Substitutions (Debiased Score)'}")
        print("-" * 100)
        for h in hotspots:
            print(
                f"{h['pos']:>4} {h['wt_aa']:>3} {h['n_dual_pos']:>6}/19 #{h['best']['global_rank']:<7}  {h['top5_s']}"
            )

    print(f"\n[Exported -> {scaff_dir}/]")
    print("  - 1_per_position_summary.csv        (1 row per site with all 19 substitutions ranked)")
    print(f"  - 2_all_mutants_global_ranked.csv   (all {len(all_rows)} mutations ranked by debiased consensus)")
    print(f"  - 3_all_mutants_by_position.csv     (ordered by site 1..{L} and within-site rank 1..19)")
    print(f"  - 4_heatmap_matrix_Lx20_debiased.csv ({L} x 20 debiased score matrix)")
    print(f"  - 5_heatmap_matrix_Lx20_full_ucb.csv ({L} x 20 raw Full_FSFP UCB matrix)")
    if xlsx_ok:
        print(f"  - {xlsx_path.name} (multi-sheet Excel workbook)")
    return scaff_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full-Protein L x 19 All-Site All-Mutation Landscape Exporter."
    )
    parser.add_argument(
        "--positions",
        default="all",
        help="Target 1-based positions: 'all' (default, all L sites) or e.g. '18,35,52-64'.",
    )
    parser.add_argument(
        "--scaffold",
        default="WT",
        help="Comma-separated parent scaffolds to profile (e.g. 'WT' or 'WT,A18V,D52A:A18V,T73A:K35R:A18V').",
    )
    parser.add_argument("--wt_json", default="prepared_wt.json")
    parser.add_argument(
        "--csv", default="",
    )
    parser.add_argument(
        "--gemme_csv",
        default="",
    )
    parser.add_argument(
        "--model_dir",
        default="outputs_path_epistasis",
    )
    parser.add_argument("--model_name", default="westlake-repl/SaProt_650M_PDB")
    parser.add_argument("--protected_positions", default=DEFAULT_PROTECTED_POSITIONS)
    parser.add_argument("--ucb_beta", type=float, default=0.5)
    parser.add_argument("--out_dir", default="outputs_saturation_19aa")
    parser.add_argument("--print_all", action="store_true", help="Print all per-site 19-AA tables to stdout.")
    args = parser.parse_args()

    wt_meta = json.loads(Path(args.wt_json).read_text(encoding="utf-8"))
    wt_aa_seq: str = wt_meta["aa_seq"]
    L = len(wt_aa_seq)

    target_positions = parse_positions_spec(args.positions, L)
    scaffolds = parse_scaffold_list(args.scaffold, wt_aa_seq)
    protected = parse_protected_positions(args.protected_positions)
    tested_lookup = load_tested_lookup(Path(args.csv) if args.csv else None, wt_aa_seq)
    gemme_wt = load_gemme_matrix(Path(args.gemme_csv) if args.gemme_csv else None, wt_aa_seq)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    scorer = SaProtScorer(args.model_name, device=device, dtype=dtype, lora_r=16, lora_alpha=16)
    pretrained_state = scorer.clone_lora_state()

    model_dir = Path(args.model_dir)
    full_path = model_dir / "full_fsfp_ensemble.pt"
    quick_path = model_dir / "quick_ensemble.pt"
    verify_ensemble_pair(model_dir, full_path, quick_path)
    full_states = load_ensemble_states(full_path, scorer)
    quick_states = load_ensemble_states(quick_path, scorer)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    for sc_pm in scaffolds:
        evaluate_scaffold(
            scorer=scorer,
            pretrained_state=pretrained_state,
            full_states=full_states,
            quick_states=quick_states,
            scaffold_pm=sc_pm,
            wt_meta=wt_meta,
            target_positions=target_positions,
            protected=protected,
            tested_lookup=tested_lookup,
            gemme_wt=gemme_wt,
            ucb_beta=args.ucb_beta,
            out_root=out_root,
            print_all=args.print_all,
        )

    print(f"\n[Done] Completed all-site 19-AA export for {len(scaffolds)} scaffold(s) under {out_root}/")


if __name__ == "__main__":
    main()


