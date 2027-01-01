#!/usr/bin/env python3
"""
Step 1: Convert an AlphaFold3 structure (.pdb or .cif) into a SaProt-ready
structure-aware sequence (AA + lowercase Foldseek 3Di, with pLDDT < threshold
masked to '#') and strictly validate 1-based residue indices against a wet-lab CSV.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple


AA3_TO_1: Dict[str, str] = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    # Common non-standard mappings seen in structures
    "MSE": "M", "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C",
}

MUT_PATTERN = re.compile(r"^([A-Za-z])(\d+)([A-Za-z])$")
WT_ALIASES = {"WT", "WILDTYPE", "WILD_TYPE"}


def parse_pdb_chain(pdb_path: Path, chain_id: Optional[str]) -> Tuple[str, List[dict], str]:
    """Parse protein ATOM records from a PDB file for a target chain."""
    residues: Dict[Tuple[int, str], dict] = {}
    atom_lines_by_chain: Dict[str, List[str]] = {}
    first_chain: Optional[str] = None

    with pdb_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("ATOM  "):
                continue
            resname = line[17:20].strip()
            if resname not in AA3_TO_1:
                continue
            ch = (line[21].strip() or "A")
            if first_chain is None:
                first_chain = ch
            atom_lines_by_chain.setdefault(ch, []).append(line)

    target_chain = chain_id or first_chain
    if not target_chain or target_chain not in atom_lines_by_chain:
        avail = sorted(atom_lines_by_chain.keys())
        raise ValueError(f"Chain '{chain_id}' not found in {pdb_path}. Available chains: {avail}")

    ordered_keys: List[Tuple[int, str]] = []
    clean_pdb_lines: List[str] = []
    for line in atom_lines_by_chain[target_chain]:
        atom_name = line[12:16].strip()
        alt_loc = line[16]
        if alt_loc not in (" ", "A", "1"):
            continue
        resname = line[17:20].strip()
        resseq = int(line[22:26].strip())
        icode = line[26].strip()
        key = (resseq, icode)
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        bfactor = float(line[60:66]) if line[60:66].strip() else 100.0

        if key not in residues:
            residues[key] = {
                "aa": AA3_TO_1[resname],
                "resname": resname,
                "resseq": resseq,
                "ca": None,
                "plddt": None,
                "bfactors": [],
            }
            ordered_keys.append(key)
        residues[key]["bfactors"].append(bfactor)
        if atom_name == "CA":
            residues[key]["ca"] = [x, y, z]
            residues[key]["plddt"] = bfactor
        clean_pdb_lines.append(line)

    clean_pdb_lines.append("END\n")
    return target_chain, _finalize_residues(residues, ordered_keys), "".join(clean_pdb_lines)


def parse_cif_chain(cif_path: Path, chain_id: Optional[str]) -> Tuple[str, List[dict], str]:
    """Parse protein _atom_site records from an mmCIF file (AF3 default export) and emit clean PDB lines."""
    headers: List[str] = []
    rows_by_chain: Dict[str, List[List[str]]] = {}
    first_chain: Optional[str] = None
    in_atom_site = False

    with cif_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if line == "loop_":
                headers = []
                in_atom_site = False
                continue
            if line.startswith("_atom_site."):
                headers.append(line)
                in_atom_site = True
                continue
            if in_atom_site:
                if not line or line.startswith("#") or line.startswith("_") or line == "loop_":
                    in_atom_site = False
                    continue
                parts = line.split()
                if len(parts) < len(headers):
                    continue
                col_idx = {h: i for i, h in enumerate(headers)}
                group = parts[col_idx.get("_atom_site.group_PDB", 0)]
                if group != "ATOM":
                    continue
                resname = parts[col_idx["_atom_site.label_comp_id"]]
                if resname not in AA3_TO_1:
                    continue
                ch_key = "_atom_site.auth_asym_id" if "_atom_site.auth_asym_id" in col_idx else "_atom_site.label_asym_id"
                ch = parts[col_idx[ch_key]]
                if first_chain is None:
                    first_chain = ch
                rows_by_chain.setdefault(ch, []).append(parts)

    if not headers or not rows_by_chain:
        raise ValueError(f"Failed to parse _atom_site records from mmCIF file: {cif_path}")

    col_idx = {h: i for i, h in enumerate(headers)}
    target_chain = chain_id or first_chain
    if not target_chain or target_chain not in rows_by_chain:
        avail = sorted(rows_by_chain.keys())
        raise ValueError(f"Chain '{chain_id}' not found in {cif_path}. Available chains: {avail}")

    residues: Dict[Tuple[int, str], dict] = {}
    ordered_keys: List[Tuple[int, str]] = []
    pdb_lines: List[str] = []
    seq_key_name = "_atom_site.auth_seq_id" if "_atom_site.auth_seq_id" in col_idx else "_atom_site.label_seq_id"

    for atom_serial, parts in enumerate(rows_by_chain[target_chain], start=1):
        alt = parts[col_idx.get("_atom_site.label_alt_id", -1)] if "_atom_site.label_alt_id" in col_idx else "."
        if alt not in (".", "?", "A", "1"):
            continue
        atom_name = parts[col_idx["_atom_site.label_atom_id"]].strip('"')
        resname = parts[col_idx["_atom_site.label_comp_id"]]
        resseq = int(parts[col_idx[seq_key_name]])
        icode_col = col_idx.get("_atom_site.pdbx_PDB_ins_code", -1)
        icode = "" if icode_col < 0 or parts[icode_col] in (".", "?") else parts[icode_col]
        key = (resseq, icode)

        x = float(parts[col_idx["_atom_site.Cartn_x"]])
        y = float(parts[col_idx["_atom_site.Cartn_y"]])
        z = float(parts[col_idx["_atom_site.Cartn_z"]])
        bfactor = float(parts[col_idx["_atom_site.B_iso_or_equiv"]]) if "_atom_site.B_iso_or_equiv" in col_idx else 100.0
        elem = parts[col_idx["_atom_site.type_symbol"]] if "_atom_site.type_symbol" in col_idx else atom_name[0]

        if key not in residues:
            residues[key] = {
                "aa": AA3_TO_1[resname],
                "resname": resname,
                "resseq": resseq,
                "ca": None,
                "plddt": None,
                "bfactors": [],
            }
            ordered_keys.append(key)
        residues[key]["bfactors"].append(bfactor)
        if atom_name == "CA":
            residues[key]["ca"] = [x, y, z]
            residues[key]["plddt"] = bfactor

        aname_fmt = f" {atom_name:<3}" if len(atom_name) < 4 else atom_name[:4]
        pdb_lines.append(
            f"ATOM  {atom_serial % 100000:5d} {aname_fmt} {resname:>3} {target_chain[0]}{resseq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfactor:6.2f}          {elem:>2}\n"
        )

    pdb_lines.append("END\n")
    return target_chain, _finalize_residues(residues, ordered_keys), "".join(pdb_lines)


def _finalize_residues(residues: Dict[Tuple[int, str], dict], ordered_keys: List[Tuple[int, str]]) -> List[dict]:
    """Normalize residue pLDDT scores (0~100 scale) and fill fallback coordinates."""
    out = []
    raw_plddts = []
    for k in ordered_keys:
        r = residues[k]
        p = r["plddt"] if r["plddt"] is not None else (sum(r["bfactors"]) / len(r["bfactors"]))
        raw_plddts.append(p)

    # Some tools export pLDDT in [0, 1]; convert to [0, 100]
    scale = 100.0 if raw_plddts and max(raw_plddts) <= 1.5 else 1.0
    for k, p in zip(ordered_keys, raw_plddts):
        r = residues[k]
        out.append({
            "aa": r["aa"],
            "resseq": r["resseq"],
            "ca": r["ca"],
            "plddt": round(p * scale, 2),
        })
    return out


def extract_foldseek_3di(foldseek_bin: str, single_chain_pdb_text: str) -> str:
    """Run `foldseek structureto3didescriptor` on a clean single-chain PDB and return the 3Di string."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_pdb = Path(tmpdir) / "target_chain.pdb"
        tmp_out = Path(tmpdir) / "foldseek_3di.tsv"
        tmp_pdb.write_text(single_chain_pdb_text, encoding="utf-8")

        cmd = [
            foldseek_bin,
            "structureto3didescriptor",
            str(tmp_pdb),
            str(tmp_out),
            "--threads",
            "1",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not tmp_out.exists():
            raise RuntimeError(
                f"Foldseek failed (exit {res.returncode}). Command: {' '.join(cmd)}\n"
                f"STDERR:\n{res.stderr}\n"
                "Tip: install Foldseek via `conda install -c conda-forge -c bioconda foldseek` "
                "or pass `--foldseek /path/to/foldseek`."
            )

        lines = [ln.strip() for ln in tmp_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("Foldseek produced an empty 3Di output file.")

        cols = lines[0].split("\t")
        # Format: <name>\t<aa_seq>\t<3di_seq>[\t...]
        if len(cols) < 3:
            raise RuntimeError(f"Unexpected Foldseek TSV format: {lines[0]}")
        return cols[2].strip()


def validate_wetlab_csv(csv_path: Path, aa_seq: str) -> None:
    """Verify every mutation and parent token in the wet-lab CSV matches the 1-based WT sequence."""
    mismatches = []
    parsed_muts: List[Tuple[str, int, str]] = []
    n_rows = 0

    with csv_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        if "mutant" not in cols:
            raise ValueError(f"CSV {csv_path} must contain a 'mutant' column.")
        for row_idx, row in enumerate(reader, start=2):
            for col_name in ("mutant", "parent"):
                if col_name not in cols:
                    continue
                raw_mut = (row.get(col_name) or "").strip()
                if not raw_mut or raw_mut.upper() in WT_ALIASES:
                    continue
                if col_name == "mutant":
                    n_rows += 1
                parts = [p.strip() for p in re.split(r"[:,/+;\-]", raw_mut) if p.strip()]
                for part in parts:
                    m = MUT_PATTERN.match(part)
                    if not m:
                        raise ValueError(
                            f"Line {row_idx} [{col_name}]: invalid token '{part}' in '{raw_mut}'. "
                            "Expected e.g. A15V, K42R:T88A, or K42R-T88A."
                        )
                    wt_aa, pos_str, mut_aa = m.group(1).upper(), m.group(2), m.group(3).upper()
                    pos = int(pos_str)
                    parsed_muts.append((wt_aa, pos, mut_aa))
                    if pos < 1 or pos > len(aa_seq):
                        mismatches.append((row_idx, col_name, raw_mut, part, wt_aa, pos, "OUT_OF_RANGE"))
                    elif aa_seq[pos - 1] != wt_aa:
                        mismatches.append((row_idx, col_name, raw_mut, part, wt_aa, pos, f"PDB_HAS_{aa_seq[pos - 1]}"))

    if mismatches:
        # Probe index offset [-30, +30] to detect signal peptide / His-tag numbering shift
        best_offset = None
        best_hits = 0
        for offset in range(-30, 31):
            if offset == 0:
                continue
            hits = sum(
                1 for (wt_aa, pos, _) in parsed_muts
                if 1 <= pos + offset <= len(aa_seq) and aa_seq[pos + offset - 1] == wt_aa
            )
            if hits > best_hits:
                best_hits = hits
                best_offset = offset

        msg_lines = ["Wet-lab CSV residue numbering mismatch against AF3 structure:"]
        for row_idx, col_name, raw_mut, part, wt_aa, pos, actual in mismatches[:10]:
            msg_lines.append(
                f"  - Line {row_idx} [{col_name}] ({raw_mut} -> {part}): "
                f"CSV expects {wt_aa} at pos {pos}, structure has {actual}"
            )
        if best_offset is not None and best_hits == len(parsed_muts):
            msg_lines.append(
                f"Detected consistent numbering offset of {best_offset:+d} across all {len(parsed_muts)} mutations "
                "(likely His-tag or leader sequence offset). Trim tag residues or align indices before training."
            )
        raise ValueError("\n".join(msg_lines))

    print(f"[OK] Validated {n_rows} mutant entries ({len(parsed_muts)} site tokens) against 1-based WT sequence (L={len(aa_seq)}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert AF3 PDB/CIF to SaProt AA+3Di sequence with pLDDT masking.")
    parser.add_argument("--pdb", required=True, help="Path to AlphaFold3 predicted .pdb or .cif file.")
    parser.add_argument("--chain", default=None, help="Target chain ID (defaults to first protein chain).")
    parser.add_argument("--foldseek", default="foldseek", help="Path to foldseek executable (default: foldseek in PATH).")
    parser.add_argument("--plddt_thresh", type=float, default=70.0, help="Mask 3Di tokens as '#' where pLDDT < thresh (default: 70.0).")
    parser.add_argument("--ref_fasta", default=None, help="Optional reference FASTA; permits an N-terminal tag offset.")
    parser.add_argument("--csv", default=None, help="Optional assay CSV path to check 1-based WT sequence alignment.")
    parser.add_argument("--out", default="prepared_wt.json", help="Output JSON path (default: prepared_wt.json).")
    args = parser.parse_args()

    struct_path = Path(args.pdb)
    if not struct_path.exists():
        raise FileNotFoundError(f"Structure file not found: {struct_path}")

    if struct_path.suffix.lower() in (".cif", ".mmcif"):
        chain_used, residues, clean_pdb = parse_cif_chain(struct_path, args.chain)
    else:
        chain_used, residues, clean_pdb = parse_pdb_chain(struct_path, args.chain)

    aa_seq = "".join(r["aa"] for r in residues)

    if args.ref_fasta:
        ref_entries = []
        for line in Path(args.ref_fasta).read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if ref_entries:
                    break
                ref_entries.append("")
            elif ref_entries:
                ref_entries[0] += s
        ref_seq = ref_entries[0] if ref_entries else ""
        if not ref_seq:
            raise ValueError(f"Empty reference FASTA: {args.ref_fasta}")
        if ref_seq == aa_seq:
            print(f"[Info] Extracted sequence matches reference FASTA 100% (L={len(aa_seq)} aa).")
        elif ref_seq in aa_seq:
            offset = aa_seq.index(ref_seq)
            print(f"[Warn] Structure sequence includes a {offset}-aa N-terminal offset before reference FASTA.")
        else:
            raise ValueError("Reference FASTA does not match structure sequence or an N-terminal tag offset.")
    raw_3di = extract_foldseek_3di(args.foldseek, clean_pdb).lower()
    if len(raw_3di) != len(aa_seq):
        raise RuntimeError(f"Length mismatch: AA sequence len={len(aa_seq)} vs Foldseek 3Di len={len(raw_3di)}.")

    masked_3di_chars = []
    n_masked = 0
    for r, s3 in zip(residues, raw_3di):
        if r["plddt"] < args.plddt_thresh:
            masked_3di_chars.append("#")
            n_masked += 1
        else:
            masked_3di_chars.append(s3)
    masked_3di = "".join(masked_3di_chars)
    sa_seq = "".join(f"{aa}{st}" for aa, st in zip(aa_seq, masked_3di))

    if args.csv:
        validate_wetlab_csv(Path(args.csv), aa_seq)

    payload = {
        "pdb_path": str(struct_path.resolve()),
        "chain": chain_used,
        "length": len(aa_seq),
        "plddt_thresh": args.plddt_thresh,
        "num_plddt_masked": n_masked,
        "aa_seq": aa_seq,
        "foldseek_3di_raw": raw_3di,
        "foldseek_3di_masked": masked_3di,
        "sa_seq": sa_seq,
        "plddt": [r["plddt"] for r in residues],
        "resseq_in_pdb": [r["resseq"] for r in residues],
        "ca_coords": [r["ca"] for r in residues],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    mean_plddt = sum(payload["plddt"]) / len(payload["plddt"])
    print(f"[OK] Wrote {out_path}")
    print(f"     Chain={chain_used}, Length={len(aa_seq)} aa (SaProt string len={len(sa_seq)})")
    print(f"     Mean pLDDT={mean_plddt:.2f}, Masked (<{args.plddt_thresh})={n_masked}/{len(aa_seq)} residues")
    print(f"     Preview SaProt input: {sa_seq[:40]}...")


if __name__ == "__main__":
    main()
