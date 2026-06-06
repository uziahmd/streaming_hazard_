"""Aggregate per-variant summary.json files into a single comparison
table for the ROBOT_PROMPT_LABEL_EXPERIMENTS plan.

Reads:  <root>/{base,ft}/<variant>/summary.json
Writes: <root>/comparison.{json,csv,md}
"""
import argparse
import csv
import json
import os
from collections import OrderedDict


VARIANTS = ("v1_promptA", "v2_promptA", "v3_promptB")
ARMS = ("base", "ft")
PROGRESSION_PHASES = ("stage1_e1", "stage1_e2", "stage1_e3", "stage2_e1")


def fmt(x: object, n: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{n}f}"
    return str(x)


def collect_summary_paths(root: str) -> list[tuple[str, str, str]]:
    """Return (arm, variant, summary_path) tuples in display order:
    base.* -> progression.stage1_e1 -> stage1_e3 -> stage2_e1 -> ft.* (final)."""
    out: list[tuple[str, str, str]] = []
    # base
    for v in VARIANTS:
        out.append(("base", v, os.path.join(root, "base", v, "summary.json")))
    # progression: per phase, all variants together so the table reads as
    # "early → late" when sorted by phase.
    for phase in PROGRESSION_PHASES:
        for v in VARIANTS:
            out.append((f"progression/{phase}", v,
                        os.path.join(root, "progression", v, phase, "summary.json")))
    # ft (Stage 2 final)
    for v in VARIANTS:
        out.append(("ft", v, os.path.join(root, "ft", v, "summary.json")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True,
                    help="Eval outputs root (contains base/, ft/, progression/).")
    args = ap.parse_args()

    rows: list[dict] = []
    for arm, v, sp in collect_summary_paths(args.root):
        if not os.path.isfile(sp):
            rows.append({"arm": arm, "variant": v, "_missing": True})
            continue
        with open(sp) as f:
            s = json.load(f)
        row = OrderedDict()
        row["arm"] = arm
        row["variant"] = v
        row["model_type"] = s.get("model_type")
        row["prompt_version"] = s.get("prompt_version")
        row["label_version"] = s.get("label_version")
        row["n_records"] = s.get("n_records")
        row["n_steps_total"] = s.get("n_steps_total")
        row["n_steps_aligned"] = s.get("n_steps_aligned")
        row["n_candidates"] = s.get("n_candidates")
        row["valid_json_rate"] = (
            s.get("n_valid", 0) / s["n_candidates"] if s.get("n_candidates") else None
        )
        row["schema_compliance_rate"] = s.get("schema_compliance_rate")
        row["valid_jsons_per_record"] = s.get("valid_jsons_per_record")
        row["expected_jsons_per_record"] = s.get("expected_jsons_per_record", 48)
        for k in ("hazard_label", "hazard_present", "worker_in_workspace", "object_state"):
            row[f"acc_{k}"] = s["field_accuracy"].get(k)
            row[f"macroF1_{k}"] = s["field_macro_f1"].get(k)
        hp = s.get("hazard_present_binary", {})
        row["hp_tp"] = hp.get("tp")
        row["hp_fp"] = hp.get("fp")
        row["hp_fn"] = hp.get("fn")
        row["hp_tn"] = hp.get("tn")
        row["hp_precision"] = hp.get("precision")
        row["hp_recall"] = hp.get("recall")
        row["hp_f1"] = hp.get("f1")
        row["adapter_path"] = s.get("adapter_path")
        row["elapsed_secs"] = s.get("elapsed_secs")
        rows.append(row)

    # JSON dump
    with open(os.path.join(args.root, "comparison.json"), "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    # CSV — union of keys, stable order from the first non-missing row
    cols = []
    for r in rows:
        for k in r:
            if k not in cols and not k.startswith("_"):
                cols.append(k)
    csv_path = os.path.join(args.root, "comparison.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            if r.get("_missing"):
                w.writerow({"arm": r["arm"], "variant": r["variant"]})
            else:
                w.writerow(r)

    # Markdown — short form
    md_lines = ["# Robot Prompt/Label Versioning — Comparison\n"]
    md_lines.append("| Arm | Variant | n_rec | schema% | hp_F1 | hp_P | hp_R | "
                    "acc_hl | acc_hp | acc_wiw | acc_os |")
    md_lines.append("|-----|---------|------:|--------:|------:|-----:|-----:|"
                    "------:|------:|------:|------:|")
    for r in rows:
        if r.get("_missing"):
            md_lines.append(f"| {r['arm']} | {r['variant']} | (missing) | | | | | | | | |")
            continue
        md_lines.append("| {arm} | {variant} | {nr} | {sc} | {f1} | {p} | {rc} | "
                        "{hl} | {hp} | {wiw} | {os_} |".format(
            arm=r["arm"], variant=r["variant"], nr=r["n_records"],
            sc=fmt(r["schema_compliance_rate"], 3),
            f1=fmt(r["hp_f1"], 3), p=fmt(r["hp_precision"], 3), rc=fmt(r["hp_recall"], 3),
            hl=fmt(r["acc_hazard_label"], 3),
            hp=fmt(r["acc_hazard_present"], 3),
            wiw=fmt(r["acc_worker_in_workspace"], 3),
            os_=fmt(r["acc_object_state"], 3),
        ))
    md_path = os.path.join(args.root, "comparison.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"[compare] wrote {csv_path}")
    print(f"[compare] wrote {md_path}")
    print(f"[compare] wrote {os.path.join(args.root, 'comparison.json')}")


if __name__ == "__main__":
    main()
