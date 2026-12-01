"""
Tables of the revision experiments (FedPEAR reviewer report), ssl-wearables encoder.

    .venv\\Scripts\\python scripts/tools/revision_results.py            # -> reports/revision/

Reads the result files of the main profiles (enhanced = CAPTURE-24, harbox, ucihar, wisdm) and
the cross-session profiles (enhanced_bout, ucihar_bout) and writes
    reports/revision/revision_tables.json   every number of every table
    reports/revision/revision_results.md    the same tables as Markdown

Client-level comparisons with FedPEAR: two-sided Wilcoxon signed-rank test on the per-client
macro-F1 (shared-classifier methods after +FT, i.e. their stronger personalized score), Holm
adjustment within each table and dataset, and a 95 % bootstrap interval of the mean difference
(10,000 resamples of the clients). Missing runs are shown as "–".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "reports" / "revision"
ENC = "ssl_wearables"
DATASETS = [  # key, name, main profile, cross-session profile
    ("capture24", "CAPTURE-24", "enhanced", "enhanced_bout"),
    ("harbox", "HARBox", "harbox", None),
    ("ucihar", "UCI HAR", "ucihar", "ucihar_bout"),
    ("wisdm", "WISDM-W", "wisdm", None),
]
SEEDS = [0, 1, 2, 3, 4]
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------------------- loading
def _load(profile: str, kind: str, name: str, seed: int, tag: str = "") -> dict | None:
    suffix = f"__{tag}" if tag else ""
    p = RES / profile / kind / f"{ENC}__{name}{suffix}__seed{seed}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fed(profile, method, seed=0, tag=""):
    return _load(profile, "federated", method, seed, tag)


def central(profile, mode, seed=0):
    return _load(profile, "centralized", mode, seed)


def num(x):
    return float(x) if isinstance(x, (int, float)) and np.isfinite(x) else None


def summary(run: dict | None) -> dict | None:
    """The numbers every table uses from one result file."""
    if run is None:
        return None
    if run.get("kind") == "centralized":
        t, h = run["test"], run.get("test_hmm") or {}
        held = (run.get("heldout") or {}).get("zero_shot") or {}
        return {"f1": num(t["macro_f1"]), "ft": None, "hmm": num(h.get("macro_f1")), "w10": num(t["worst10_f1"]),
                "acc": num(t.get("client_acc_mean")), "zero": num(held.get("mean_user_f1")),
                "client_f1": t.get("client_f1") or {}, "client_f1_ft": None,
                "shared_f1": num((run.get("test_shared") or {}).get("macro_f1")),
                "up": None, "down": None, "server_s": None, "minutes": num(run.get("train_time_s", 0) / 60)}
    f, ft = run["final"], run.get("final_ft") or {}
    held = (run.get("heldout") or {}).get("zero_shot") or {}
    held_g = (run.get("heldout") or {})
    few_keys = [k for k in held_g if k.startswith("few_shot_")]
    cfg = run.get("config") or {}
    comm, res = run.get("comm") or {}, run.get("resources") or {}
    n_sel = cfg.get("clients_per_round") or 1
    return {"f1": num(f["macro_f1"]), "ft": num(ft.get("macro_f1")), "hmm": num((run.get("final_hmm") or {}).get("macro_f1")),
            "ft_hmm": num((run.get("final_ft_hmm") or {}).get("macro_f1")),
            "w10": num(f["worst10_f1"]), "w10_ft": num(ft.get("worst10_f1")), "acc": num(f.get("client_acc_mean")),
            "zero": num(held.get("mean_user_f1")),
            "few": {k: num((held_g[k] or {}).get("mean_user_f1")) for k in few_keys},
            "client_f1": f.get("client_f1") or {}, "client_f1_ft": ft.get("client_f1") or None,
            "up": num(comm.get("uplink_mb_per_client_round")),
            "down": num((comm.get("downlink_mb_per_round") or 0) / n_sel) if comm.get("downlink_mb_per_round") is not None else None,
            "server_s": num(res.get("server_time_s_mean")), "client_s": num(res.get("client_time_s_mean")),
            "clients_per_round": n_sel, "minutes": num((res.get("total_time_s") or 0) / 60)}


def best_client_f1(s: dict) -> dict:
    """Per-client F1 used for the paired tests: after +FT when the method has a shared classifier."""
    return s["client_f1_ft"] or s["client_f1"]


# ---------------------------------------------------------------------------- statistics
def paired(ref: dict, other: dict) -> dict | None:
    """other - ref over the common clients: mean, 95 % bootstrap CI, Wilcoxon P (unadjusted)."""
    users = sorted(set(ref) & set(other))
    d = np.array([other[u] - ref[u] for u in users if np.isfinite(ref[u]) and np.isfinite(other[u])])
    if len(d) < 3:
        return None
    boot = RNG.choice(d, size=(10_000, len(d)), replace=True).mean(axis=1)
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"n": int(len(d)), "mean": float(d.mean()), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p": p}


def holm(tests: list[dict | None]) -> None:
    """Holm-Bonferroni adjustment in place (adds 'p_holm')."""
    idx = [i for i, t in enumerate(tests) if t is not None]
    order = sorted(idx, key=lambda i: tests[i]["p"])
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * tests[i]["p"]))
        tests[i]["p_holm"] = running


def mean_sd(values: list) -> tuple:
    v = [x for x in values if x is not None]
    if not v:
        return None, None, 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else None), len(v)


# ---------------------------------------------------------------------------- tables
def comparison_table(profile: str, rows: list[tuple[str, str, str, str]]) -> list[dict]:
    """rows: (label, kind, name, tag); paired test of every row against FedPEAR (split 0)."""
    ref = summary(fed(profile, "v5_proposed"))
    out = []
    for label, kind, name, tag in rows:
        s = summary(central(profile, name) if kind == "central" else fed(profile, name, 0, tag))
        row = {"label": label, "method": name, "tag": tag, "s": s, "test": None}
        if s is not None and ref is not None and not (kind == "fed" and name == "v5_proposed" and not tag):
            row["test"] = paired(best_client_f1(ref), best_client_f1(s))
        out.append(row)
    holm([r["test"] for r in out])
    return out


T1_ROWS = [("FedPEAR", "fed", "v5_proposed", ""),
           ("FedPEAR, full fine-tuning instead of LoRA", "fed", "v5_full", ""),
           ("FedPEAR, frozen encoder (head only + local parts)", "fed", "v5_frozen", ""),
           ("FedBN", "fed", "fedbn", ""),
           ("FedRep", "fed", "fedrep", ""),
           ("FedProto", "fed", "fedproto", ""),
           ("Ditto (pretrained)", "fed", "ditto_ft", ""),
           ("Full fine-tuning (V0)", "fed", "v0_full_ft", ""),
           ("Head only (V1)", "fed", "v1_head_only", ""),
           ("Centralized fine-tuning", "central", "pretrained_ft", ""),
           ("Centralized + per-user norm, adapter, classifier", "central", "pretrained_ft_personal", "")]
T2_ROWS = [("FedPEAR (exact aggregation, tiers)", "fed", "v5_proposed", ""),
           ("FedPEAR, approximate (FlexLoRA) aggregation", "fed", "v5_flexlora", ""),
           ("Federated LoRA, naive (V2)", "fed", "v2_lora_naive", ""),
           ("FedEx-LoRA (V3)", "fed", "v3_lora_exact", ""),
           ("LoRA, rank tiers, exact + SVD (V4)", "fed", "v4_hetero_rank", ""),
           ("FlexLoRA (tiers, approximate)", "fed", "flexlora", ""),
           ("FedSA-LoRA (A shared, B local)", "fed", "fedsa_lora", ""),
           ("FFA-LoRA (A frozen, B shared)", "fed", "ffa_lora", "")]
T6_ROWS = [("FedPEAR", "fed", "v5_proposed", ""),
           ("Full fine-tuning (V0)", "fed", "v0_full_ft", ""),
           ("Full fine-tuning, 8-bit uplink", "fed", "v0_q8", ""),
           ("Full fine-tuning, top-1 % uplink + error feedback", "fed", "v0_topk", ""),
           ("Last encoder stage + heads", "fed", "v0_last", ""),
           ("Normalisation layers + heads", "fed", "v1_norm", ""),
           ("Head only (V1)", "fed", "v1_head_only", ""),
           ("FFA-LoRA", "fed", "ffa_lora", ""),
           ("FedEx-LoRA (V3)", "fed", "v3_lora_exact", "")]
CROSS_METHODS = [("Centralized fine-tuning", "central", "pretrained_ft"), ("FedAvg (scratch)", "fed", "fedavg_scratch"),
                 ("Full fine-tuning (V0)", "fed", "v0_full_ft"), ("Head only (V1)", "fed", "v1_head_only"),
                 ("FedEx-LoRA (V3)", "fed", "v3_lora_exact"), ("FedBN", "fed", "fedbn"),
                 ("FedPEAR, full fine-tuning", "fed", "v5_full"), ("FedPEAR", "fed", "v5_proposed")]
MAIN5 = [("Centralized fine-tuning", "central", "pretrained_ft"), ("FedAvg (scratch)", "fed", "fedavg_scratch"),
         ("Full fine-tuning (V0)", "fed", "v0_full_ft"), ("Head only (V1)", "fed", "v1_head_only"),
         ("FedEx-LoRA (V3)", "fed", "v3_lora_exact"), ("FedPEAR", "fed", "v5_proposed")]
ABLATIONS = [("− local norm and input adapter", "v5_abl_no_local_norm", ""), ("− personal classifier", "v5_abl_shared_head", ""),
             ("− device tiers (rank 8)", "v5_abl_fixed_rank", ""), ("− prototype alignment", "v5_proposed", "noproto"),
             ("− training augmentation", "v5_proposed", "noaug")]


def five_splits(profile: str) -> dict:
    """Main methods and ablation variants over the five user splits, with paired comparisons."""
    out = {"main": [], "ablation": []}
    refs = {s: summary(fed(profile, "v5_proposed", s)) for s in SEEDS}
    for label, kind, name in MAIN5:
        per = {s: summary(central(profile, name, s) if kind == "central" else fed(profile, name, s)) for s in SEEDS}
        f1 = mean_sd([p and p["f1"] for p in per.values()])
        ft = mean_sd([p and p.get("ft") for p in per.values()])
        w10 = mean_sd([p and (p.get("w10_ft") or p["w10"]) for p in per.values()])
        zero = mean_sd([p and p["zero"] for p in per.values()])
        row = {"label": label, "method": name, "f1": f1, "ft": ft, "w10": w10, "zero": zero, "splits": {}}
        if name != "v5_proposed":
            pooled_ref, pooled_oth, n_sig, n_tested, deltas = [], [], 0, 0, []
            for s in SEEDS:
                r, o = refs[s], per[s]
                if not r or not o:
                    continue
                t = paired(best_client_f1(r), best_client_f1(o))
                row["splits"][s] = t
                if t:
                    n_tested += 1
                    deltas.append(t["mean"])
                    users = sorted(set(best_client_f1(r)) & set(best_client_f1(o)))
                    pooled_ref += [best_client_f1(r)[u] for u in users]
                    pooled_oth += [best_client_f1(o)[u] for u in users]
            row["delta_mean_sd"] = mean_sd(deltas)
            row["n_splits"] = n_tested
            if len(pooled_ref) >= 3:
                d = np.array(pooled_oth) - np.array(pooled_ref)
                d = d[np.isfinite(d)]
                row["pooled"] = {"n": int(len(d)), "mean": float(d.mean()), "p": float(wilcoxon(d).pvalue)}
        out["main"].append(row)
    # per-split Holm over the main comparisons, then count the splits where FedPEAR differs
    for s in SEEDS:
        tests = [r["splits"].get(s) for r in out["main"] if r["method"] != "v5_proposed"]
        holm(tests)
    for r in out["main"]:
        if r["method"] != "v5_proposed":
            r["n_sig"] = sum(1 for t in r["splits"].values() if t and t.get("p_holm", 1) < 0.05)
    for label, method, tag in ABLATIONS:
        per = {s: summary(fed(profile, method, s, tag)) for s in SEEDS}
        if not any(per.values()):
            continue
        diffs = [per[s]["f1"] - refs[s]["f1"] for s in SEEDS if per[s] and refs[s]]
        zdiff = [per[s]["zero"] - refs[s]["zero"] for s in SEEDS if per[s] and refs[s] and per[s]["zero"] is not None
                 and refs[s]["zero"] is not None]
        pooled_ref, pooled_oth = [], []
        for s in SEEDS:
            if per[s] and refs[s]:
                users = sorted(set(per[s]["client_f1"]) & set(refs[s]["client_f1"]))
                pooled_ref += [refs[s]["client_f1"][u] for u in users]
                pooled_oth += [per[s]["client_f1"][u] for u in users]
        d = np.array(pooled_oth) - np.array(pooled_ref)
        d = d[np.isfinite(d)]
        out["ablation"].append({
            "label": label, "method": method, "tag": tag, "f1": mean_sd([p and p["f1"] for p in per.values()]),
            "delta": mean_sd(diffs), "delta_zero": mean_sd(zdiff),
            "n_lower": sum(1 for x in diffs if x < 0), "n": len(diffs),
            "pooled": {"n": int(len(d)), "mean": float(d.mean()), "p": float(wilcoxon(d).pvalue)} if len(d) >= 3 and np.any(d) else None})
    out["v5_f1"] = mean_sd([r and r["f1"] for r in refs.values()])
    return out


def cross_session(main: str, bout: str) -> list[dict]:
    rows = []
    ref_c, ref_b = summary(fed(main, "v5_proposed")), summary(fed(bout, "v5_proposed"))
    for label, kind, name in CROSS_METHODS:
        get = (lambda p: summary(central(p, name))) if kind == "central" else (lambda p: summary(fed(p, name)))
        c, b = get(main), get(bout)
        row = {"label": label, "method": name, "chrono": c, "bout": b, "test_bout": None}
        if b is not None and ref_b is not None and name != "v5_proposed":
            row["test_bout"] = paired(best_client_f1(ref_b), best_client_f1(b))
        rows.append(row)
    holm([r["test_bout"] for r in rows])
    return rows


def participation(profile: str) -> list[dict]:
    rows = []
    for label, method in (("FedPEAR", "v5_proposed"), ("Full fine-tuning (V0)", "v0_full_ft")):
        for q, tag in ((0.05, "q05"), (0.10, "q10"), (0.20, "")):
            rows.append({"label": label, "method": method, "q": q, "s": summary(fed(profile, method, 0, tag))})
    return rows


def per_class_capture24() -> dict | None:
    c, v0, v5 = central("enhanced", "pretrained_ft"), fed("enhanced", "v0_full_ft"), fed("enhanced", "v5_proposed")
    if not (c and v0 and v5):
        return None
    return {"classes": c["class_names"],
            "rows": [("Centralized fine-tuning", c["test"]["per_class_f1"], (c.get("test_hmm") or {}).get("per_class_f1")),
                     ("Full fine-tuning", v0["final"]["per_class_f1"], (v0.get("final_hmm") or {}).get("per_class_f1")),
                     ("Full fine-tuning +FT", (v0.get("final_ft") or {}).get("per_class_f1"),
                      (v0.get("final_ft_hmm") or {}).get("per_class_f1")),
                     ("FedPEAR", v5["final"]["per_class_f1"], (v5.get("final_hmm") or {}).get("per_class_f1"))]}


def collect() -> dict:
    out = {"datasets": []}
    for key, name, prof, bout in DATASETS:
        ds = {"key": key, "name": name, "profile": prof,
              "t1": comparison_table(prof, T1_ROWS), "t2": comparison_table(prof, T2_ROWS),
              "t6": comparison_table(prof, T6_ROWS), "five": five_splits(prof), "q": participation(prof),
              "central_lora": summary(central(prof, "lora_ft")),
              "globalhead": summary(fed(prof, "v5_proposed", 0, "globalhead")),
              "cross": cross_session(prof, bout) if bout else None}
        # server time per round, measured in the revision runs of FedPEAR (seeds 3-4) and its variants
        times = [summary(fed(prof, m, s, t)) for m, s, t in (("v5_proposed", 3, ""), ("v5_proposed", 4, ""),
                                                              ("v5_proposed", 0, "globalhead"), ("v5_flexlora", 0, ""),
                                                              ("flexlora", 0, ""), ("v0_full_ft", 3, ""))]
        ds["server_time"] = {lab: t and t["server_s"] for lab, t in zip(
            ["FedPEAR split 3", "FedPEAR split 4", "FedPEAR + global head", "FedPEAR, FlexLoRA aggregation",
             "FlexLoRA", "Full fine-tuning split 3"], times)}
        out["datasets"].append(ds)
    out["per_class_capture24"] = per_class_capture24()
    return out


# ---------------------------------------------------------------------------- markdown
def f3(x):
    return "–" if x is None else f"{x:.3f}"


def pm(t):
    m, sd, n = t
    if m is None:
        return "–"
    return f"{m:.3f}" + (f" ± {sd:.3f}" if sd is not None else "") + (f" ({n})" if n and n < 5 else "")


def ptxt(t):
    if not t:
        return "–"
    p = t.get("p_holm", t["p"])
    return f"{t['mean']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}], P = {p:.3g}"


def mb(x):
    return "–" if x is None else (f"{x:.3f}" if x < 1 else f"{x:.2f}")


def markdown(R: dict) -> str:
    L = ["# FedPEAR revision experiments: results", "",
         "ssl-wearables encoder, user split 0 unless stated. Macro-F1 of the clients' test windows; "
         "+FT: the shared classifier fine-tuned on each client; worst-10 %: mean F1 of the 10 % weakest clients; "
         "new users: zero-shot mean per-user macro-F1 of the held-out users; uplink and downlink in MB per client "
         "and round. Δ vs FedPEAR: mean client-level difference (method − FedPEAR, shared classifiers after +FT) "
         "with 95 % bootstrap interval and Holm-adjusted Wilcoxon P.", ""]
    for ds in R["datasets"]:
        L += [f"## {ds['name']}", ""]
        for key, title in (("t1", "Matched personalization (reviewer point 1)"),
                           ("t2", "Federated LoRA baselines (point 2)"),
                           ("t6", "Communication-efficient baselines (point 6)")):
            L += [f"### {title}", "", "| Method | Macro-F1 | +FT | Worst-10 % | New users | Uplink | Downlink | Δ vs FedPEAR |",
                  "|---|---|---|---|---|---|---|---|"]
            for r in ds[key]:
                s = r["s"] or {}
                L.append(f"| {r['label']} | {f3(s.get('f1'))} | {f3(s.get('ft'))} | {f3(s.get('w10_ft') or s.get('w10'))} | "
                         f"{f3(s.get('zero'))} | {mb(s.get('up'))} | {mb(s.get('down'))} | {ptxt(r['test'])} |")
            L.append("")
        if ds["cross"]:
            L += ["### Cross-session evaluation (point 3)", "",
                  "| Method | Chronological split | Cross-session split | Δ vs FedPEAR (cross-session) |", "|---|---|---|---|"]
            for r in ds["cross"]:
                c, b = r["chrono"] or {}, r["bout"] or {}
                cv = c.get("ft") or c.get("f1")
                bv = b.get("ft") or b.get("f1")
                L.append(f"| {r['label']} | {f3(cv)} | {f3(bv)} | {ptxt(r['test_bout'])} |")
            L += ["", "Shared-classifier methods after +FT.", ""]
        fv = ds["five"]
        L += ["### Five user splits (point 5)", "",
              "| Method | Macro-F1 | +FT | Worst-10 % | New users | Δ vs FedPEAR (mean ± SD over splits) | Splits with Holm P < 0.05 | Pooled clients |",
              "|---|---|---|---|---|---|---|---|"]
        for r in fv["main"]:
            pool = r.get("pooled")
            L.append(f"| {r['label']} | {pm(r['f1'])} | {pm(r['ft'])} | {pm(r['w10'])} | {pm(r['zero'])} | "
                     f"{pm(r.get('delta_mean_sd', (None, None, 0)))} | "
                     f"{(str(r.get('n_sig')) + ' of ' + str(r.get('n_splits'))) if r.get('n_splits') else '–'} | "
                     f"{(f'{pool['mean']:+.3f}, P = {pool['p']:.3g} (n = {pool['n']})') if pool else '–'} |")
        L += ["", "| Ablation of FedPEAR | Macro-F1 | Δ macro-F1 (mean ± SD) | Lower than FedPEAR | Δ new users | Pooled clients |",
              "|---|---|---|---|---|---|", f"| FedPEAR (complete) | {pm(fv['v5_f1'])} | | | | |"]
        for r in fv["ablation"]:
            pool = r.get("pooled")
            L.append(f"| {r['label']} | {pm(r['f1'])} | {pm(r['delta'])} | {r['n_lower']} of {r['n']} | {pm(r['delta_zero'])} | "
                     f"{(f'{pool['mean']:+.3f}, P = {pool['p']:.3g}') if pool else '–'} |")
        L += ["", "### Participation (question 2)", "", "| Method | q | Clients per round | Macro-F1 | +FT | Worst-10 % |", "|---|---|---|---|---|---|"]
        for r in ds["q"]:
            s = r["s"] or {}
            L.append(f"| {r['label']} | {r['q']:.2f} | {s.get('clients_per_round', '–')} | {f3(s.get('f1'))} | {f3(s.get('ft'))} | "
                     f"{f3(s.get('w10_ft') or s.get('w10'))} |")
        cl, gh = ds["central_lora"] or {}, ds["globalhead"] or {}
        ref = next((r["s"] for r in ds["t1"] if r["method"] == "v5_proposed"), None) or {}
        cen = next((r["s"] for r in ds["t1"] if r["method"] == "pretrained_ft"), None) or {}
        L += ["", "### Centralized LoRA (question 3) and new users", "",
              "| Model | Macro-F1 | Worst-10 % | New users |", "|---|---|---|---|",
              f"| Centralized LoRA (r = 8) | {f3(cl.get('f1'))} | {f3(cl.get('w10'))} | {f3(cl.get('zero'))} |",
              f"| Centralized fine-tuning | {f3(cen.get('f1'))} | {f3(cen.get('w10'))} | {f3(cen.get('zero'))} |",
              f"| FedPEAR (prototype rule for new users) | {f3(ref.get('f1'))} | {f3(ref.get('w10'))} | {f3(ref.get('zero'))} |",
              f"| FedPEAR + federated global head (global head for new users) | {f3(gh.get('f1'))} | {f3(gh.get('w10'))} | {f3(gh.get('zero'))} |",
              "", "Server time per round (s): " + ", ".join(f"{k} {v:.3f}" for k, v in ds["server_time"].items() if v is not None), ""]
    pc = R["per_class_capture24"]
    if pc:
        L += ["## Per-class F1 on CAPTURE-24 (Table 7, split 0; per window, after HMM in brackets)", "",
              "| Method | " + " | ".join(pc["classes"]) + " |", "|---|" + "---|" * len(pc["classes"])]
        for lab, w, h in pc["rows"]:
            if w:
                L.append(f"| {lab} | " + " | ".join(f"{a:.3f}" + (f" ({b:.3f})" if h else "") for a, b in zip(w, h or w)) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except AttributeError:
            pass
    R = collect()
    OUT.mkdir(parents=True, exist_ok=True)

    def strip(o):            # per-client dictionaries stay out of the JSON
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k not in ("client_f1", "client_f1_ft")}
        if isinstance(o, list):
            return [strip(v) for v in o]
        if isinstance(o, tuple):
            return [strip(v) for v in o]
        return o
    (OUT / "revision_tables.json").write_text(json.dumps(strip(R), indent=1), encoding="utf-8")
    (OUT / "revision_results.md").write_text(markdown(R), encoding="utf-8")
    print(f"written {OUT / 'revision_results.md'}")


if __name__ == "__main__":
    main()
