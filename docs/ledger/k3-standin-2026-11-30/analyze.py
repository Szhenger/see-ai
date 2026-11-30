"""Summarize the three-seed frontier matrix on the Kimi-K3-shaped stand-in.

Reads s<seed>/frontier_s<seed>.json (tool/frontier_run.py matrix reports) and
writes results.json beside this file: per stack, the per-seed values and the
mean / min / max of each metric, plus the cross-stack differences against the
within-stack seed spread. Standard library only.

    python3 analyze.py OUT_DIR
"""
import json
import os
import sys

out = sys.argv[1]
seeds = [42, 43, 44]
order = ["SeeAI metal", "SeeAI cpu", "torch.compile cpu", "torch.compile mps",
         "MLX-LM gpu"]


def label(row):
    system = {"SeeML": "SeeAI", "MLX-LM LoRA": "MLX-LM"}.get(row["system"],
                                                              row["system"])
    return f"{system} {row['backend']}"


rows, problems = {}, {}
for seed in seeds:
    path = os.path.join(out, f"s{seed}", f"frontier_s{seed}.json")
    report = json.load(open(path))
    problems[seed] = report["parity_problems"]
    for row in report["rows"]:
        rows.setdefault(label(row), {})[seed] = row


def stat(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"mean": sum(values) / len(values), "min": min(values),
            "max": max(values), "values": values}


def field(row, name):
    if name == "val0":
        return row["val_loss"][0]
    if name == "val300":
        return row["val_loss"][1]
    if name == "acc300":
        return row["val_acc"][1]
    if name == "train_last":
        return row["train_loss"][1]
    if name == "peak_device_gb":
        v = row.get("peak_device_bytes")
        return v / 1e9 if v else None
    if name == "peak_rss_gb":
        return row["peak_rss_bytes"] / 1e9
    if name == "energy_mj_per_token":
        e = row.get("energy") or {}
        v = e.get("j_per_token")
        return v * 1e3 if isinstance(v, (int, float)) else None
    return row.get(name)


metrics = ["val0", "val300", "acc300", "train_last", "tokens_per_s",
           "step_ms", "peak_rss_gb", "peak_device_gb", "energy_mj_per_token"]
summary = {}
for name in order:
    per_seed = rows[name]
    summary[name] = {m: stat([field(per_seed[s], m) for s in seeds])
                     for m in metrics}
    first = per_seed[seeds[0]]
    summary[name]["adapter_params"] = first.get("adapter_params")
    summary[name]["records_digest"] = first.get("records_digest")
    summary[name]["committed_sha256"] = {
        s: (per_seed[s].get("committed_sha256") or "")[:16] for s in seeds}
    summary[name]["verdict"] = {s: per_seed[s].get("verdict") for s in seeds}
    summary[name]["lifecycle"] = first.get("lifecycle")
    summary[name]["energy_scope"] = (first.get("energy") or {}).get("scope")
    summary[name]["first_step_s"] = stat(
        [per_seed[s].get("first_step_s") for s in seeds])
    summary[name]["step_split_ms"] = {
        k: stat([per_seed[s].get(k) for s in seeds])
        for k in ("fwd_ms", "bwd_ms", "opt_ms")}

# Differential analysis: every stack against SeeAI metal, per metric, with the
# largest within-stack seed spread (max - min) as the noise band.
ref = "SeeAI metal"
band = {m: max((summary[n][m]["max"] - summary[n][m]["min"])
               for n in order if summary[n][m]) for m in ("val300", "acc300")}
diff = {}
for name in order:
    diff[name] = {
        "val300_minus_ref": summary[name]["val300"]["mean"]
        - summary[ref]["val300"]["mean"],
        "tokens_per_s_over_ref": summary[name]["tokens_per_s"]["mean"]
        / summary[ref]["tokens_per_s"]["mean"],
    }
result = {"seeds": seeds, "order": order, "summary": summary,
          "parity_problems": problems, "seed_band": band, "diff": diff}
json.dump(result, open(os.path.join(out, "results.json"), "w"), indent=1)

print("parity problems:", problems)
print(f"{'stack':20s} {'val0':>9s} {'val300 mean':>11s} {'spread':>8s} "
      f"{'acc300':>7s} {'tok/s':>7s} {'min':>6s} {'max':>6s} {'ms':>7s} "
      f"{'RSS GB':>6s}")
for name in order:
    s = summary[name]
    print(f"{name:20s} {s['val0']['mean']:9.5f} {s['val300']['mean']:11.4f} "
          f"{s['val300']['max'] - s['val300']['min']:8.4f} "
          f"{s['acc300']['mean']:7.4f} {s['tokens_per_s']['mean']:7.0f} "
          f"{s['tokens_per_s']['min']:6.0f} {s['tokens_per_s']['max']:6.0f} "
          f"{s['step_ms']['mean']:7.1f} {s['peak_rss_gb']['mean']:6.2f}")
print("seed band (largest within-stack spread):", band)
for name in order:
    print(f"  {name:20s} val300 - SeeAI metal = "
          f"{diff[name]['val300_minus_ref']:+.4f}   tok/s ratio = "
          f"{diff[name]['tokens_per_s_over_ref']:.2f}x")
