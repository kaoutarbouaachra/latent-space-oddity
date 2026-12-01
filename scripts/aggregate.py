"""Aggregate M2/M3 results over configurations, latent dimensions and seeds.

For every (configuration, latent dim, metric) we average the per-seed subset means and report
the standard deviation across seeds (variability between independent VAE trainings), next to the
average within-seed standard deviation across the 10 subsets.

Usage: python scripts/aggregate.py --root runs/mednist [--out runs/mednist/tables]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

SCORES = ["f_measure", "ari", "nmi", "accuracy", "pairwise_f"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    root = Path(args.root)
    out = Path(args.out) if args.out else root / "tables"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(root.glob("*/d*_seed*/results/m2_summary.csv"))
    if not files:
        sys.exit(f"no m2_summary.csv under {root}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    rows = []
    for (cfg, dim, metric), g in df.groupby(["config", "latent_dim", "metric"]):
        r = {"config": cfg, "latent_dim": dim, "metric": metric, "n_seeds": g.seed.nunique()}
        for s in SCORES:
            r[f"{s}_mean"] = g[f"{s}_mean"].mean()
            r[f"{s}_std_seeds"] = g[f"{s}_mean"].std(ddof=1) if len(g) > 1 else float("nan")
            r[f"{s}_std_subsets"] = g[f"{s}_std"].mean()
        rows.append(r)
    agg = pd.DataFrame(rows)
    agg.to_csv(out / "m2_aggregate.csv", index=False)

    # Table in the format of the protocol (Euclidean vs RBF)
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Configuration & Euclidean F & Riemannian F & Gain & ARI Euc. & ARI Riem. & ARI pixels \\", r"\midrule"]
    for (cfg, dim), g in agg.groupby(["config", "latent_dim"]):
        if not {"euclidean", "rbf"} <= set(g.metric):
            continue
        e, r = g[g.metric == "euclidean"].iloc[0], g[g.metric == "rbf"].iloc[0]

        def ms(row, s, scale=100, dg=2):
            sd = row[f"{s}_std_seeds"] if row["n_seeds"] > 1 else row[f"{s}_std_subsets"]
            return f"{scale * row[f'{s}_mean']:.{dg}f} $\\pm$ {scale * sd:.{dg}f}"

        name = cfg if dim == 2 else f"{cfg} ($d={dim}$)"
        pix = g[g.metric == "ref_pixels"]
        pix = ms(pix.iloc[0], "ari", 1, 3) if len(pix) else "--"
        lines.append(f"{name} & {ms(e, 'f_measure')} & {ms(r, 'f_measure')} & "
                     f"{100 * (r.f_measure_mean - e.f_measure_mean):+.2f} & {ms(e, 'ari', 1, 3)} & {ms(r, 'ari', 1, 3)} & {pix} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_m2.tex").write_text("\n".join(lines) + "\n")

    # Ablation table (M3): ARI of the four metrics
    piv = agg.pivot_table(index=["config", "latent_dim"], columns="metric", values="ari_mean")
    piv.to_csv(out / "m3_ari_by_metric.csv")
    # fraction of the (latent Euclidean -> pixels) ARI gap closed by each metric, from the seed means
    if {"euclidean", "ref_pixels"} <= set(piv.columns):
        denom = (piv.ref_pixels - piv.euclidean).where(lambda x: x > 0.01)   # undefined if pixels do not win
        gap = piv.drop(columns=["euclidean", "ref_pixels"]).sub(piv.euclidean, axis=0).div(denom, axis=0)
        gap.to_csv(out / "m3_gap_closed_ari.csv")
        print("fraction of the ARI gap (latent Euclidean -> pixels) closed:")
        print(gap.round(2).to_string())
    print(agg[["config", "latent_dim", "metric", "n_seeds", "f_measure_mean", "ari_mean"]].to_string(index=False))
    print(f"tables written to {out}")


if __name__ == "__main__":
    main()
