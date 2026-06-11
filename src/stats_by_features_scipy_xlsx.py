import os
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal, spearmanr

ALN = "transcript_aligned_metrics.csv"
SEM = "transcript_semantic_clusters.csv"
OUTXLSX = "stats_results.xlsx"

def require(p):
    if not os.path.exists(p):
        raise FileNotFoundError(p)

def assign_cluster(t, sem):
    for r in sem.itertuples():
        if t >= float(r.t_start_sec) and t < float(r.t_end_sec):
            return r.cluster_id
    return None

def cramers_v_from_chi2(chi2, n, r, k):
    return np.sqrt(chi2 / (n * (min(r-1, k-1) + 1e-12)))

def main():
    require(ALN); require(SEM)

    aln = pd.read_csv(ALN)
    sem = pd.read_csv(SEM).sort_values("t_start_sec").reset_index(drop=True)

    aln["cluster_id"] = aln["t_start"].apply(lambda t: assign_cluster(float(t), sem))
    key = sem[["cluster_id","time_orientation","modality"]].drop_duplicates()
    aln = aln.merge(key, on="cluster_id", how="left")
    aln = aln[aln["frames"] > 0].copy()

    results = []

    # Kruskal-Wallis (segment-level)
    for feat in ["time_orientation", "modality"]:
        for var in ["gaze_nx_mean", "gaze_ny_mean", "blink_count"]:
            groups = []
            labels = []
            for name, sub in aln.groupby(feat):
                x = sub[var].astype(float).to_numpy()
                x = x[np.isfinite(x)]
                if len(x) > 0:
                    groups.append(x)
                    labels.append(name)
            if len(groups) >= 2:
                H, p = kruskal(*groups)
                results.append({
                    "test":"kruskal",
                    "feature":feat,
                    "variable":var,
                    "H":float(H),
                    "p_value":float(p),
                    "groups":",".join(labels)
                })

    # Chi-square on majority vertical gaze (requires gaze_y_*_pct columns)
    needed = ["gaze_y_up_pct","gaze_y_center_pct","gaze_y_down_pct"]
    for c in needed:
        if c not in aln.columns:
            raise RuntimeError(f"Missing column {c} in {ALN}. Re-run analyze_gaze_blinks.py to regenerate transcript_aligned_metrics.csv with gaze_y_*_pct.")

    def majority_y(r):
        vals = {"up":r["gaze_y_up_pct"], "center":r["gaze_y_center_pct"], "down":r["gaze_y_down_pct"]}
        return max(vals, key=vals.get)

    aln["gaze_y_majority"] = aln.apply(majority_y, axis=1)

    ct_sheets = {}
    for feat in ["time_orientation", "modality"]:
        ct = pd.crosstab(aln[feat], aln["gaze_y_majority"])
        chi2, p, dof, exp = chi2_contingency(ct.to_numpy())
        n = ct.to_numpy().sum()
        v = cramers_v_from_chi2(chi2, n, *ct.shape)
        results.append({
            "test":"chi2_contingency",
            "feature":feat,
            "variable":"gaze_y_majority",
            "chi2":float(chi2),
            "dof":int(dof),
            "p_value":float(p),
            "cramers_v":float(v),
            "n":int(n)
        })
        ct_sheets[f"ct_{feat}_vs_gazeY"] = ct

    # Spearman correlations (segment-level)
    corr_pairs = [("blink_count","gaze_nx_mean"), ("blink_count","gaze_ny_mean"), ("gaze_nx_mean","gaze_ny_mean")]
    for a, b in corr_pairs:
        x = aln[a].astype(float).to_numpy()
        y = aln[b].astype(float).to_numpy()
        rho, p = spearmanr(x, y, nan_policy="omit")
        results.append({
            "test":"spearmanr",
            "feature":"segment_level",
            "variable":f"{a}~{b}",
            "rho":float(rho),
            "p_value":float(p),
            "n":int(np.isfinite(x).sum())
        })

    summary = pd.DataFrame(results)

    with pd.ExcelWriter(OUTXLSX, engine="openpyxl") as xw:
        summary.to_excel(xw, index=False, sheet_name="summary")
        aln.to_excel(xw, index=False, sheet_name="aligned_segments")
        for name, ct in ct_sheets.items():
            ct.to_excel(xw, sheet_name=name)

    print(f"Saved: {OUTXLSX}")

if __name__ == "__main__":
    main()