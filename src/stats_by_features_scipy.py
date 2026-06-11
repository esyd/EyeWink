import os
import numpy as np
import pandas as pd
from scipy.stats import kruskal, chi2_contingency

ALN = "transcript_aligned_metrics.csv"
SEM = "transcript_semantic_clusters.csv"

def require(p):
    if not os.path.exists(p):
        raise FileNotFoundError(p)

def assign_cluster(t, sem):
    for r in sem.itertuples():
        if t >= float(r.t_start_sec) and t < float(r.t_end_sec):
            return r.cluster_id
    return None

def main():
    require(ALN); require(SEM)

    aln = pd.read_csv(ALN)
    sem = pd.read_csv(SEM).sort_values("t_start_sec").reset_index(drop=True)

    # add cluster_id to each transcript segment by its start time
    aln["cluster_id"] = aln["t_start"].apply(lambda t: assign_cluster(float(t), sem))

    key = sem[["cluster_id","time_orientation","modality"]].drop_duplicates()
    aln = aln.merge(key, on="cluster_id", how="left")

    # remove empty segments
    aln = aln[aln["frames"] > 0].copy()

    results = []

    # continuous metrics (segment-level)
    for feat in ["time_orientation", "modality"]:
        for var in ["gaze_nx_mean", "gaze_ny_mean", "blink_count"]:
            groups = []
            labels = []
            for name, sub in aln.groupby(feat):
                x = sub[var].astype(float).to_numpy()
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
                    "p":float(p),
                    "groups":",".join(labels)
                })

    # categorical: majority vertical gaze per segment
    needed = ["gaze_y_up_pct","gaze_y_center_pct","gaze_y_down_pct"]
    for c in needed:
        if c not in aln.columns:
            raise RuntimeError(f"Missing column {c} in {ALN}. Re-run analyze_gaze_blinks.py after updating it to output gaze_y_*_pct.")

    def majority_y(r):
        vals = {"up":r["gaze_y_up_pct"], "center":r["gaze_y_center_pct"], "down":r["gaze_y_down_pct"]}
        return max(vals, key=vals.get)

    aln["gaze_y_majority"] = aln.apply(majority_y, axis=1)

    for feat in ["time_orientation", "modality"]:
        ct = pd.crosstab(aln[feat], aln["gaze_y_majority"])
        chi2, p, dof, exp = chi2_contingency(ct.to_numpy())
        results.append({
            "test":"chi2",
            "feature":feat,
            "variable":"gaze_y_majority",
            "chi2":float(chi2),
            "dof":int(dof),
            "p":float(p)
        })
        ct.to_csv(f"stats_ct_{feat}_vs_gaze_y_majority.csv", encoding="utf-8", index=True)

    pd.DataFrame(results).to_csv("stats_by_features_scipy.csv", index=False, encoding="utf-8")
    aln.to_csv("transcript_aligned_metrics_with_features.csv", index=False, encoding="utf-8")
    print("Saved: stats_by_features_scipy.csv, transcript_aligned_metrics_with_features.csv, stats_ct_* tables")

if __name__ == "__main__":
    main()