import sys, os, math, re
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

VIDEO = sys.argv[1]
TRANSCRIPT = sys.argv[2] if len(sys.argv) > 2 else None

MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")
SEM_CLUSTERS_CSV = os.path.join(os.path.dirname(__file__), "transcript_semantic_clusters.csv")

# FaceMesh topology indices (478 landmarks)
# EAR uses:
L_EAR = [33, 133, 159, 145]
R_EAR = [362, 263, 386, 374]
# Iris indices:
L_IRIS = list(range(468, 473))
R_IRIS = list(range(473, 478))

# Thresholds (tune later)
NX_L, NX_R = 0.42, 0.58         # left/center/right
NY_U, NY_D = 0.42, 0.58         # up/center/down
EAR_THR = 0.20
MIN_BLINK_FRAMES = 2

def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def eye_ear(pts, eye_idx):
    p1 = pts[eye_idx[0]]
    p2 = pts[eye_idx[1]]
    p3 = pts[eye_idx[2]]
    p4 = pts[eye_idx[3]]
    return dist(p3, p4) / (dist(p1, p2) + 1e-6)

def mean_point(pts, idxs):
    xs = [pts[i][0] for i in idxs]
    ys = [pts[i][1] for i in idxs]
    return (float(np.mean(xs)), float(np.mean(ys)))

def parse_timecode(s: str):
    s = s.strip()
    m = re.match(r"^(\d+):([0-5]\d)(?::([0-5]\d))?$", s)
    if not m:
        return None
    a = int(m.group(1))
    b = int(m.group(2))
    c = m.group(3)
    if c is None:         # m:ss
        return a*60 + b
    else:                 # h:mm:ss
        return a*3600 + b*60 + int(c)

def load_transcript(path: str):
    segments = []
    cur_t = None
    cur_lines = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.rstrip("\n")
            tc = parse_timecode(line.strip())
            if tc is not None:
                if cur_t is not None:
                    text = " ".join([x.strip() for x in cur_lines if x.strip()])
                    segments.append((cur_t, text))
                cur_t = tc
                cur_lines = []
            else:
                low = line.strip().lower()
                if low in ["пошук у відео", "[music]"] or low == "":
                    continue
                cur_lines.append(line)
    if cur_t is not None:
        text = " ".join([x.strip() for x in cur_lines if x.strip()])
        segments.append((cur_t, text))

    out = []
    for i, (t, text) in enumerate(segments):
        t_end = segments[i+1][0] if i+1 < len(segments) else None
        out.append({"t_start": float(t), "t_end": float(t_end) if t_end is not None else np.nan, "text": text})
    return pd.DataFrame(out)

def load_semantic_clusters(path: str):
    if not os.path.exists(path):
        return None
    cl = pd.read_csv(path).sort_values("t_start_sec").reset_index(drop=True)
    return cl

def assign_cluster_id(t, cl_df):
    if cl_df is None:
        return None
    # linear scan is ok for short lists
    for r in cl_df.itertuples():
        if float(t) >= float(r.t_start_sec) and float(t) < float(r.t_end_sec):
            return r.cluster_id
    return None

def landmarker_create():
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_faces=1
    )
    return FaceLandmarker.create_from_options(options)

def classify_gaze(nx, ny):
    # horizontal
    if nx < NX_L:
        gx = "left"
    elif nx > NX_R:
        gx = "right"
    else:
        gx = "center"

    # vertical (smaller ny -> closer to upper eyelid)
    if ny < NY_U:
        gy = "up"
    elif ny > NY_D:
        gy = "down"
    else:
        gy = "center"

    # 9-way
    if gx == "center" and gy == "center":
        g9 = "center"
    elif gx == "center":
        g9 = gy                # up / down
    elif gy == "center":
        g9 = gx                # left / right
    else:
        g9 = f"{gy}_{gx}"      # up_left, up_right, down_left, down_right

    return gx, gy, g9

def detect_blinks(df):
    blink = []
    in_blink = False
    start = None
    count = 0

    for i, r in df.iterrows():
        if not r["face_ok"] or np.isnan(r["ear"]):
            if in_blink:
                in_blink = False
                blink.append((start, df.loc[i-1, "t_sec"]))
            continue

        if r["ear"] < EAR_THR:
            if not in_blink:
                in_blink = True
                start = r["t_sec"]
                count = 1
            else:
                count += 1
        else:
            if in_blink and count >= MIN_BLINK_FRAMES:
                blink.append((start, df.loc[i-1, "t_sec"]))
            in_blink = False

    return pd.DataFrame(blink, columns=["blink_start_sec", "blink_end_sec"])

def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Missing model: {MODEL_PATH}")

    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    rows = []
    with landmarker_create() as landmarker:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t = frame_idx / fps
            ts_ms = int(round(t * 1000.0))

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            res = landmarker.detect_for_video(mp_image, ts_ms)

            if not res.face_landmarks:
                rows.append([t, False, np.nan, np.nan, np.nan, None, None, "no_face"])
                frame_idx += 1
                continue

            lms = res.face_landmarks[0]
            pts = [(lm.x * w, lm.y * h) for lm in lms]

            ear_l = eye_ear(pts, L_EAR)
            ear_r = eye_ear(pts, R_EAR)
            ear = (ear_l + ear_r) / 2.0

            # iris centers
            l_iris = mean_point(pts, L_IRIS)
            r_iris = mean_point(pts, R_IRIS)

            # corners for nx
            l_c1 = pts[33];  l_c2 = pts[133]
            r_c1 = pts[362]; r_c2 = pts[263]

            def norm_x(iris, c1, c2):
                x1, x2 = c1[0], c2[0]
                return (iris[0] - min(x1, x2)) / (abs(x2 - x1) + 1e-6)

            nx_l = norm_x(l_iris, l_c1, l_c2)
            nx_r = norm_x(r_iris, r_c1, r_c2)
            nx = (nx_l + nx_r) / 2.0

            # upper/lower eyelid for ny
            l_up = pts[159]; l_lo = pts[145]
            r_up = pts[386]; r_lo = pts[374]

            def norm_y(iris, up, low):
                y1, y2 = up[1], low[1]
                return (iris[1] - min(y1, y2)) / (abs(y2 - y1) + 1e-6)

            ny_l = norm_y(l_iris, l_up, l_lo)
            ny_r = norm_y(r_iris, r_up, r_lo)
            ny = (ny_l + ny_r) / 2.0

            gx, gy, g9 = classify_gaze(nx, ny)

            rows.append([t, True, ear, nx, ny, gx, gy, g9])
            frame_idx += 1

    cap.release()

    df = pd.DataFrame(rows, columns=[
        "t_sec", "face_ok", "ear",
        "gaze_nx", "gaze_ny",
        "gaze_x", "gaze_y", "gaze_9"
    ])
    df.to_csv("frame_metrics.csv", index=False, encoding="utf-8")

    blinks_df = detect_blinks(df)
    blinks_df.to_csv("blink_events.csv", index=False, encoding="utf-8")

    # Segment alignment (optional)
    if TRANSCRIPT:
        seg = load_transcript(TRANSCRIPT)

        if seg["t_end"].isna().any():
            vid_len = float(df["t_sec"].max())
            seg.loc[seg["t_end"].isna(), "t_end"] = vid_len + 1e-3

        summaries = []
        for _, s in seg.iterrows():
            a, b = float(s["t_start"]), float(s["t_end"])
            sub = df[(df["t_sec"] >= a) & (df["t_sec"] < b) & (df["face_ok"])].copy()

            if len(sub) == 0:
                summaries.append({
                    "t_start": a, "t_end": b, "text": s["text"],
                    "frames": 0,
                    "gaze_nx_mean": np.nan, "gaze_ny_mean": np.nan,
                    "gaze_x_left_pct": np.nan, "gaze_x_center_pct": np.nan, "gaze_x_right_pct": np.nan,
                    "gaze_y_up_pct": np.nan, "gaze_y_center_pct": np.nan, "gaze_y_down_pct": np.nan,
                    "blink_count": 0
                })
                continue

            counts_x = sub["gaze_x"].value_counts(normalize=True)
            counts_y = sub["gaze_y"].value_counts(normalize=True)

            blink_count = int(((blinks_df["blink_start_sec"] < b) & (blinks_df["blink_end_sec"] >= a)).sum())

            summaries.append({
                "t_start": a, "t_end": b, "text": s["text"],
                "frames": int(len(sub)),
                "gaze_nx_mean": float(sub["gaze_nx"].mean()),
                "gaze_ny_mean": float(sub["gaze_ny"].mean()),
                "gaze_x_left_pct":  float(counts_x.get("left", 0.0)),
                "gaze_x_center_pct":float(counts_x.get("center", 0.0)),
                "gaze_x_right_pct": float(counts_x.get("right", 0.0)),
                "gaze_y_up_pct":    float(counts_y.get("up", 0.0)),
                "gaze_y_center_pct":float(counts_y.get("center", 0.0)),
                "gaze_y_down_pct":  float(counts_y.get("down", 0.0)),
                "blink_count": blink_count
            })

        out = pd.DataFrame(summaries)
        out.to_csv("transcript_aligned_metrics.csv", index=False, encoding="utf-8")

        # Cluster-level aggregation (optional, requires transcript_semantic_clusters.csv)
        cl = load_semantic_clusters(SEM_CLUSTERS_CSV)
        if cl is not None and len(out) > 0:
            agg_rows = []
            for r in cl.itertuples():
                a, b = float(r.t_start_sec), float(r.t_end_sec)
                sub = out[(out["t_start"] >= a) & (out["t_end"] <= b)].copy()
                if len(sub) == 0:
                    continue

                w = sub["frames"].astype(float)
                wsum = float(np.sum(w)) if float(np.sum(w)) > 0 else np.nan

                def wavg(col):
                    x = sub[col].astype(float).to_numpy()
                    ww = w.to_numpy()
                    if not np.isfinite(wsum):
                        return np.nan
                    return float(np.nansum(x * ww) / (wsum + 1e-12))

                agg_rows.append({
                    "cluster_id": r.cluster_id,
                    "title": r.title,
                    "time_orientation": r.time_orientation,
                    "modality": r.modality,
                    "frames": int(np.nansum(sub["frames"])),
                    "gaze_nx_mean": wavg("gaze_nx_mean"),
                    "gaze_ny_mean": wavg("gaze_ny_mean"),
                    "gaze_x_left_pct": wavg("gaze_x_left_pct"),
                    "gaze_x_center_pct": wavg("gaze_x_center_pct"),
                    "gaze_x_right_pct": wavg("gaze_x_right_pct"),
                    "gaze_y_up_pct": wavg("gaze_y_up_pct"),
                    "gaze_y_center_pct": wavg("gaze_y_center_pct"),
                    "gaze_y_down_pct": wavg("gaze_y_down_pct"),
                    "blink_count": int(np.nansum(sub["blink_count"]))
                })

            cl_out = pd.DataFrame(agg_rows).sort_values("cluster_id")
            cl_out.to_csv("cluster_level_metrics.csv", index=False, encoding="utf-8")

    print("Saved: frame_metrics.csv, blink_events.csv, transcript_aligned_metrics.csv (if transcript), cluster_level_metrics.csv (if semantic clusters)")

if __name__ == "__main__":
    main()