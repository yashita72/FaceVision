"""
evaluate_facevision.py  --  evaluation of FaceVision (YuNet + SFace) on a folder-per-person dataset.

Put this file in your FaceVision/ folder (next to models/) and run:

    python evaluate_facevision.py --root "path/to/Face Recognition Dataset"

Optional:
    --filter "Original Images"   only use image paths containing this text (the Kaggle dataset has
                                 both "Original Images" and cropped "Faces" folders; pick one)
    --enroll 5                   enrolment images per registered person       (default 5)
    --unknown 6                  number of persons kept OUT of the gallery (impostors)  (default 6)
    --seed 42                    random seed (keeps results reproducible)

Protocol (write this in Section 5.1 of the report; numbers below are the defaults):
  * Persons are split into "registered" (in gallery) and "unknown" (impostors, never enrolled).
  * For each registered person, --enroll images go to the gallery; remaining images are split
    50/50 into VALIDATION and TEST probes.  Impostor images are also split 50/50.
  * The threshold tau is chosen on VALIDATION (best accuracy) and then reported on TEST only.
  * Probe score = max cosine similarity against all gallery embeddings; accept if score >= tau.

Outputs (in ./eval_output): results.json, results_table.md, fig_far_frr.png, fig_similarity_hist.png
"""
import argparse, json, os, random, time
from collections import defaultdict
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ---------------------------------------------------------------- metrics (pure numpy)
def probe_scores(gallery, g_labels, probes):
    """max cosine similarity of every probe to the gallery + the predicted label"""
    g = gallery / np.linalg.norm(gallery, axis=1, keepdims=True)
    p = probes / np.linalg.norm(probes, axis=1, keepdims=True)
    sims = p @ g.T
    idx = sims.argmax(axis=1)
    return sims.max(axis=1), np.array(g_labels)[idx]


def metrics_at(tau, k_scores, k_pred, k_true, u_scores):
    accepted_k = k_scores >= tau
    correct = accepted_k & (k_pred == k_true)
    rejected_known = ~accepted_k                      # genuine user rejected
    misid = accepted_k & (k_pred != k_true)           # accepted but wrong person
    accepted_u = u_scores >= tau                      # impostor accepted
    n_k, n_u = len(k_scores), len(u_scores)
    acc = (correct.sum() + (~accepted_u).sum()) / (n_k + n_u)
    return {
        "tau": float(tau),
        "accuracy": float(acc),
        "FAR": float(accepted_u.mean()) if n_u else float("nan"),
        "FRR": float(rejected_known.mean()),
        "misidentification": float(misid.mean()),
        "known_identification_rate": float(correct.mean()),
    }


def sweep(k_scores, k_pred, k_true, u_scores, taus):
    return [metrics_at(t, k_scores, k_pred, k_true, u_scores) for t in taus]


# ---------------------------------------------------------------- data + embeddings
def list_dataset(root, name_filter):
    by_class = defaultdict(list)
    for dp, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(IMG_EXT):
                path = os.path.join(dp, f)
                if name_filter and name_filter.lower() not in path.lower():
                    continue
                by_class[os.path.basename(dp)].append(path)
    return {k: sorted(v) for k, v in by_class.items() if len(v) >= 3}


def build_models(det_path, rec_path):
    import cv2
    det = cv2.FaceDetectorYN.create(det_path, "", (320, 320), 0.9, 0.3, 5000)
    rec = cv2.FaceRecognizerSF.create(rec_path, "")
    return cv2, det, rec


def embed(cv2, det, rec, path):
    """returns (embedding or None, seconds)"""
    img = cv2.imread(path)
    if img is None:
        return None, 0.0
    t0 = time.perf_counter()
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None, time.perf_counter() - t0
    face = max(faces, key=lambda r: r[2] * r[3])      # largest face
    feat = rec.feature(rec.alignCrop(img, face)).flatten()
    return feat, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--filter", default="")
    ap.add_argument("--enroll", type=int, default=5)
    ap.add_argument("--unknown", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--det", default="models/face_detection_yunet_2023mar.onnx")
    ap.add_argument("--rec", default="models/face_recognition_sface_2021dec.onnx")
    ap.add_argument("--out", default="eval_output")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    data = list_dataset(a.root, a.filter)
    names = sorted(data)
    if len(names) <= a.unknown + 1:
        raise SystemExit(f"Only {len(names)} classes found - check --root / --filter")
    rng.shuffle(names)
    unknown_names = set(names[: a.unknown])
    known_names = names[a.unknown:]
    print(f"Classes found: {len(names)} | registered: {len(known_names)} | unknown (impostors): {len(unknown_names)}")
    print(f"Total images found: {sum(len(v) for v in data.values())}")

    cv2, det, rec = build_models(a.det, a.rec)

    gallery, g_labels = [], []
    val_k, test_k, val_u, test_u = [], [], [], []      # lists of (embedding, label)
    times, no_face, total = [], 0, 0

    for name in names:
        paths = data[name][:]
        rng.shuffle(paths)
        if name in unknown_names:
            probe_paths = paths
        else:
            probe_paths = paths[a.enroll:]
        embs = []
        for p in paths:
            total += 1
            e, dt = embed(cv2, det, rec, p)
            if e is None:
                no_face += 1
            else:
                times.append(dt)
            embs.append((p, e))
        emap = dict(embs)
        if name not in unknown_names:
            for p in paths[: a.enroll]:
                if emap[p] is not None:
                    gallery.append(emap[p]); g_labels.append(name)
        pe = [(emap[p], name) for p in probe_paths if emap[p] is not None]
        half = len(pe) // 2
        (val_u if name in unknown_names else val_k).extend(pe[:half])
        (test_u if name in unknown_names else test_k).extend(pe[half:])

    gallery = np.array(gallery)

    def split(lst):
        return np.array([e for e, _ in lst]), np.array([l for _, l in lst])

    vk_e, vk_l = split(val_k); tk_e, tk_l = split(test_k)
    vu_e, _ = split(val_u);    tu_e, _ = split(test_u)

    vk_s, vk_p = probe_scores(gallery, g_labels, vk_e)
    vu_s, _ = probe_scores(gallery, g_labels, vu_e)
    tk_s, tk_p = probe_scores(gallery, g_labels, tk_e)
    tu_s, _ = probe_scores(gallery, g_labels, tu_e)

    taus = np.round(np.arange(0.10, 0.80, 0.01), 3)
    val_sweep = sweep(vk_s, vk_p, vk_l, vu_s, taus)
    best = max(val_sweep, key=lambda m: m["accuracy"])
    tau_sel = best["tau"]
    print(f"\nThreshold chosen on VALIDATION set: tau = {tau_sel}  (val accuracy {best['accuracy']:.4f})")

    report_taus = sorted(set([0.30, 0.363, 0.45, round(tau_sel, 3)]))
    fps = 1.0 / np.mean(times) if times else float("nan")
    rows = []
    for t in report_taus:
        m = metrics_at(t, tk_s, tk_p, tk_l, tu_s)
        m["FPS"] = float(fps)
        m["selected"] = abs(t - tau_sel) < 1e-9
        rows.append(m)

    summary = {
        "classes_total": len(names), "registered_persons": len(known_names), "unknown_persons": len(unknown_names),
        "images_total": total, "images_without_detected_face": no_face,
        "gallery_embeddings": int(len(gallery)),
        "val_known_probes": int(len(vk_e)), "val_unknown_probes": int(len(vu_e)),
        "test_known_probes": int(len(tk_e)), "test_unknown_probes": int(len(tu_e)),
        "avg_time_per_image_ms": float(np.mean(times) * 1000) if times else None,
        "FPS_detection_plus_embedding": float(fps),
        "tau_selected_on_validation": tau_sel,
        "test_results": rows,
        "settings": {"enroll_per_person": a.enroll, "seed": a.seed, "filter": a.filter},
    }
    os.makedirs(a.out, exist_ok=True)
    json.dump(summary, open(os.path.join(a.out, "results.json"), "w"), indent=2)

    # markdown table to paste into Table 6
    md = ["| Threshold | Accuracy (%) | FAR (%) | FRR (%) | Speed (FPS) |", "|---|---|---|---|---|"]
    for r in rows:
        tag = " (selected)" if r["selected"] else ""
        md.append(f"| {r['tau']}{tag} | {r['accuracy']*100:.2f} | {r['FAR']*100:.2f} | {r['FRR']*100:.2f} | {r['FPS']:.1f} |")
    open(os.path.join(a.out, "results_table.md"), "w").write("\n".join(md))

    # figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tst = sweep(tk_s, tk_p, tk_l, tu_s, taus)
        plt.figure(figsize=(6, 4))
        plt.plot(taus, [m["FAR"] * 100 for m in tst], label="FAR")
        plt.plot(taus, [m["FRR"] * 100 for m in tst], label="FRR")
        plt.axvline(tau_sel, ls="--", c="gray", label=f"selected τ = {tau_sel}")
        plt.xlabel("Cosine-similarity threshold τ"); plt.ylabel("Error rate (%)")
        plt.title("FAR and FRR versus threshold (test set)"); plt.legend(); plt.grid(alpha=.3)
        plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig_far_frr.png"), dpi=200); plt.close()

        plt.figure(figsize=(6, 4))
        plt.hist(tk_s, bins=30, alpha=.7, label="Registered persons (genuine)")
        plt.hist(tu_s, bins=30, alpha=.7, label="Unknown persons (impostor)")
        plt.axvline(tau_sel, ls="--", c="k", label=f"τ = {tau_sel}")
        plt.xlabel("Maximum cosine similarity to gallery"); plt.ylabel("Number of probe images")
        plt.title("Similarity score distribution (test set)"); plt.legend()
        plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig_similarity_hist.png"), dpi=200); plt.close()
    except Exception as ex:
        print("Plotting skipped:", ex)

    print("\n=== SUMMARY (copy these into the report) ===")
    for k, v in summary.items():
        if k != "test_results":
            print(f"{k}: {v}")
    print("\nTest-set table (Table 6):\n" + "\n".join(md))
    print(f"\nFiles saved in ./{a.out}/")


if __name__ == "__main__":
    main()
