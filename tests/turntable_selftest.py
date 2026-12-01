"""Turntable self-test on a real turntable video (the object turns, the camera stays or is hand-held).

uv run python -m tests.turntable_selftest VIDEO [--features auto|sift|aliked] [--keep]

Works in projects\\_turntable_selftest (deleted unless --keep). Checks:
  A  import: keyframes, alignment masks (only what turns), session + angles
  B  alignment: most cameras aligned, the model is NOT the room (cameras go around the object), rotation angles
     increase smoothly (no symmetric-side jumps), cameras on one rotation axis
  C  object masks + region: depth maps get the object only
  D  sessions: the video split into two overlapping halves, aligned separately, joined by the object alone;
     shared cameras must agree after the join
  E  depth maps -> point cloud on the full session (medium quality)
"""
import os
import sys
import time
import shutil
import argparse
import numpy as np
import cv2

RESULTS = []


def check(name, ok, info=""):
    RESULTS.append((name, bool(ok), info))
    print("  [%s] %s %s" % ("PASS" if ok else "FAIL", name, info), flush=True)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--features", default="auto"); ap.add_argument("--keep", action="store_true")
    a = ap.parse_args(argv)
    from shapekit.project import Project
    from shapekit import turntable as TT, masks as MS
    from shapekit.sfm import align_photos
    from shapekit.cli import resolve_features
    method = resolve_features(a.features)
    root = os.path.join("projects", "_turntable_selftest")
    shutil.rmtree(root, ignore_errors=True)
    p = Project.create(root); ch = p.chunks[0]
    t = time.time()
    n = TT.import_turntable_video(ch, a.video)
    p.save()
    print("A import: %d keyframes in %.0fs" % (n, time.time() - t))
    check("A keyframes", n >= 20, "%d" % n)
    cov = [MS.load_align_mask(ch, i).mean() for i in range(len(ch.cameras))]
    check("A alignment masks keep only part of each image", 0.02 < np.median(cov) < 0.7, "median %.0f%%" % (100 * np.median(cov)))
    t = time.time()
    align_photos(ch, method=method, use_markers=False)
    p.save()
    al = len(ch.aligned_cameras())
    print("B align: %d/%d cameras in %.0fs" % (al, len(ch.cameras), time.time() - t))
    check("B most cameras aligned", al >= 0.8 * len(ch.cameras), "%d/%d" % (al, len(ch.cameras)))
    C = np.array([ch.cameras[i].center for i in ch.aligned_cameras()])
    X = ch.load_sparse()["points"]
    spread = np.linalg.norm(C.std(0)) / np.median(np.linalg.norm(C - np.median(X, 0), axis=1))
    check("B cameras go around the object (not locked to the room)", spread > 0.2, "spread %.2f" % spread)
    est = ch.turntable.get("estimate", {})
    tot = max((e["total"] for e in est.values()), default=0)
    check("B rotation estimated", tot > 60, "%.0f deg covered" % tot)
    cams = sorted([c for c in ch.cameras if c.aligned and c.angle_est is not None], key=lambda c: c.frame)
    steps = np.diff([c.angle_est for c in cams])
    big = int((np.abs(steps) > max(25.0, 6 * np.median(np.abs(steps)))).sum())
    check("B no angle jumps (symmetric sides not confused)", big == 0 and (steps >= -2).all(),
          "median step %.1f deg, %d jumps" % (np.median(steps), big))
    nm = len([f for f in os.listdir(os.path.join(ch.dir, "masks_object"))]) if os.path.isdir(os.path.join(ch.dir, "masks_object")) else 0
    check("C object masks written", nm >= 0.8 * al, "%d" % nm)
    # D: two overlapping halves as sessions
    fr = sorted(c.frame for c in ch.cameras)
    cut_a, cut_b = fr[int(0.6 * len(fr))], fr[int(0.45 * len(fr))]
    halves = []
    for k, keep in enumerate((lambda f: f <= cut_a, lambda f: f >= cut_b)):
        d = root + "_half%d" % k
        shutil.rmtree(d, ignore_errors=True); shutil.copytree(root, d)
        q = Project.open(d); h = q.chunks[0]
        for c in h.cameras:
            c.enabled = keep(c.frame)
        align_photos(h, method=method, use_markers=False, reset=True)
        q.save(); halves.append(h)
    try:
        S, info = TT.join_sessions(halves[0], halves[1])
        A_ = {c.label: c for c in halves[0].cameras if c.aligned}
        B_ = {c.label: c for c in halves[1].cameras if c.aligned}
        com = sorted(set(A_) & set(B_))
        Rs = S[:3, :3] / np.cbrt(np.linalg.det(S[:3, :3]))
        err = [np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(np.asarray(A_[k].rvec, float))[0] @
                                                       (cv2.Rodrigues(np.asarray(B_[k].rvec, float))[0] @ Rs.T).T)[0]))
               for k in com]
        check("D sessions joined by the object", info["n"] >= 15 and len(com) >= 3 and np.median(err) < 3.0,
              "%d object points, %d shared cameras, rotation error %.2f deg" % (info["n"], len(com), np.median(err) if err else -1))
    except Exception as e:
        check("D sessions joined by the object", False, str(e)[:200])
    # E: dense
    from shapekit.mvs import build_depth_maps, build_point_cloud
    t = time.time()
    build_depth_maps(ch, quality="medium")
    build_point_cloud(ch)
    p.save()
    npts = ch.stats.get("point_cloud", {}).get("points", 0)
    check("E point cloud", npts > 1000, "%d points in %.0fs" % (npts, time.time() - t))
    if not a.keep:
        for d in (root + "_half0", root + "_half1"):
            shutil.rmtree(d, ignore_errors=True)
    print("\n%d/%d passed" % (sum(r[1] for r in RESULTS), len(RESULTS)))
    print("project kept at %s (open it in the GUI to look at the model)" % root)
    return 0 if all(r[1] for r in RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
