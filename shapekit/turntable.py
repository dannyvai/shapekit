"""Turntable capture: the object turns, the camera stays (on a tripod or hand-held).

Photogrammetry assumes a static scene and a moving camera. On a turntable that is only true for what turns with
the platter: the room around it is static relative to the camera and, if it is allowed into matching, alignment
locks onto the room (all cameras end up at one spot). So for turntable videos:

  * every keyframe gets a *motion mask* (keep = turns with the platter): frames around the keyframe are warped onto
    it with the camera's own shake removed (estimated from the image border, which shows the room), and the pixels
    whose appearance changes while the platter turns are kept;
  * keyframes are chosen by how far the *object* turned (the camera shake is subtracted), not by image motion;
  * the rotation angle of each keyframe is known when the turntable speed is given (motorised turntables),
    otherwise it is estimated after alignment;
  * after alignment the cameras are checked against the turntable geometry: one rotation axis, angles increasing
    in one direction. Cameras that break it (a symmetric object matched to the wrong side, a bad registration) are
    dropped.

Several videos of one object in different poses (upright, then flipped to see the bottom) are *sessions*: each is
aligned on its own (the platter helps inside a session) and the sessions are joined using the object only, because
the object moved on the platter between them (see join_sessions).
"""
import os
import subprocess
import tempfile
import time
import numpy as np
import cv2

from .util import log

DEFAULTS = dict(step_deg=4.0, deg_per_s=0.0, direction="ccw", mask_dilate=0.02, pair_deg=40.0)


# ----------------------------------------------------------------------------- decoding
def decode_gray(path, width=480, max_frames=2400):
    """All frames of a video as a uint8 array (N, h, w) at `width` (stride so that at most max_frames are kept).
    Returns (frames, frame_numbers, info)."""
    from .video import probe
    from .ffmpeg import ffmpeg_bin, passthrough
    info = probe(path)
    w = min(width, info["width"]) // 2 * 2
    h = int(round(info["height"] * w / info["width"] / 2)) * 2
    stride = max(1, int(np.ceil(max(info["frames"], 1) / max_frames)))
    cmd = [ffmpeg_bin(), "-v", "error", "-i", path, "-vf", "scale=%d:%d,format=gray" % (w, h),
           *passthrough(), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    errf = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf, bufsize=w * h * 4,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    frames, nums, n = [], [], -1
    while True:
        buf = proc.stdout.read(w * h)
        if len(buf) < w * h:
            break
        n += 1
        if n % stride == 0:
            frames.append(np.frombuffer(buf, np.uint8).reshape(h, w).copy())
            nums.append(n)
    proc.stdout.close(); proc.wait(); errf.close()
    if not frames:
        raise RuntimeError("could not decode %s" % path)
    return np.stack(frames), np.array(nums), info


# ----------------------------------------------------------------------------- camera shake
def border_mask(h, w, top=0.22, side=0.14):
    """Where the room is: top strip and left / right strips (the object is framed in the middle; the bottom is
    often the platter, so it is not used)."""
    m = np.zeros((h, w), np.uint8)
    m[:int(top * h)] = 255
    m[:, :int(side * w)] = 255
    m[:, w - int(side * w):] = 255
    return m


def room_mask(frames, samples=60):
    """Where the static room is: the image border (top strip and side strips, plus the bottom strip), minus
    whatever changes a lot over the whole video -- the platter when it reaches the image edge (portrait video,
    close framing), a hand turning the platter. Hand-held shake changes the room only a little compared with
    things that really move."""
    n, h, w = frames.shape
    idx = np.linspace(0, n - 1, min(samples, n)).astype(int)
    small = np.stack([cv2.GaussianBlur(cv2.resize(frames[i], (w // 4, h // 4), interpolation=cv2.INTER_AREA),
                                       (5, 5), 0).astype(np.float32) for i in idx])
    S = cv2.resize(small.std(0), (w, h), interpolation=cv2.INTER_LINEAR)
    cand = border_mask(h, w).copy()
    cand[h - int(0.12 * h):] = 255
    c = cand > 0
    lim = 1.5 * float(np.median(S[c])) + 2.0
    m = (c & (S <= lim)).astype(np.uint8) * 255
    if (m > 0).sum() < 0.03 * h * w:                     # nothing static found: fall back to the plain border
        return border_mask(h, w)
    return cv2.erode(m, np.ones((5, 5), np.uint8))


class Stabilizer:
    """Camera motion between frames, measured on the room (static image border): homography b -> a."""

    def __init__(self, frames):
        self.frames = frames
        self.bmask = room_mask(frames)
        self.cache = {}

    def H(self, a, b):
        """Homography mapping pixel coordinates of frame b onto frame a (identity if not measurable)."""
        if a == b:
            return np.eye(3)
        key = (a, b)
        if key in self.cache:
            return self.cache[key]
        fa, fb = self.frames[a], self.frames[b]
        p = cv2.goodFeaturesToTrack(fb, 400, 0.01, 6, mask=self.bmask)
        H = np.eye(3)
        if p is not None and len(p) >= 12:
            q, st, _ = cv2.calcOpticalFlowPyrLK(fb, fa, p, None, winSize=(21, 21), maxLevel=3)
            ok = st.ravel() == 1
            if ok.sum() >= 12:
                M, inl = cv2.estimateAffinePartial2D(p[ok], q[ok], method=cv2.RANSAC, ransacReprojThreshold=1.5)
                if M is not None and inl is not None and inl.sum() >= 10:
                    H = np.vstack([M, [0, 0, 1]])
        self.cache[key] = H
        return H


# ----------------------------------------------------------------------------- motion masks
def motion_mask(frames, k, stab, window=None, sample=8, thresh=None, tol_px=1):
    """Keep-mask (bool, frame size) of what moves with the platter in frame index k.

    The frames around k are warped onto k (camera shake removed); the per-pixel median of the warped frames is the
    static room. Pixels that differ from it in frame k, or vary a lot across the window, turn with the platter.
    Objects on the rotation axis still change appearance while turning, which plain optical flow would miss."""
    n, h, w = frames.shape
    window = window or max(4, n // 40)
    idx = np.unique(np.clip(np.linspace(k - window, k + window, 2 * sample + 1).round().astype(int), 0, n - 1))
    idx = idx[idx != k]
    blur = lambda g: cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
    # tolerance for the camera shake that a single homography cannot remove (the room is not flat): every
    # comparison uses the min / max over a small neighbourhood, so an edge that moved by ~2 px is not "change"
    tol = np.ones((2 * tol_px + 1, 2 * tol_px + 1), np.uint8)
    fk = blur(frames[k])
    lo, hi = [], []
    for j in idx:
        Hm = stab.H(k, j)
        wj = cv2.warpPerspective(blur(frames[j]), Hm, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        lo.append(cv2.erode(wj, tol)); hi.append(cv2.dilate(wj, tol))
    lo, hi = np.stack(lo), np.stack(hi)
    bg_lo, bg_hi = np.median(lo, 0), np.median(hi, 0)
    diff = np.maximum(np.maximum(fk - bg_hi, bg_lo - fk), 0)
    spread = np.maximum(np.percentile(lo, 85, axis=0) - np.percentile(hi, 15, axis=0), 0)
    score = np.maximum(diff, 0.7 * spread)
    if thresh is None:
        # noise level from the room (border), where nothing should change
        b = score[stab.bmask > 0]
        thresh = max(10.0, 4.0 * float(np.percentile(b, 75)) + 4.0)
    m = (score > thresh).astype(np.uint8)
    return m, score


def clean_mask(m, dilate_frac=0.02, min_area_frac=0.002):
    """Noise removal, closing of thin gaps (lattices, holes in untextured areas), dilation."""
    h, w = m.shape
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    r = max(3, int(0.025 * w))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros((h, w), bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    # everything sizeable that moves is kept (the object and the things on the platter are separate blobs);
    # thin leftovers of the room (edges the shake removal missed) are removed by the opening above / the size limit
    keep = np.zeros(n, bool)
    keep[1:] = areas >= min_area_frac * h * w
    m = keep[lab].astype(np.uint8)
    # fill holes (untextured platter areas inside the moving region)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = np.zeros_like(m)
    cv2.drawContours(m, cs, -1, 1, cv2.FILLED)
    d = max(1, int(dilate_frac * w))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)))
    return m.astype(bool)


# ----------------------------------------------------------------------------- object motion / keyframes
def object_motion(frames, stab):
    """Per analysed frame: how far the turning part moved since the previous frame (pixels at analysis size),
    with the camera's own motion removed. 80th percentile of the tracked points in the middle of the image:
    the platter's outer parts move the most, so this is roughly proportional to the rotation angle."""
    n, h, w = frames.shape
    centre = 255 - stab.bmask
    out = np.zeros(n)
    for k in range(1, n):
        a, b = frames[k - 1], frames[k]
        # fresh points every frame: tracked points drift onto the static room (the turning ones leave the view
        # or get occluded) and the motion would be underestimated, worst when the platter turns fast
        p = cv2.goodFeaturesToTrack(a, 400, 0.01, 6, mask=centre)
        if p is None:
            continue
        q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=3)
        ok = st.ravel() == 1
        if ok.sum() < 8:
            continue
        Hm = stab.H(k, k - 1)                                   # camera motion k-1 -> k
        pred = cv2.perspectiveTransform(p[ok].reshape(-1, 1, 2).astype(np.float32), Hm.astype(np.float32))
        r = np.linalg.norm((q[ok] - pred).reshape(-1, 2), axis=1)
        out[k] = float(np.percentile(r, 80))
        stab.cache.pop((k, k - 1), None)                       # consecutive pairs are not needed again
    return out


def object_rotation(frames, stab, lag=6, min_moving_px=0.8):
    """Cumulative rotation angle (degrees) of the platter at every analysed frame, measured from the video alone.

    The platter is a plane turning about its normal. Seen by a (nearly) fixed camera, the image of a plane rotation
    is a homography H = A Rz(theta) A^-1 -- similar to a rotation, so its complex eigenvalues have the argument
    +-theta whatever the viewing angle. Every `lag` frames, points that moved (after the camera shake is removed;
    the static room would otherwise win the fit) give H by RANSAC (the platter and what lies flat on it dominate;
    the object's own points and a hand are outliers), and the angles are summed. Returns (angles, ok fraction)."""
    n, h, w = frames.shape
    centre = 255 - stab.bmask
    step = np.zeros(n)
    tried = ok = 0
    for k in range(lag, n, lag):
        a, b = frames[k - lag], frames[k]
        tried += 1
        p = cv2.goodFeaturesToTrack(a, 500, 0.01, 5, mask=centre)
        if p is None:
            continue
        q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=3)
        g = st.ravel() == 1
        if g.sum() < 15:
            continue
        pp = cv2.perspectiveTransform(p[g].astype(np.float32), stab.H(k, k - lag).astype(np.float32))
        qq = q[g]
        mv = np.linalg.norm((qq - pp).reshape(-1, 2), axis=1) > min_moving_px
        if mv.sum() < 15:
            ok += 1                                     # nothing turns (a pause): 0 degrees
            continue
        Hp, inl = cv2.findHomography(pp[mv], qq[mv], cv2.RANSAC, 1.5)
        if Hp is None or inl is None or inl.sum() < 12:
            continue
        ev = np.linalg.eigvals(Hp)
        cx = ev[np.abs(ev.imag) > 1e-9]
        step[k] = np.degrees(abs(np.angle(cx[0]))) if len(cx) == 2 else 0.0
        ok += 1
    # angles are measured every `lag` frames: interpolate in between (with a step function, fast turning would
    # jump over keyframe targets and leave gaps)
    grid = np.r_[0, np.arange(lag, n, lag)]
    cum = np.cumsum(step)[grid]
    return np.interp(np.arange(n), grid, cum), ok / max(tried, 1)


def choose_keyframes(motion, sharp, shift_px, lo=0.6):
    """Indices of keyframes: a new one once the object moved `shift_px`; within the window between lo x and 1 x
    the target motion, the sharpest frame wins. Frames where nothing turns add no keyframes."""
    travel = np.cumsum(motion)
    keys, start = [], 0
    first_t = travel[0]
    # first keyframe: sharpest frame before the object has moved 40 % of the target
    cand = np.where(travel - first_t <= 0.4 * shift_px)[0]
    k0 = int(cand[np.argmax(sharp[cand])]) if len(cand) else 0
    keys.append(k0)
    while True:
        t0 = travel[keys[-1]]
        cand = np.where((travel - t0 >= lo * shift_px) & (travel - t0 <= shift_px))[0]
        if len(cand) == 0:
            nxt = np.where(travel - t0 > shift_px)[0]
            if len(nxt) == 0:
                break
            cand = nxt[:1]
        keys.append(int(cand[np.argmax(sharp[cand])]))
    return np.array(sorted(set(keys)))


def choose_keyframes_by_angle(angles, sharp, step_deg):
    """Known angles (motorised turntable): one keyframe per `step_deg`, the sharpest within +-40 % of a step."""
    keys = []
    for target in np.arange(angles.min(), angles.max() + 1e-9, step_deg):
        cand = np.where(np.abs(angles - target) <= 0.4 * step_deg)[0]
        if len(cand):
            keys.append(int(cand[np.argmax(sharp[cand])]))
    return np.array(sorted(set(keys)))


def decode_for_turntable(path, width=480, sharp_width=1280, max_frames=2400):
    """Analysis frames (gray, `width`) + per-frame sharpness measured at `sharp_width` (fine motion blur disappears
    when downscaled). Returns frames, frame numbers, sharpness, info."""
    from .video import probe, sharpness
    from .ffmpeg import ffmpeg_bin, passthrough
    info = probe(path)
    sw = min(sharp_width, info["width"]) // 2 * 2
    sh = int(round(info["height"] * sw / info["width"] / 2)) * 2
    w = min(width, sw) // 2 * 2
    h = int(round(info["height"] * w / info["width"] / 2)) * 2
    stride = max(1, int(np.ceil(max(info["frames"], 1) / max_frames)))
    cmd = [ffmpeg_bin(), "-v", "error", "-i", path, "-vf", "scale=%d:%d,format=gray" % (sw, sh),
           *passthrough(), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    errf = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf, bufsize=sw * sh * 4,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    frames, nums, sharp, n = [], [], [], -1
    while True:
        buf = proc.stdout.read(sw * sh)
        if len(buf) < sw * sh:
            break
        n += 1
        if n % stride:
            continue
        full = np.frombuffer(buf, np.uint8).reshape(sh, sw)
        sharp.append(sharpness(full))
        frames.append(cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA))
        nums.append(n)
        if len(nums) % 300 == 0:
            log("  analysed %d/%d frames" % (n, info["frames"]))
    proc.stdout.close(); rc = proc.wait()
    errf.seek(0); err = errf.read().decode("utf-8", "replace").strip(); errf.close()
    if not frames:
        raise RuntimeError("ffmpeg could not decode %s (exit %d): %s" % (path, rc, err or "no frames"))
    return np.stack(frames), np.array(nums), np.array(sharp), info


def import_turntable_video(chunk, path, session=None, step_deg=None, deg_per_s=0.0, direction="ccw",
                           shift=0.015, mask_dilate=0.02, shared_sensor=True):
    """Import a turntable video: keyframes by object rotation, alignment masks (what turns), angles if known.

    deg_per_s: turntable speed for motorised turntables (0 = unknown / turned by hand: the rotation is measured
               from the video, see object_rotation, and the angles are estimated again during alignment).
    step_deg:  one keyframe per this many degrees of rotation (default 4).
    shift:     fallback when the rotation cannot be measured: a keyframe once the turning part moved this fraction
               of the image width.
    session:   name of this pose of the object (default: video file name). Flipped poses are separate sessions.
    Returns the number of keyframes."""
    from .video import extract_frames, get_sensor
    from .project import Camera
    from . import masks as MS
    t0 = time.time()
    stem = os.path.splitext(os.path.basename(path))[0]
    session = session or stem
    log("Import turntable video %s (session '%s')" % (path, session))
    frames, nums, sharp, info = decode_for_turntable(path)
    n, h, w = frames.shape
    stab = Stabilizer(frames)
    sign = 1.0 if direction == "ccw" else -1.0
    angles = None
    if deg_per_s and deg_per_s > 0:
        angles = nums / info["fps"] * deg_per_s
        keys = choose_keyframes_by_angle(angles, sharp, step_deg or DEFAULTS["step_deg"])
        log("  turntable speed %.2f deg/s: %.0f deg in the video, one keyframe per %.1f deg"
            % (deg_per_s, angles.max() - angles.min(), step_deg or DEFAULTS["step_deg"]))
    else:
        log("  measuring the platter's rotation from the video (camera shake removed)...")
        rot, frac = object_rotation(frames, stab)
        step = step_deg or DEFAULTS["step_deg"]
        if rot[-1] >= 30 and frac >= 0.6:
            keys = choose_keyframes_by_angle(rot, sharp, step)
            log("  the platter turned about %.0f deg; one keyframe per %.1f deg" % (rot[-1], step))
        else:                                           # rotation not measurable (no flat textured platter...)
            motion = object_motion(frames, stab)
            keys = choose_keyframes(motion, sharp, shift * w)
            log("  rotation not measurable (%.0f deg, %.0f%% of frames): keyframes by object motion instead "
                "(%.0f px in total)" % (rot[-1], 100 * frac, motion.sum()))
    log("  %d keyframes selected from %d frames (%.0f fps)" % (len(keys), info["frames"], info["fps"]))
    frame_nums = [int(nums[k]) for k in keys]
    names = extract_frames(path, frame_nums, os.path.join(chunk.dir, "images"), stem)
    got = {f: name for f, name in names}
    sensor = get_sensor(chunk, info["width"], info["height"],
                        "video %dx%d" % (info["width"], info["height"]) if shared_sensor else stem)
    ref = float(np.percentile(sharp[keys], 90)) if len(keys) else 1.0
    log("  computing alignment masks (what turns with the platter)...")
    kept = []
    for j, k in enumerate(keys):
        f = int(nums[k])
        if f not in got:
            continue
        name = got[f]
        cam = Camera(os.path.splitext(name)[0], os.path.join("images", name), sensor,
                     quality=round(min(1.0, sharp[k] / max(ref, 1e-6)), 3), source=os.path.basename(path), frame=f,
                     session=session, angle=None if angles is None else round(float(sign * angles[k]), 3))
        chunk.cameras.append(cam)
        i = len(chunk.cameras) - 1
        raw, _ = motion_mask(frames, k, stab)
        m = clean_mask(raw, mask_dilate)
        MS.save_align_mask(chunk, i, cv2.resize(m.astype(np.uint8), (info["width"], info["height"]),
                                                interpolation=cv2.INTER_NEAREST) > 0)
        kept.append(float(m.mean()))
        if j % 20 == 0:
            log("  mask %d/%d: %.0f%% of the image turns" % (j + 1, len(keys), 100 * m.mean()))
    tt = getattr(chunk, "turntable", None) or {}
    tt.setdefault("sessions", {})[session] = dict(source=os.path.basename(path), deg_per_s=float(deg_per_s or 0),
                                                  direction=direction, step_deg=step_deg, shift=shift)
    chunk.turntable = tt
    chunk.add_log("Import Turntable Video", time.time() - t0, source=os.path.basename(path), session=session,
                  keyframes=len(kept), mask_median=round(float(np.median(kept)) if kept else 0, 3))
    log("  done: %d keyframes, median %.0f%% of each image used for alignment" %
        (len(kept), 100 * (np.median(kept) if kept else 0)))
    return len(kept)


# ----------------------------------------------------------------------------- alignment
def _rotvec(R):
    return cv2.Rodrigues(np.asarray(R, float))[0].ravel()


def estimate_angles(chunk, rvec, reg, max_off_axis=25.0):
    """Rotation angle of every registered camera, per session, from the camera orientations alone.

    The camera is (roughly) fixed and the object turns about one axis, so with R_i the object -> camera rotation,
    R_a^T R_b is a rotation about the turntable axis (in object coordinates) by the angle turned between a and b.
    The axis is the robust mean of these, the angles follow by chaining consecutive keyframes. A camera whose
    rotation does not fit (off the axis, backwards, or a jump the hand could not have made -- typically a
    symmetric object matched to the wrong side) is reported as inconsistent and skipped in the chain.

    Returns {session: dict(axis, angles={cam: deg}, bad=[cams], step=median deg per keyframe, total=deg)}."""
    out = {}
    sessions = {}
    for i, c in enumerate(chunk.cameras):
        if reg[i] and c.session is not None:
            sessions.setdefault(c.session, []).append(i)
    for ses, cams in sessions.items():
        cams = sorted(cams, key=lambda i: chunk.cameras[i].frame or 0)
        if len(cams) < 3:
            continue
        R = {i: cv2.Rodrigues(np.asarray(rvec[i], float))[0] for i in cams}
        V = np.array([_rotvec(R[a].T @ R[b]) for a, b in zip(cams[:-1], cams[1:])])
        mag = np.linalg.norm(V, axis=1)
        use = mag > np.radians(0.5)
        if use.sum() < 2:
            continue
        U = V[use] / mag[use, None]
        w, ev = np.linalg.eigh(U.T @ U)
        axis = ev[:, -1]
        if (U @ axis).sum() < 0:
            axis = -axis                                   # angles increase in the turning direction
        frames = np.array([chunk.cameras[i].frame or 0 for i in cams], float)
        steps = V @ axis
        off = np.degrees(np.arccos(np.clip(np.abs(steps) / np.maximum(mag, 1e-12), -1, 1)))
        good = (steps > -np.radians(2)) & ((off < max_off_axis) | (mag < np.radians(2)))
        gap = np.maximum(np.diff(frames), 1)
        rate = float(np.median(steps[good] / gap[good])) if good.any() else float(np.median(steps / gap))

        def ok(a, b):
            """camera b consistent with camera a (earlier or later)? returns signed step (rad) or None"""
            v = _rotvec(R[a].T @ R[b]); m = np.linalg.norm(v); st = v @ axis
            df = chunk.cameras[b].frame - chunk.cameras[a].frame
            exp = rate * df
            if m > np.radians(2) and np.degrees(np.arccos(min(1.0, abs(st) / m))) > max_off_axis:
                return None
            lo, hi = sorted((-0.5 * abs(exp) * np.sign(df) if df else 0.0, 3.0 * exp))
            if not (lo - np.radians(10) <= st <= hi + np.radians(10)):
                return None
            return st

        # seed: start of the longest run of consistent consecutive steps
        best, cur, start, best_start = 0, 0, 0, 0
        for k, g in enumerate(good):
            cur = cur + 1 if g else 0
            if cur == 1:
                start = k
            if cur > best:
                best, best_start = cur, start
        seed = cams[best_start]
        ang = {seed: 0.0}
        bad = []
        for order in (cams[cams.index(seed) + 1:], cams[:cams.index(seed)][::-1]):
            last = seed
            for c in order:
                st = ok(last, c)
                if st is None:
                    bad.append(c)
                    continue
                ang[c] = ang[last] + st
                last = c
        lo = min(ang.values())
        angles = {c: float(np.degrees(a - lo)) for c, a in ang.items()}
        out[ses] = dict(axis=axis, angles=angles, bad=sorted(bad), step=float(np.degrees(np.median(steps[good])))
                        if good.any() else 0.0, total=float(max(angles.values())))
    return out


def angle_pairs(chunk, angles_by_cam, pair_deg=40.0):
    """All pairs of cameras of the same session whose rotation angles differ by at most pair_deg (mod 360).
    angles_by_cam: {cam: deg}; cameras without an angle get one interpolated from their frame number."""
    pairs = set()
    sessions = {}
    for i, c in enumerate(chunk.cameras):
        if c.enabled and c.session is not None:
            sessions.setdefault(c.session, []).append(i)
    for ses, cams in sessions.items():
        known = [i for i in cams if i in angles_by_cam]
        if len(known) < 2:
            continue
        fk = np.array([chunk.cameras[i].frame or 0 for i in known], float)
        ak = np.array([angles_by_cam[i] for i in known])
        o = np.argsort(fk)
        ang = np.array([angles_by_cam.get(i, np.interp(chunk.cameras[i].frame or 0, fk[o], ak[o])) for i in cams])
        d = np.abs((ang[:, None] - ang[None, :] + 180.0) % 360.0 - 180.0)
        for a, b in zip(*np.where(np.triu(d <= pair_deg, 1))):
            pairs.add((min(cams[a], cams[b]), max(cams[a], cams[b])))
    return pairs


def known_angles(chunk):
    return {i: float(c.angle) for i, c in enumerate(chunk.cameras) if c.angle is not None and c.session is not None}


def report(chunk, est):
    for ses, e in est.items():
        log("  turntable session '%s': %.0f deg covered, median %.1f deg per keyframe, %d inconsistent camera(s)%s"
            % (ses, e["total"], e["step"], len(e["bad"]),
               (": " + ", ".join(chunk.cameras[i].label for i in e["bad"][:8])) if e["bad"] else ""))


def align_turntable(chunk, Reconstruction, sequential_window=8, cross_k=6, retrieval="auto", resume=True,
                    reset=False):
    """Turntable alignment (called by sfm.align_photos for chunks with turntable sessions).

    1. Known angles (motorised): match all pairs within pair_deg of rotation. Unknown (hand-turned): match only
       neighbouring keyframes first (they cannot be confused with a symmetric side), align, and estimate the
       angles from that model.
    2. Add every pair within pair_deg of rotation -- this closes the loop across the 0/360 seam using geometry
       instead of image similarity (similar-looking views of a symmetric object are often the wrong side).
    3. Align again with exactly these pairs; cameras that do not fit one turntable rotation are removed.
    Returns the Reconstruction."""
    from . import features as F
    tt = chunk.turntable or {}
    pair_deg = float(tt.get("pair_deg", DEFAULTS["pair_deg"]))
    base = set(F.preselect_pairs(chunk, sequential_window, generic_k=0, exhaustive_below=0, retrieval=retrieval,
                                 cross_k=cross_k))
    known = known_angles(chunk)
    if known:
        pairs1 = base | angle_pairs(chunk, known, pair_deg)
        log("  turntable: %d pairs (neighbours + within %.0f deg of the known rotation angles)" % (len(pairs1), pair_deg))
        F.match_features(chunk, sorted(pairs1), append=True)
        est_src = known
    else:
        log("  turntable pass 1/2: %d pairs of neighbouring keyframes (rotation angles unknown yet)" % len(base))
        F.match_features(chunk, sorted(base), append=True)
        all_m = F.load_matches(chunk)
        rec = Reconstruction(chunk)
        rec.load({k: v for k, v in all_m.items() if k in base})
        rec.clear_checkpoint()
        rec.run(resume=False, components=True, final=False)
        est = estimate_angles(chunk, rec.rvec, rec.reg)
        report(chunk, est)
        est_src = {c: a for e in est.values() for c, a in e["angles"].items()}
        if len(est_src) < 3:
            log("  turntable: too few cameras aligned to estimate the rotation - keeping the pass 1 model")
            return rec
    pairs2 = base | angle_pairs(chunk, est_src, pair_deg)
    if not known:
        span = max(est_src.values()) - min(est_src.values())
        log("  turntable pass 2/2: %d pairs within %.0f deg of the estimated rotation angles%s"
            % (len(pairs2), pair_deg, " (%.0f deg turned: the loop is closed across 0/360)" % span
               if span >= 360 - pair_deg else " (%.0f deg turned: less than a full turn)" % span))
        F.match_features(chunk, sorted(pairs2), append=True)
    all_m = F.load_matches(chunk)
    rec = Reconstruction(chunk)
    rec.load({k: v for k, v in all_m.items() if k in pairs2})
    rec.clear_checkpoint()
    rec.run(resume=False, components=True)
    est = estimate_angles(chunk, rec.rvec, rec.reg)
    bad = sorted({b for e in est.values() for b in e["bad"]})
    if known:
        for e in est.values():                      # estimated vs known (after removing the start offset)
            cams = [c for c in e["angles"] if c in known]
            if len(cams) >= 3:
                d = np.array([e["angles"][c] - known[c] for c in cams])
                d -= np.median(d)
                off = [c for c, x in zip(cams, d) if abs(x) > 10.0]
                bad = sorted(set(bad) | set(off))
    if bad:
        log("  turntable: removing %d camera(s) that do not fit the rotation: %s"
            % (len(bad), ", ".join(chunk.cameras[i].label for i in bad[:12])))
        rec.reg[bad] = False
        rec.filter()
        rec.optimize(iters=15, intrinsics=True, progress="final bundle adjustment (after turntable check)")
        est = estimate_angles(chunk, rec.rvec, rec.reg)
    report(chunk, est)
    for i, c in enumerate(chunk.cameras):
        c.angle_est = None
    for e in est.values():
        for i, a in e["angles"].items():
            chunk.cameras[i].angle_est = round(a, 2)
    chunk.turntable = dict(tt, estimate={s: dict(total=round(e["total"], 1), step=round(e["step"], 2),
                                                 axis=[round(float(x), 5) for x in e["axis"]])
                                         for s, e in est.items()})
    return rec


def object_masks(chunk, radius_frac=0.012, min_obs=3, work_width=640, object_only=True):
    """Depth-map masks for turntable cameras from the aligned model: the tie points (object + platter, the room
    was never matched) are projected into every photo and a small neighbourhood around them is kept. Unlike the
    alignment masks these follow the object's real outline, thin parts included (they have tie points), so the
    room stays out of the depth maps without cutting the object. object_only: only the object's own tie points
    (object_point_ids), so the platter and things lying on it are left out too -- needed when sessions in
    different poses are merged (each has its platter somewhere else). Returns the number of masks written."""
    from . import camera as cm
    from . import masks as MS
    sp = chunk.load_sparse()
    if sp is None or not len(sp["points"]):
        return 0
    X = sp["points"]
    cnt = np.bincount(sp["obs_pt"], minlength=len(X))
    keep = cnt >= min_obs
    if object_only and ((chunk.turntable or {}).get("estimate") or "object" in sp):
        obj = object_point_ids(chunk)[0]
        if (obj & keep).sum() >= 50:
            keep &= obj                                  # the object alone: no platter, nothing lying on it
    X = X[keep]
    # drop isolated points far from the object (a few wrong triangulations would add blobs to every mask)
    c0 = np.median(X, 0)
    r = np.linalg.norm(X - c0, axis=1)
    X = X[r <= 3.0 * np.percentile(r, 90)]
    n = 0
    for i, cam in enumerate(chunk.cameras):
        if not cam.aligned or cam.session is None:
            continue
        sen = chunk.sensors[cam.sensor]
        uv, z = cm.project(np.repeat(np.asarray(cam.rvec, float)[None], len(X), 0),
                           np.repeat(np.asarray(cam.tvec, float)[None], len(X), 0), X, sen.calib())
        s = work_width / sen.width
        w, h = work_width, int(round(sen.height * s))
        ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < sen.width) & (uv[:, 1] < sen.height)
        m = np.zeros((h, w), np.uint8)
        p = np.round(uv[ok] * s).astype(int)
        m[np.clip(p[:, 1], 0, h - 1), np.clip(p[:, 0], 0, w - 1)] = 1
        rad = max(2, int(radius_frac * w))
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1)))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * rad + 1, 4 * rad + 1)))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        m = np.zeros_like(m)
        cv2.drawContours(m, cs, -1, 1, cv2.FILLED)
        MS.save_object_mask(chunk, i, cv2.resize(m, (sen.width, sen.height), interpolation=cv2.INTER_NEAREST) > 0)
        n += 1
    log("  turntable: %d object masks for the depth maps (from %d tie points)" % (n, len(X)))
    return n


def region(chunk, pad=0.08):
    """Reconstruction region for a turntable model: upright along the turntable axis and containing the whole
    object. The generic region uses the 2..98 % range of the tie points, which would cut the tip of a tall thin
    part (a spire has few tie points); turntable tie points are the object only, so the extremes are kept and
    only isolated far-away points are ignored."""
    sp = chunk.load_sparse()
    if sp is None or len(sp["points"]) < 10:
        return None
    X = sp["points"]
    cnt = np.bincount(sp["obs_pt"], minlength=len(X))
    keep = cnt >= 2
    try:
        obj = object_point_ids(chunk)[0]
        if (obj & keep).sum() >= 50:
            keep &= obj                                  # bound the object, not the platter
    except Exception:
        pass
    X = X[keep]
    c = np.median(X, 0)
    r = np.linalg.norm(X - c, axis=1)
    X = X[r <= 3.0 * np.percentile(r, 90)]
    est = (chunk.turntable or {}).get("estimate") or {}
    if est:
        z = np.asarray(next(iter(est.values()))["axis"], float)
        z /= np.linalg.norm(z)
        cams = np.array([chunk.cameras[i].center for i in chunk.aligned_cameras()])
        if len(cams) and ((cams - c) @ z).mean() < 0:
            z = -z                                       # up = the side the cameras look from
        x = np.cross(z, [1.0, 0, 0] if abs(z[0]) < 0.9 else [0, 1.0, 0]); x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z])
    else:
        R = np.linalg.svd(X - c, full_matrices=False)[2]
        if np.linalg.det(R) < 0:
            R[2] *= -1
    L = (X - c) @ R.T
    a, b = np.percentile(L, 0.3, axis=0), np.percentile(L, 99.7, axis=0)
    size = (b - a) * (1 + 2 * pad)
    center = c + ((a + b) / 2) @ R
    chunk.region = dict(center=center.tolist(), size=size.tolist(), R=R.tolist())
    return chunk.region


# ----------------------------------------------------------------------------- sessions (flipped poses)
def turntable_frame(chunk):
    """(axis z pointing up to the cameras, a point on the axis, camera ring radius) in the chunk's internal frame.
    The axis direction comes from the turntable estimate; its position is the centre of the ring of cameras (the
    cameras go around the axis, whatever the platter shows)."""
    sp = chunk.load_sparse()
    X = sp["points"]
    est = (chunk.turntable or {}).get("estimate") or {}
    cams = chunk.aligned_cameras()
    if est:                                              # merged sessions: one ring per session -- use the first
        first = next(iter(est))
        sel = [i for i in cams if chunk.cameras[i].session == first]
        if len(sel) >= 5:
            cams = sel
    C = np.array([chunk.cameras[i].center for i in cams])
    if est:
        z = np.asarray(next(iter(est.values()))["axis"], float)
    else:                                                # normal of the plane of the camera ring
        z = np.linalg.svd(C - C.mean(0), full_matrices=False)[2][2]
    z = z / np.linalg.norm(z)
    c = np.median(X, 0)
    if ((C - c) @ z).mean() < 0:
        z = -z
    x = np.cross(z, [1.0, 0, 0] if abs(z[0]) < 0.9 else [0, 1.0, 0]); x /= np.linalg.norm(x); y = np.cross(z, x)
    P2 = np.stack([(C - c) @ x, (C - c) @ y], 1)
    # circle fit (algebraic) of the camera ring in the plane perpendicular to the axis
    A = np.c_[2 * P2, np.ones(len(P2))]
    sol = np.linalg.lstsq(A, (P2 ** 2).sum(1), rcond=None)[0]
    centre = c + sol[0] * x + sol[1] * y
    radius = float(np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 1e-12)))
    return z, centre, radius


def measure_height(chunk):
    """The object's height on the turntable in model units: from the platter surface to its highest point, along
    the turntable axis. Uses the dense point cloud when there is one (thin tops such as a spire have few tie
    points) if it was built on the current alignment, else the object's tie points. Returns (height, source)."""
    sp = chunk.load_sparse()
    if sp is None:
        raise RuntimeError("align the photos first")
    z, centre, Rc = turntable_frame(chunk)
    X = sp["points"]
    h = (X - centre) @ z
    rad = np.linalg.norm((X - centre) - np.outer(h, z), axis=1)
    hh = h[rad < 0.9 * Rc]
    bw = 0.004 * Rc
    bins = np.arange(np.percentile(hh, 0.5), np.percentile(hh, 99.5) + bw, bw)
    cnt, edges = np.histogram(hh, bins)
    h0 = float(edges[np.argmax(np.convolve(cnt, np.ones(3), "same"))] + bw / 2)    # platter surface
    import os
    pc = os.path.join(chunk.dir, "point_cloud.ply")
    top, src = None, "tie points"
    spf = os.path.join(chunk.dir, "sparse.npz")
    # only a cloud built on the current alignment (after re-aligning, the old cloud is in another frame)
    if os.path.exists(pc) and os.path.getmtime(pc) >= os.path.getmtime(spf):
        from .io import read_ply_sampled
        V = read_ply_sampled(pc, 2_000_000)["verts"]
        hv = (V - centre) @ z
        rv = np.linalg.norm((V - centre) - np.outer(hv, z), axis=1)
        hv = hv[rv < 0.9 * Rc]
        if len(hv) > 100:
            top, src = float(np.percentile(hv, 99.9)), "dense cloud"
    if top is None:
        obj, _ = object_point_ids(chunk)
        if obj.sum() < 10:
            raise RuntimeError("no object points found above the platter")
        top = float(np.percentile(h[obj], 99.8))
    if top <= h0:
        raise RuntimeError("could not find the object above the platter")
    return top - h0, src


def scale_from_height(chunk, metres):
    """Turntable: scale the model so the object's height (platter surface to top, along the turntable axis) is
    `metres`. Re-applied automatically after re-alignment."""
    from .markers import set_scale
    hgt, src = measure_height(chunk)
    log("  object height in the model: %.4g units (from the %s)" % (hgt, src))
    return set_scale(chunk, metres / hgt, "the object height (%.4g m, turntable)" % metres,
                     dict(kind="height", metres=float(metres), model_height=float(hgt)))


def object_point_ids(chunk, voxel=0.02):
    """Tie points that belong to the object itself (not the platter, not things lying on it). Between sessions
    the object moved on the platter, so only these may be used to join them; they also define the object masks
    and the region. Returns (bool per tie point, X).

    The platter is the densest layer of points across the axis (its height is the mode of the heights); the
    object is what stands clearly above it, and of the clusters above it the one at the middle of the turntable
    (objects are centred, things put on the platter for texture lie around the edge)."""
    from scipy import ndimage
    sp = chunk.load_sparse()
    X = sp["points"]
    if "object" in sp:                                   # merged sessions: decided per session at merge time
        return sp["object"].astype(bool), X
    if len(X) < 30 or len(chunk.aligned_cameras()) < 5:
        return np.ones(len(X), bool), X
    z, centre, Rc = turntable_frame(chunk)
    h = (X - centre) @ z
    rad = np.linalg.norm((X - centre) - np.outer(h, z), axis=1)
    near = rad < 0.9 * Rc                                # ignore far outliers
    # platter height: the densest thin layer
    bw = 0.004 * Rc
    hh = h[near]
    bins = np.arange(np.percentile(hh, 0.5), np.percentile(hh, 99.5) + bw, bw)
    cnt, edges = np.histogram(hh, bins)
    cnt = np.convolve(cnt, np.ones(3), "same")
    h0 = float(edges[np.argmax(cnt)] + bw / 2)
    # thickness of the platter layer from the points just below it: nothing real is under the platter, so their
    # spread is the reconstruction noise of the layer (the points above it mix noise with the object)
    below = hh[(hh < h0) & (hh > h0 - 0.1 * Rc)]
    sig = float(1.4826 * np.median(h0 - below)) if len(below) > 20 else bw
    clear = max(3.5 * sig, 0.012 * Rc)                 # clearly above the platter (noise, wood grain)
    above = near & (h > h0 + clear)
    if above.sum() < 10:
        return above, X
    idx = np.where(above)[0]
    vs = voxel * Rc
    P = X[idx]
    ijk = np.floor((P - P.min(0)) / vs).astype(int)
    grid = np.zeros(ijk.max(0) + 1, bool)
    grid[tuple(ijk.T)] = True
    lab, n = ndimage.label(ndimage.binary_dilation(grid, iterations=1))
    pl = lab[tuple(ijk.T)]
    best, best_score = None, -1.0
    for L in range(1, n + 1):
        m = pl == L
        if m.sum() < 10:
            continue
        rmin = float(np.percentile(rad[idx[m]], 5))      # how close the cluster comes to the axis
        score = m.sum() / (1.0 + (rmin / (0.15 * Rc)) ** 2)
        if score > best_score:
            best, best_score = m, score
    out = np.zeros(len(X), bool)
    if best is not None:
        out[idx[best]] = True
    return out, X


def _object_outline(chunk, i, Xobj, radius_frac=0.015, work_width=640):
    """Bool image (photo size / work scale) of where the object is in photo i: its tie points projected and
    dilated. Returns (mask, scale)."""
    from . import camera as cm
    cam = chunk.cameras[i]
    sen = chunk.sensors[cam.sensor]
    uv, zc = cm.project(np.repeat(np.asarray(cam.rvec, float)[None], len(Xobj), 0),
                        np.repeat(np.asarray(cam.tvec, float)[None], len(Xobj), 0), Xobj, sen.calib())
    s = work_width / sen.width
    w, h = work_width, int(round(sen.height * s))
    ok = (zc > 0) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < sen.width) & (uv[:, 1] < sen.height)
    m = np.zeros((h, w), np.uint8)
    q = np.round(uv[ok] * s).astype(int)
    m[np.clip(q[:, 1], 0, h - 1), np.clip(q[:, 0], 0, w - 1)] = 1
    rad = max(2, int(radius_frac * w))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * rad + 1, 4 * rad + 1)))
    return m > 0, s


def _point_ids(chunk, i, sp, xy, sel):
    """Per feature of photo i: the tie point it observes if that point is in `sel` (else -1)."""
    m = sp["obs_cam"] == i
    pid, uv = sp["obs_pt"][m], sp["obs_uv"][m]
    keep = sel[pid]
    key = {(int(round(u * 4)), int(round(v * 4))): p for (u, v), p in zip(uv[keep], pid[keep])}
    return np.array([key.get((int(round(u * 4)), int(round(v * 4))), -1) for u, v in xy], int)


def _session_sift(chunk, cams, Xobj, max_kp=6000):
    """Rotation-invariant object features of a session for joining: SIFT on the object only (its outline from the
    object tie points) in the photos `cams`, triangulated with the session's known camera poses against the
    neighbouring sampled photos. Independent of the features used for alignment (SuperPoint / ALIKED are not
    rotation invariant, and a flipped object appears rotated in the image).
    Returns {cam: (xy (N,2), desc (N,128) float32, X (N,3) with NaN where not triangulated)}."""
    from . import camera as cm
    from . import features as F
    from .util import read_image
    sift = cv2.SIFT_create(nfeatures=max_kp, contrastThreshold=0.01)
    feats = {}
    for i in cams:
        mk, sc = _object_outline(chunk, i, Xobj)
        img = read_image(chunk.abspath(chunk.cameras[i]), gray=True)
        m = cv2.resize(mk.astype(np.uint8) * 255, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        kps, desc = sift.detectAndCompute(img, m)
        if desc is None or len(kps) < 20:
            continue
        desc = desc / (np.abs(desc).sum(1, keepdims=True) + 1e-7)
        feats[i] = (np.array([k.pt for k in kps], np.float64), np.sqrt(desc).astype(np.float32))
    P = {}
    for i in feats:
        cam = chunk.cameras[i]
        R = cm.rodrigues_to_R(np.asarray(cam.rvec, float)[None])[0]
        P[i] = np.hstack([R, np.asarray(cam.tvec, float).reshape(3, 1)])
    order = [i for i in cams if i in feats]
    X = {i: np.full((len(feats[i][0]), 3), np.nan) for i in order}
    for k, i in enumerate(order):
        for j in order[k + 1:k + 3]:                     # the next two sampled photos (enough parallax, overlap)
            xa, da = feats[i]; xb, db = feats[j]
            m = F.match_pair(da, db, ratio=0.8)
            if len(m) < 8:
                continue
            na = cm.undistort_points(xa[m[:, 0]], chunk.sensors[chunk.cameras[i].sensor].calib())
            nb = cm.undistort_points(xb[m[:, 1]], chunk.sensors[chunk.cameras[j].sensor].calib())
            Xh = cv2.triangulatePoints(P[i], P[j], na.T, nb.T)
            Xt = (Xh[:3] / Xh[3]).T
            ok = np.ones(len(m), bool)
            angs = []
            for Pk, nk in ((P[i], na), (P[j], nb)):
                Xc = Xt @ Pk[:, :3].T + Pk[:, 3]
                ok &= Xc[:, 2] > 0
                e = np.linalg.norm(Xc[:, :2] / np.maximum(Xc[:, 2:3], 1e-9) - nk, axis=1)
                f = chunk.sensors[chunk.cameras[i].sensor].intr[0]
                ok &= e * f < 2.0                         # consistent with both known cameras (< 2 px)
            Ca = -P[i][:, :3].T @ P[i][:, 3]; Cb = -P[j][:, :3].T @ P[j][:, 3]
            ra, rb = Xt - Ca, Xt - Cb
            cosang = (ra * rb).sum(1) / (np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1) + 1e-12)
            ok &= cosang < np.cos(np.radians(2.0))       # enough triangulation angle
            for (a_, b_), x, g in zip(m, Xt, ok):
                if g:
                    if np.isnan(X[i][a_, 0]):
                        X[i][a_] = x
                    if np.isnan(X[j][b_, 0]):
                        X[j][b_] = x
    return {i: (feats[i][0], feats[i][1], X[i]) for i in order}


def join_sessions(ref, ch, n_views=40, min_inliers=15, seed=0):
    """Similarity transform mapping chunk `ch`'s internal frame onto `ref`'s internal frame, from the object alone
    (the platter moved relative to the object between the sessions, so it must not take part).

    Each session gets its own rotation-invariant object features (_session_sift: SIFT on the object, triangulated
    with the session's known cameras -- independent of the alignment features, so a SuperPoint / ALIKED alignment
    joins as well as a SIFT one, even though the flipped object appears rotated in the photos). Sampled photos of
    the two sessions are matched pairwise; matches between triangulated points give 3D-3D correspondences, which
    vote; a RANSAC similarity fit keeps the consistent ones. Returns (S 4x4, info). Raises RuntimeError when the
    sessions share too little."""
    from . import features as F
    from .markers import umeyama
    objA, XA = object_point_ids(ref)
    objB, XB = object_point_ids(ch)
    log("Join sessions: '%s' (%d object points) -> '%s' (%d object points)" % (ch.label, objB.sum(), ref.label,
                                                                            objA.sum()))

    def sample(chunk):
        cams = [i for i in chunk.aligned_cameras() if chunk.cameras[i].session is not None] or chunk.aligned_cameras()
        cams = sorted(cams, key=lambda i: (chunk.cameras[i].frame or 0))
        k = max(1, int(np.ceil(len(cams) / n_views)))
        return cams[::k]
    t0 = time.time()
    fa = _session_sift(ref, sample(ref), XA[objA])
    fb = _session_sift(ch, sample(ch), XB[objB])
    na = sum(int(np.isfinite(v[2][:, 0]).sum()) for v in fa.values())
    nb = sum(int(np.isfinite(v[2][:, 0]).sum()) for v in fb.values())
    log("  object features: %d / %d triangulated in %d / %d photos (%.0fs)" % (na, nb, len(fa), len(fb),
                                                                          time.time() - t0))
    corr = []
    npairs, total = 0, len(fa) * len(fb)
    for i, (xa, da, Xa) in fa.items():
        ga = np.isfinite(Xa[:, 0])
        if ga.sum() < 8:
            continue
        for j, (xb, db, Xb) in fb.items():
            gb = np.isfinite(Xb[:, 0])
            if gb.sum() < 8:
                continue
            ia, ib = np.where(ga)[0], np.where(gb)[0]
            m = F.match_pair(da[ia], db[ib], ratio=0.8)
            if len(m) < 8:
                continue
            m = np.stack([ia[m[:, 0]], ib[m[:, 1]]], 1)
            v = F._verify(xa, xb, m, 2.0, 8)
            if v is None:
                continue
            npairs += 1
            corr += [(Xa[a_], Xb[b_]) for a_, b_ in v]
    if len(corr) < min_inliers:
        raise RuntimeError("the sessions share too few object matches (%d from %d of %d photo pairs). Make sure "
                           "the two poses show some of the same surface (lay the object on its side rather than "
                           "upside down), or join them with markers / picked points." % (len(corr), npairs, total))
    P = np.array([c[0] for c in corr]); Q = np.array([c[1] for c in corr])
    extA = float(np.linalg.norm(np.percentile(XA[objA], 98, 0) - np.percentile(XA[objA], 2, 0)))
    tau = 0.02 * extA
    rng = np.random.default_rng(seed)
    best = (0, None)
    for _ in range(4000):
        k = rng.choice(len(P), 3, replace=False)
        try:
            s_, R_, t_ = umeyama(Q[k], P[k])
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(s_) or s_ <= 0:
            continue
        inl = np.linalg.norm(s_ * Q @ R_.T + t_ - P, axis=1) < tau
        if inl.sum() > best[0]:
            best = (int(inl.sum()), inl)
    inl = best[1]
    if inl is None or inl.sum() < min_inliers:
        raise RuntimeError("no consistent placement of the sessions found (%d consistent matches of %d)" %
                           (0 if inl is None else inl.sum(), len(P)))
    for _ in range(3):
        s_, R_, t_ = umeyama(Q[inl], P[inl])
        r = np.linalg.norm(s_ * Q @ R_.T + t_ - P, axis=1)
        inl = r < tau
    S = np.eye(4); S[:3, :3] = s_ * R_; S[:3, 3] = t_
    rmse = float(np.sqrt((r[inl] ** 2).mean()))
    info = dict(n=int(inl.sum()), candidates=len(P), view_pairs=npairs, rmse=rmse, rmse_rel=rmse / extA,
                object_size=extA)
    log("  joined by %d of %d object matches (%d photo pairs), RMSE %.2f%% of the object size (%.0fs)"
        % (info["n"], len(P), npairs, 100 * info["rmse_rel"], time.time() - t0))
    return S, info


def align_sessions(project, ref_idx, idxs):
    """Align Sessions: place turntable chunks (other poses of the object) in the frame of chunk ref_idx using the
    object only. Sets each chunk's transform (like Align Chunks); Merge Chunks then makes one model."""
    from .markers import get_transform
    ref = project.chunks[ref_idx]
    Tref = get_transform(ref)
    out = {}
    for i in idxs:
        if i == ref_idx:
            continue
        ch = project.chunks[i]
        S, info = join_sessions(ref, ch)
        T = Tref @ S
        ch.transform = T.tolist()
        ch.stats["reference"] = dict(mode="joined to session '%s' by %d object points" % (ref.label, info["n"]),
                                     scale=float(np.cbrt(abs(np.linalg.det(T[:3, :3])))),
                                     marker_rmse=info["rmse"], scalebar_rmse=None)
        out[i] = info
    return out
