#!/usr/bin/env python3
"""Fisheye checkerboard fitting and held-out geometry evaluation."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

WH = (2048, 1536)
PATTERN = (5, 4)
BASELINE_RANGE = (0.05, 0.08)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def corners(image):
    half = cv2.resize(image, (WH[0] // 2, WH[1] // 2), interpolation=cv2.INTER_AREA)
    found, points = cv2.findChessboardCornersSB(half, PATTERN, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if found:
        points *= 2
    else:
        found, points = cv2.findChessboardCornersSB(image, PATTERN, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None
    refined = cv2.cornerSubPix(image, points.astype(np.float32), (5, 5), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 80, 0.001))
    points = refined.reshape(-1, 2).astype(np.float64)
    grid = points.reshape(PATTERN[1], PATTERN[0], 2)
    if not (np.isfinite(points).all() and np.all(points > 6)
            and np.all(points < np.array(WH) - 6)
            and np.linalg.norm(np.diff(grid, axis=1), axis=2).min() > 5
            and np.linalg.norm(np.diff(grid, axis=0), axis=2).min() > 5):
        return None
    return points


def project(xyz, k, d):
    return cv2.fisheye.projectPoints(xyz.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), k, d)[0].reshape(-1, 2)


def grid_geometry_error(points):
    """Check local checkerboard smoothness without camera calibration.

    A cubic surface allows perspective and lens curvature but rejects broken
    rows/columns that can otherwise destroy the first intrinsic fit.
    """
    cols, rows = PATTERN
    x = np.tile(np.linspace(-1, 1, cols), rows)
    y = np.repeat(np.linspace(-1, 1, rows), cols)
    degree = min(3, cols - 1, rows - 1)
    basis = np.array([x**i * y**j for i in range(degree + 1)
                      for j in range(degree + 1 - i)]).T
    fitted = basis @ np.linalg.lstsq(basis, points, rcond=None)[0]
    error = rms(np.linalg.norm(fitted - points, axis=1))
    grid = points.reshape(rows, cols, 2)
    spacing = np.median(np.concatenate([
        np.linalg.norm(np.diff(grid, axis=0), axis=2).ravel(),
        np.linalg.norm(np.diff(grid, axis=1), axis=2).ravel()]))
    return error, max(3.0, float(spacing) * 0.015)


def solve_pose(points, obj, k, d):
    rotation, translation = board_pose(points, obj, k, d)
    return obj @ rotation.T + translation.ravel()


def board_pose(points, obj, k, d):
    undistorted = cv2.fisheye.undistortPoints(points.reshape(-1, 1, 2), k, d)
    good, rv, tv = cv2.solvePnP(obj, undistorted, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not good:
        raise ValueError('PnP failed')
    rotation = cv2.Rodrigues(rv)[0]
    xyz = obj @ rotation.T + tv.ravel()
    if not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= 0):
        raise ValueError('Invalid board pose or board behind camera')
    return rotation, tv


def fit_mono(frames, ids, obj, initial=None):
    """Estimate each camera using training views only, without template values."""
    objects = [obj.reshape(1, -1, 3) for _ in ids]
    cams, errors = [], {}
    flags = cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
    if initial is not None:
        flags |= cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
    for n, eye in enumerate(('left', 'right')):
        points = [frames[i][eye].reshape(1, -1, 2) for i in ids]
        k, d = (None, None) if initial is None else [v.copy() for v in initial[n]]
        try:
            error, k, d, _, _ = cv2.fisheye.calibrate(
                objects, points, WH, k, d, flags=flags,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 150, 1e-9))
        except cv2.error as exc:
            raise ValueError(f'{eye} intrinsic fitting failed; collect more varied board views') from exc
        if (not np.isfinite(error) or not np.isfinite(k).all() or not np.isfinite(d).all()
                or min(k[0, 0], k[1, 1]) <= 0):
            raise ValueError(f'{eye} invalid fitted intrinsics')
        cams.append((k, d))
        errors[eye + '_mono'] = dict(rms_px=float(error))
    return cams, errors


def bootstrap_stereo(frames, train, obj, cams):
    """Find a rigid stereo transform shared by training board poses.

    A rectangular checkerboard has two possible right-corner orders. The
    correct order gives the same left-to-right camera transform across views.
    Held-out views never vote for this initialization.
    """
    hypotheses = []
    for i in train:
        try:
            lr, lt = board_pose(frames[i]['left'], obj, *cams[0])
            for points in (frames[i]['right'], frames[i]['right'][::-1]):
                rr, rt = board_pose(points, obj, *cams[1])
                r = rr @ lr.T
                t = rt - r @ lt
                if t[0, 0] < 0 and np.linalg.norm(t) < BASELINE_RANGE[1] * 4:
                    hypotheses.append((i, r, t))
        except (cv2.error, ValueError):
            continue
    if not hypotheses:
        raise ValueError('Cannot initialize stereo geometry; check board detection and camera order')
    rotations = np.array([h[1] for h in hypotheses])
    translations = np.array([h[2].ravel() for h in hypotheses])
    translation_tolerance = max(0.02, BASELINE_RANGE[1] * 0.5)
    best = None
    for _, r, t in hypotheses:
        # trace(Ra @ Rb.T) is their elementwise inner product.
        cos_angle = (np.einsum('nij,ij->n', rotations, r) - 1) / 2
        angle = np.arccos(np.clip(cos_angle, -1, 1))
        distance = np.linalg.norm(translations - t.ravel(), axis=1)
        costs = np.maximum(angle / np.deg2rad(10), distance / translation_tolerance)
        per_view = {}
        for hypothesis, cost in zip(hypotheses, costs):
            i = hypothesis[0]
            per_view[i] = min(per_view.get(i, float('inf')), float(cost))
        support = sum(v < 1 for v in per_view.values())
        score = (support, -sum(min(v, 1) for v in per_view.values()))
        if best is None or score > best[0]:
            best = (score, r, t)
    if best[0][0] < max(8, int(np.ceil(len(train) * 0.7))):
        raise ValueError('No consistent stereo transform across training views; vary board tilts and distances')
    return best[1], best[2], dict(consensus_views=best[0][0], training_views=len(train))


def align_corners(frames, obj, cams, r, t, rejected):
    accepted = []
    for i, pair in enumerate(frames):
        try:
            xyz = solve_pose(pair['left'], obj, *cams[0])
            predicted = project(xyz @ r.T + t.ravel(), *cams[1])
            candidates = (pair['right'], pair['right'][::-1])
            scores = [rms(np.linalg.norm(predicted - v, axis=1)) for v in candidates]
            if not np.isfinite(scores).all():
                raise ValueError('Non-finite stereo corner projection')
            if max(scores) - min(scores) < 10 or max(scores) / max(min(scores), 1e-8) < 3:
                raise ValueError('Ambiguous right-corner 180-degree orientation')
            right = candidates[int(scores[1] < scores[0])]
            for points, cam in zip((pair['left'], right), cams):
                pose_xyz = solve_pose(points, obj, *cam)
                mono_error = rms(np.linalg.norm(project(pose_xyz, *cam) - points, axis=1))
                if not np.isfinite(mono_error) or mono_error > 3:
                    raise ValueError(f'Invalid corner geometry: {mono_error:.3f}px > 3px')
            pair['right'] = right
            pair['scores'] = scores
            accepted.append(i)
        except (cv2.error, ValueError) as exc:
            rejected.append(dict(index=pair['index'], reason=str(exc)))
    return accepted


def rms(values):
    a = np.asarray(values, np.float64)
    return float(np.sqrt(np.mean(a*a)))


def evaluate(frames, ids, obj, cams, r, t):
    r1, r2, p1, p2, _ = cv2.fisheye.stereoRectify(
        *cams[0], *cams[1], WH, r, t, flags=cv2.CALIB_ZERO_DISPARITY,
        newImageSize=(WH[0] // 2, WH[1] // 2), balance=0, fov_scale=0.7)
    residual, epipolar = [], []
    for i in ids:
        left, right = frames[i]['left'], frames[i]['right']
        xyz = solve_pose(left, obj, *cams[0])
        residual.extend(np.linalg.norm(project(xyz @ r.T + t.ravel(), *cams[1]) - right, axis=1))
        l = cv2.fisheye.undistortPoints(left.reshape(-1, 1, 2), *cams[0], R=r1, P=p1).reshape(-1, 2)
        rr = cv2.fisheye.undistortPoints(right.reshape(-1, 1, 2), *cams[1], R=r2, P=p2).reshape(-1, 2)
        epipolar.extend(l[:, 1] - rr[:, 1])
    return dict(frames=len(ids), right_prediction_rms_px=rms(residual), epipolar_rms_px=rms(epipolar),
                epipolar_median_abs_px=float(np.median(np.abs(epipolar))), rectified_focal_px=float(p1[0, 0]))


def run(args, load_initial, validate_record, gray):
    root = args.record.resolve()
    if not args.board_mm or not 20 <= args.board_mm <= 100:
        raise ValueError('Supply the measured, not nominal, board square edge in mm (20..100)')
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError('Never overwrite output: ' + str(args.output))
    cv2.setNumThreads(2)
    rows = validate_record(root)
    obj = np.column_stack((np.tile(np.arange(PATTERN[0]), PATTERN[1]), np.repeat(np.arange(PATTERN[1]), PATTERN[0]), np.zeros(PATTERN[0] * PATTERN[1]))).astype(np.float64) * (args.board_mm / 1000)
    if not 1 <= args.sample_stride <= 15:
        raise ValueError('sample stride must be 1..15')
    frames, rejected = [], []
    for index, row in enumerate(rows):
        if index % args.sample_stride:
            continue
        pair = {eye: corners(gray(root, row[eye])) for eye in ('left', 'right')}
        if any(v is None for v in pair.values()):
            rejected.append(dict(index=index, reason='board not fully detected in both eyes'))
            continue
        grid_errors = {eye: grid_geometry_error(points) for eye, points in pair.items()}
        if any(error > limit for error, limit in grid_errors.values()):
            rejected.append(dict(index=index, reason='inconsistent checkerboard grid',
                                 grid_errors=grid_errors))
            continue
        pair['index'] = index
        frames.append(pair)
        if index % (args.sample_stride * 10) == 0:
            print(f'CHECK {index+1}/{len(rows)} accepted={len(frames)}', flush=True)
    if len(frames) < 28:
        raise ValueError(f'Insufficient detected board pairs ({len(frames)} < 28)')
    # Group similar board poses and adjacent samples before assigning the holdout.
    parent = list(range(len(frames)))
    def leader(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    poses = []
    for frame in frames:
        points = frame['left']
        center = points.mean(axis=0) / WH
        span = np.ptp(points, axis=0) / WH
        poses.append((center, np.linalg.norm(span)))
    for i in range(len(frames)):
        for j in range(i):
            center_delta = np.linalg.norm(poses[i][0] - poses[j][0])
            span_delta = abs(np.log(poses[i][1] / poses[j][1]))
            close = center_delta < 0.045 and span_delta < 0.12
            adjacent = (frames[i]['index'] - frames[j]['index'] <= args.sample_stride * 2
                        and center_delta < 0.08 and span_delta < 0.20)
            if close or adjacent:
                parent[leader(i)] = leader(j)
    components = {}
    for i in range(len(frames)):
        components.setdefault(leader(i), []).append(i)
    groups = sorted(components.values(), key=lambda g: g[0])
    if len(groups) < 4:
        raise ValueError('Need >=4 independent board-pose groups; vary position, distance, tilt')
    # Hold out the largest independent pose component, chosen solely by group size
    # before evaluating either candidate; never pick a split based on residuals.
    heldout_group = max(range(len(groups)), key=lambda n: (len(groups[n]), -n))
    train = [i for n, group in enumerate(groups) if n != heldout_group for i in group]
    heldout = groups[heldout_group]
    if len(train) < 20 or len(heldout) < 8:
        raise ValueError('Insufficient independent train/heldout board views')
    locations = {tuple(np.clip((poses[i][0] * (4, 3)).astype(int), [0, 0], [3, 2])) for i in train}
    scales = [poses[i][1] for i in train]
    if len(locations) < 5 or max(scales) / min(scales) < 1.4:
        raise ValueError('Poor board coverage: require >=5 image regions and >=1.4x span range')

    np.savez(root / 'detected_corners_raw.npz',
             left=np.array([f['left'] for f in frames]), right=np.array([f['right'] for f in frames]),
             indices=np.array([f['index'] for f in frames]), obj=obj, train=train, heldout=heldout)

    initialization = dict(mode='provided' if args.initial_calibration else 'from_images')
    if args.initial_calibration:
        cams, old_r, old_t = load_initial(args.initial_calibration)
    else:
        print('INITIALIZE: fitting intrinsics from training checkerboards (no initial JSON)', flush=True)
        cams, mono_errors = fit_mono(frames, train, obj)
        old_r, old_t, consensus = bootstrap_stereo(frames, train, obj, cams)
        initialization.update(mono_errors=mono_errors, **consensus)
    accepted = align_corners(frames, obj, cams, old_r, old_t, rejected)
    accepted_set = set(accepted)
    train = [i for i in train if i in accepted_set]
    heldout = [i for i in heldout if i in accepted_set]
    if len(train) < 20 or len(heldout) < 8:
        raise ValueError('Too few unambiguous views after geometry filtering; need 20 training and 8 held-out views')
    # Do not regroup or move rejected held-out views into training.
    locations = {tuple(np.clip((poses[i][0] * (4, 3)).astype(int), [0, 0], [3, 2])) for i in train}
    scales = [poses[i][1] for i in train]
    if len(locations) < 5 or max(scales) / min(scales) < 1.4:
        raise ValueError('Insufficient training coverage after geometry filtering')
    remap = {old: new for new, old in enumerate(accepted)}
    frames = [frames[i] for i in accepted]
    train, heldout = [remap[i] for i in train], [remap[i] for i in heldout]
    groups = [[remap[i] for i in group if i in accepted_set] for group in groups]
    if sum(bool(group) for group in groups) < 4:
        raise ValueError('Need >=4 valid pose groups after geometry filtering')
    objects = [obj.reshape(1, -1, 3) for _ in train]
    left = [frames[i]['left'].reshape(1, -1, 2) for i in train]
    right = [frames[i]['right'].reshape(1, -1, 2) for i in train]
    np.savez(root / 'detected_corners.npz', left=np.array([f['left'] for f in frames]), right=np.array([f['right'] for f in frames]), obj=obj, train=train, heldout=heldout)
    comparison_name = 'initial' if args.initial_calibration else 'image_initialization'
    comparisons = {comparison_name: evaluate(frames, heldout, obj, cams, old_r, old_t)}
    candidates = {}
    # Fit each eye first, then use these intrinsics to initialize stereo fitting.
    # This is more stable than optimizing all parameters from the old stereo K/D.
    mono_cams, mono_errors = fit_mono(frames, train, obj, initial=cams)
    comparisons.update(mono_errors)
    for name, flags in [('fixed_mono_KD_refit_RT', cv2.fisheye.CALIB_FIX_INTRINSIC),
                        ('joint_new_KD_RT', cv2.fisheye.CALIB_USE_INTRINSIC_GUESS | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC)]:
        try:
            fit = cv2.fisheye.stereoCalibrate(objects, left, right, mono_cams[0][0].copy(), mono_cams[0][1].copy(),
                mono_cams[1][0].copy(), mono_cams[1][1].copy(), WH, flags=flags,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 150, 1e-9))
            fit_rms, k1, d1, k2, d2, r, t = fit
            updated = [(k1, d1), (k2, d2)]
            if (not np.isfinite(fit_rms) or not all(np.isfinite(v).all() for v in (k1, d1, k2, d2, r, t))
                    or not BASELINE_RANGE[0] < np.linalg.norm(t) < BASELINE_RANGE[1]
                    or min(k1[0, 0], k1[1, 1], k2[0, 0], k2[1, 1]) <= 0
                    or t[0, 0] >= 0 or not np.allclose(r.T @ r, np.eye(3), atol=1e-8)
                    or not np.isclose(np.linalg.det(r), 1, atol=1e-8)):
                raise ValueError(f'Invalid fitted geometry/baseline: {float(np.linalg.norm(t)):.6f}m; check measured square size')
            validation = evaluate(frames, heldout, obj, updated, r, t)
            comparisons[name] = dict(fit_rms_px=float(fit_rms), **validation)
            candidates[name] = dict(role='offline candidate, NOT deployed', model='opencv_fisheye',
                image_size=list(WH), measured_square_mm=args.board_mm, left=dict(K=k1.tolist(), D=d1.ravel().tolist()),
                right=dict(K=k2.tolist(), D=d2.ravel().tolist()),
                convention='right_xyz=R@left_xyz+T; T meters', R=r.tolist(), T=t.ravel().tolist(),
                baseline_m=float(np.linalg.norm(t)), heldout=validation, production_modified=False)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            comparisons[name] = dict(error=str(exc))
    if not args.output.parent.is_dir():
        raise FileNotFoundError('Create output parent first: '+str(args.output.parent))
    (root / 'fit_diagnostics.json').write_text(json.dumps(comparisons, indent=2, allow_nan=False))
    print(json.dumps(comparisons, indent=2), flush=True)
    if 'joint_new_KD_RT' not in candidates:
        raise ValueError('No valid joint calibration; inspect fit_diagnostics.json; no result directory created')
    args.output.mkdir()
    for name, candidate in candidates.items():
        (args.output / (name + '.json')).write_text(json.dumps(candidate, indent=2, allow_nan=False))
    fields = ('model', 'image_size', 'left', 'right', 'R', 'T', 'baseline_m', 'convention')
    calibration = {key: candidates['joint_new_KD_RT'][key] for key in fields}
    (args.output / 'stereo_calibration.json').write_text(json.dumps(calibration, indent=2, allow_nan=False))
    report = dict(record=str(root), original_pairs=len(rows), accepted=len(frames), rejected=rejected,
        board_mm=args.board_mm, sampled_stride=args.sample_stride, pose_groups=len(groups), heldout_group=heldout_group,
        split_policy='largest pose-connected component held out before fitting; no residual-based selection', initialization=initialization,
        initial_calibration_sha256=sha(args.initial_calibration) if args.initial_calibration else None,
        manifest_sha256=sha(root / 'stereo_pair_manifest.jsonl'),
        opencv=cv2.__version__, train_ids=[frames[i]['index'] for i in train],
        heldout_ids=[frames[i]['index'] for i in heldout], groups=[[frames[i]['index'] for i in group] for group in groups],
        comparisons=comparisons, training_image_regions=len(locations), training_span_ratio=max(scales)/min(scales), limitations='Pose-group holdout from the same acquisition is not an independent session. Board flatness and physical square measurement need checking. No ground-truth depth test.', production_modified=False)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in report.items() if k not in ('rejected', 'train_ids', 'heldout_ids', 'groups')}, indent=2))

