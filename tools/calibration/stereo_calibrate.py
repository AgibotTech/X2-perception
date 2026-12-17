#!/usr/bin/env python3
"""Capture raw stereo checkerboards and fit fisheye K/D/R/T."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import shutil
import socket
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import fit_core as core
import sys

# Reuse the runtime camera protocol without importing ROS or initializing a GPU.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'live' / 'camera'))
import stereo_capture as recorder

_PREVIEW_WINDOW = 'stereo calibration'
_PREVIEW_PERIOD_S = 0.1          # default 10 Hz: plenty to aim a checkerboard, cheap on a local display


def preview_open(args):
    """Open the live preview window. Never fatal: without a display the capture runs unchanged."""
    if getattr(args, 'no_preview', False):
        return None
    if not os.environ.get('DISPLAY'):
        print('[preview] DISPLAY is not set: no preview window. Run on the robot desktop (or ssh -X), '
              'or watch the raw stereo topics in Foxglove. Capture continues.', flush=True)
        return None
    try:
        # Side by side means the frame is twice as wide as one eye: size the window to that aspect,
        # otherwise the viewer letterboxes the image into a strip.
        width = max(320, int(args.preview_scale))
        height = max(120, int(round(width * float(args.roi[3]) / (2.0 * float(args.roi[2])))))
        cv2.namedWindow(_PREVIEW_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(_PREVIEW_WINDOW, width, height)
    except cv2.error as exc:
        print(f'[preview] cannot open a window ({exc}); capture continues without it', flush=True)
        return None
    hz = max(1.0, min(30.0, float(getattr(args, 'preview_hz', 10.0))))
    print('[preview] window opened: left | right, %.0f Hz. Press q in the window to abort the capture.' % hz, flush=True)
    return {'scale': max(320, int(args.preview_scale)), 'period': 1.0 / hz}


def preview_show(state, pair, count, seconds_left):
    """Left and right eye side by side, with a counter. True when the operator asked to stop."""
    left, right = pair[0][1], pair[1][1]
    view = np.hstack((left, right))
    height, width = view.shape[:2]
    factor = state['scale'] / float(width)
    if factor < 1.0:
        view = cv2.resize(view, (int(width * factor), int(height * factor)), interpolation=cv2.INTER_AREA)
    frame = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
    middle = frame.shape[1] // 2
    cv2.line(frame, (middle, 0), (middle, frame.shape[0] - 1), (0, 255, 0), 1)
    cv2.putText(frame, 'pairs=%d   %.0fs left   q = stop' % (count, max(0.0, seconds_left)),
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.imshow(_PREVIEW_WINDOW, frame)
    return (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q'), 27)


def preview_close(state):
    if state is None:
        return
    try:
        cv2.destroyWindow(_PREVIEW_WINDOW)
        cv2.waitKey(1)          # let the window manager process the destroy
    except cv2.error:
        pass


def read_calibration(path):
    p = json.loads(path.read_text())
    if (p['model'] != 'opencv_fisheye'
            or p['convention'] != 'right_xyz=R@left_xyz+T; T meters'
            or len(p['image_size']) != 2 or min(p['image_size']) <= 0):
        raise ValueError('Expected OpenCV fisheye calibration in perception JSON format')
    return p


def load_initial(path):
    p = read_calibration(path)
    cameras = []
    for eye in ('left', 'right'):
        k = np.array(p[eye]['K'], dtype=np.float64)
        d = np.array(p[eye]['D'], dtype=np.float64).reshape(4, 1)
        if (k.shape != (3, 3) or not np.isfinite(k).all() or not np.isfinite(d).all()
                or min(k[0, 0], k[1, 1]) <= 0 or not np.array_equal(k[2], [0, 0, 1])):
            raise ValueError('Invalid initial intrinsics')
        cameras.append((k, d))
    r = np.array(p['R'], dtype=np.float64)
    t = np.array(p['T'], dtype=np.float64).reshape(3, 1)
    if (r.shape != (3, 3) or not np.isfinite(t).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-8)
            or not core.BASELINE_RANGE[0] < np.linalg.norm(t) < core.BASELINE_RANGE[1]
            or t[0, 0] >= 0):
        raise ValueError('Invalid initial stereo geometry or baseline bounds')
    return cameras, r, t


def capture(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output.parent).free < 3 * 1024**3:
        raise ValueError('Need at least 3 GiB free for capture')
    args.output.mkdir()  # Refuse overwriting recordings.
    if args.profile is not None:
        (args.output / 'initial_calibration.json').write_bytes(args.profile.read_bytes())
    stop = threading.Event()
    lock = threading.Lock()
    queues = {eye: deque(maxlen=4) for eye in ('left', 'right')}
    errors = []

    def receive(eye):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(2)
                s.connect(getattr(args, eye + '_socket'))
                while not stop.is_set():
                    f = recorder.copy_frame(s)  # Copies then ACKs/releases DMA buffer.
                    width, height = recorder.validate_nv12(f.meta)
                    frame = getattr(args, eye + '_frame')
                    x, y0, w, h = args.roi
                    if ((frame and f.meta['frame_id'] != frame)
                            or x + w > width or y0 + h > height):
                        raise ValueError('Unexpected camera frame or ROI outside raw image')
                    y = f.meta['planes'][0]
                    image = np.ndarray((height, width), np.uint8, buffer=f.pixels,
                                       offset=y['offset'], strides=(y['pitch'], 1))[
                                           y0:y0+h, x:x+w].copy()
                    with lock:
                        queues[eye].append((f.stamp_ns, image))
        except Exception as exc:
            if not stop.is_set():
                errors.append(f'{eye}: {type(exc).__name__}: {exc}')
                stop.set()

    threads = [threading.Thread(target=receive, args=(e,), daemon=True) for e in queues]
    for t in threads:
        t.start()
    count, next_save, preview_next = 0, 0., 0.
    start = time.monotonic()
    complete = False
    preview = preview_open(args)
    print(f'RAW capture: {args.corners[0]}x{args.corners[1]} inner corners, {args.board_mm:g}mm squares. Move board across view, distances and tilts.', flush=True)
    try:
        with (args.output / 'stereo_pair_manifest.jsonl').open('x') as manifest:
            while not stop.is_set() and time.monotonic() - start < args.seconds:
                pair = None
                with lock:
                    left, right = queues['left'], queues['right']
                    while left and right:
                        skew = left[0][0] - right[0][0]
                        if abs(skew) <= 2_000_000:
                            pair = (left.popleft(), right.popleft())
                        elif skew < 0:
                            left.popleft()
                        else:
                            right.popleft()
                if pair is None:
                    stop.wait(.01)
                    continue
                now = time.monotonic()
                if preview is not None and now >= preview_next:
                    preview_next = now + preview.get('period', _PREVIEW_PERIOD_S)
                    if preview_show(preview, pair, count, args.seconds - (now - start)):
                        print('[preview] stopped from the window; the capture is incomplete', flush=True)
                        stop.set()
                        continue
                if now < next_save:
                    stop.wait(.01)
                    continue
                next_save = now + .5
                row = {}
                for eye, (stamp, image) in zip(('left', 'right'), pair):
                    name = f'{count:05d}_{eye}.png'
                    if not cv2.imwrite(str(args.output / name), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise IOError('Image save failed')
                    row[eye] = dict(file=name, stamp_ns=stamp)
                manifest.write(json.dumps(row) + '\n')
                manifest.flush()
                count += 1
                if count % 10 == 0:
                    print(f'RAW pairs={count}, elapsed={time.monotonic()-start:.0f}s', flush=True)
            complete = not errors and time.monotonic() - start >= args.seconds
    finally:
        stop.set()
        preview_close(preview)
        for t in threads:
            t.join(timeout=3)
        (args.output / 'summary.json').write_text(json.dumps(dict(
            schema='open_perception_checkerboard_v1', pairs=count,
            complete=complete, errors=errors, image_size=list(core.WH),
            roi_xywh=list(args.roi), baseline_range_m=list(args.baseline_range_m), rectified=False,
            initial_calibration_provided=args.profile is not None,
            board_inner_corners=list(args.corners), square_mm=args.board_mm), indent=2))
    if not complete or count < 40:
        raise RuntimeError(f'Incomplete/short capture: pairs={count}, errors={errors}')


def fit(args):
    root = args.output.resolve()
    saved_profile = root / 'initial_calibration.json'
    summary = json.loads((root / 'summary.json').read_text())
    if summary.get('initial_calibration_provided') and not saved_profile.is_file():
        raise FileNotFoundError('Capture initial_calibration.json is missing')
    profile_path = ((args.profile or (saved_profile if saved_profile.is_file() else None))
                    if args.fit_only else (saved_profile if saved_profile.is_file() else None))
    if profile_path is not None:
        if read_calibration(profile_path)['image_size'] != list(core.WH):
            raise ValueError('Initial calibration image_size must match capture ROI')
        load_initial(profile_path)
    def validate_record(record):
        s = json.loads((record / 'summary.json').read_text())
        if (s.get('schema') != 'open_perception_checkerboard_v1'
                or not s['complete'] or s['errors'] or s['rectified']
                or s['image_size'] != list(core.WH) or s['board_inner_corners'] != list(core.PATTERN)):
            raise ValueError('Invalid capture or board size mismatch')
        rows = [json.loads(v) for v in (record / 'stereo_pair_manifest.jsonl').read_text().splitlines()]
        if len(rows) != s['pairs'] or len(rows) < 40:
            raise ValueError('Incomplete manifest')
        for row in rows:
            if abs(row['left']['stamp_ns'] - row['right']['stamp_ns']) > 2_000_000:
                raise ValueError('Stereo timestamp mismatch')
            for eye in ('left', 'right'):
                p = (record / row[eye]['file']).resolve()
                if not p.is_relative_to(record) or not p.is_file():
                    raise ValueError('Image missing/outside capture')
        return rows
    def gray(record, frame):
        image = cv2.imread(str(record / frame['file']), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (core.WH[1], core.WH[0]):
            raise ValueError('Invalid raw grayscale image')
        return image
    results = args.results.resolve() if args.results else root / 'results'
    results.parent.mkdir(parents=True, exist_ok=True)
    core.run(SimpleNamespace(record=root, initial_calibration=profile_path, board_mm=args.board_mm,
                             output=results, sample_stride=1), load_initial, validate_record, gray)
    result = results / 'stereo_calibration.json'
    if not result.is_file():
        raise RuntimeError(f'Joint intrinsic calibration failed; inspect {results / "report.json"}')
    print('K/D refer to the saved ROI image; use the same ROI when running perception.')
    print('Joint intrinsics + stereo result:', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True,
                        help='New capture directory, or existing capture with --fit-only')
    parser.add_argument('--initial-calibration', dest='profile', type=Path,
                        help='Optional initial fisheye JSON from this camera pair; omitted: estimate from checkerboards')
    parser.add_argument('--board-mm', type=float, required=True,
                        help='Measured edge of one black/white square in millimeters')
    parser.add_argument('--corners', type=int, nargs=2, default=(5, 4), metavar=('COLS', 'ROWS'),
                        help='Inner corner columns and rows, not square counts (default: 5 4)')
    parser.add_argument('--roi', type=int, nargs=4, default=(8, 8, 2048, 1536),
                        metavar=('X', 'Y', 'WIDTH', 'HEIGHT'))
    parser.add_argument('--baseline-range-m', type=float, nargs=2,
                        metavar=('MIN', 'MAX'), help='Expected physical stereo baseline bounds')
    parser.add_argument('--seconds', type=int, default=120)
    parser.add_argument('--no-preview', action='store_true',
                        help='Do not open the live preview window')
    parser.add_argument('--preview-scale', type=int, default=1280,
                        help='Preview window width in pixels (default 1280)')
    parser.add_argument('--preview-hz', type=float, default=10.0,
                        help='Preview refresh rate (default 10; use 2-4 over ssh -X)')
    parser.add_argument('--fit-only', action='store_true')
    parser.add_argument('--results', type=Path, help='New results directory for fitting (default: capture/results)')
    for eye in ('left', 'right'):
        parser.add_argument('--' + eye + '-socket', default=(
            '/tmp/aimrt_dmabuf_aima_hal_sensor_stereo_head_front_' + eye + '_rgb_image.sock'))
        parser.add_argument('--' + eye + '-frame', default=(
            'stereo_head_front' if eye == 'left' else 'stereo_head_front_right'))
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.fit_only:
        summary = json.loads((args.output / 'summary.json').read_text())
        args.roi = summary['roi_xywh']
        args.corners = summary['board_inner_corners']
        if args.baseline_range_m is None:
            args.baseline_range_m = summary['baseline_range_m']
    elif args.baseline_range_m is None:
        args.baseline_range_m = (0.05, 0.08)
    if (not np.isfinite(args.board_mm) or not 20 <= args.board_mm <= 100
            or not 30 <= args.seconds <= 600 or min(args.corners) < 3
            or not all(np.isfinite(args.baseline_range_m))
            or not 0 < args.baseline_range_m[0] < args.baseline_range_m[1]
            or min(args.roi[:2]) < 0 or min(args.roi[2:]) < 2):
        parser.error('Invalid board, duration, baseline bounds or ROI')
    if args.corners[0] == args.corners[1]:
        parser.error('Use a rectangular inner-corner grid; square grids have unsupported 90-degree ambiguity')
    core.WH = tuple(args.roi[2:])
    core.PATTERN = tuple(args.corners)
    core.BASELINE_RANGE = tuple(args.baseline_range_m)
    if not args.fit_only and args.profile is not None:
        initial = read_calibration(args.profile)
        if initial['image_size'] != list(core.WH):
            parser.error('Initial calibration image_size must match selected ROI width and height')
        load_initial(args.profile)
    cv2.setNumThreads(2)
    if not args.fit_only:
        capture(args)
    fit(args)
