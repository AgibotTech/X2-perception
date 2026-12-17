"""Select the calibrated NV12 ROI by plane offsets, without another pixel copy."""

import copy


def configure_recorder(recorder, roi_xy=(8, 8), output_wh=(2048, 1536), source_frames=()):
    validate_buffer = recorder.validate_nv12
    copy_frame = recorder.copy_frame
    x, y = map(int, roi_xy)
    width, height = map(int, output_wh)
    if min(x, y) < 0 or x % 2 or y % 2:
        raise ValueError("NV12 ROI offsets must be nonnegative even numbers")

    def validate(meta):
        actual = validate_buffer(meta)
        if source_frames and meta.get("frame_id") not in source_frames:
            raise ValueError("Unexpected stereo camera frame")
        if actual == (width, height):
            return actual
        if actual != (width + 2 * x, height + 2 * y):
            raise ValueError(f"Camera dimensions {actual} do not match calibrated ROI")
        return actual

    def cropped(sock):
        frame = copy_frame(sock)
        if validate(frame.meta) == (width, height):
            return frame
        meta = copy.deepcopy(frame.meta)
        luma, chroma = meta["planes"]
        luma.update(
            width=width,
            height=height,
            offset=luma["offset"] + y * luma["pitch"] + x,
            psize=luma["pitch"] * height,
        )
        chroma.update(
            width=width // 2,
            height=height // 2,
            offset=chroma["offset"] + (y // 2) * chroma["pitch"] + x,
            psize=chroma["pitch"] * (height // 2),
        )
        validate(meta)
        frame.meta = meta
        return frame

    recorder.validate_nv12 = validate
    recorder.copy_frame = cropped
