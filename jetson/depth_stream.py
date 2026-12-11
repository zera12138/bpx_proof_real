#!/usr/bin/env python3
"""Feed D435 depth observations to the PROOF controller on the Jetson."""

import argparse
from collections import deque
import json
import math
import socket
import struct
import sys
import time

import numpy as np


SERIAL = ""
DEVICE_WIDTH, DEVICE_HEIGHT, DEVICE_FPS = 480, 270, 30
RAW_WIDTH, RAW_HEIGHT = 48, 27
CROP = 2
WIDTH, HEIGHT = RAW_WIDTH - 2 * CROP, RAW_HEIGHT - 2 * CROP
NEAR, FAR = 0.1, 2.0
POLICY_CAPTURE_PERIOD = 0.060
MAX_FRAME_AGE = 0.120
DEPTH_PORT = 19875
HEADER = struct.Struct("<Id")
QUALITY_FLAG = struct.Struct("<B")


class DepthPreprocessor:
    """Remap the calibrated native stream to the training-camera rays."""

    def __init__(self, intrinsics, depth_scale, project=None):
        if not math.isfinite(depth_scale) or depth_scale <= 0.0:
            raise ValueError("Camera returned an invalid depth scale.")
        self.scale = depth_scale
        self.shape = (intrinsics.height, intrinsics.width)
        x = ((np.arange(RAW_WIDTH) + 0.5) / RAW_WIDTH - 0.5) * 2 * math.tan(math.radians(87) / 2)
        y = ((np.arange(RAW_HEIGHT) + 0.5) / RAW_HEIGHT - 0.5) * 2 * math.tan(math.radians(58) / 2)
        x, y = np.meshgrid(x, y)
        if any(intrinsics.coeffs):
            if project is None:
                raise ValueError("Calibrated distortion requires a RealSense projection.")
            pixels = np.array([project(intrinsics, [u, v, 1.0]) for u, v in zip(x.ravel(), y.ravel())])
            u, v = pixels.reshape(RAW_HEIGHT, RAW_WIDTH, 2).transpose(2, 0, 1)
        else:
            u = x * intrinsics.fx + intrinsics.ppx
            v = y * intrinsics.fy + intrinsics.ppy
        if not np.isfinite(u).all() or not np.isfinite(v).all():
            raise ValueError("Camera intrinsics projected nonfinite pixels.")
        u, v = np.floor(u + 0.5).astype(np.intp), np.floor(v + 0.5).astype(np.intp)
        inside = (u >= 0) & (u < intrinsics.width) & (v >= 0) & (v < intrinsics.height)
        crop = np.s_[CROP:-CROP, CROP:-CROP]
        self.inside = inside[crop]
        self.u = np.clip(u, 0, intrinsics.width - 1)[crop]
        self.v = np.clip(v, 0, intrinsics.height - 1)[crop]
        gaussian_edge = math.exp(-0.5)
        self.edge_weight = gaussian_edge / (1 + 2 * gaussian_edge)
        self.center_weight = 1 / (1 + 2 * gaussian_edge)

    def process(self, raw):
        if raw.shape != self.shape or raw.dtype != np.uint16:
            raise ValueError("Unexpected native Z16 image shape or pixel type.")
        samples = raw[self.v, self.u]
        valid = self.inside & (samples != 0)
        # Z16 is already the distance along the camera axis. Use the
        # training far-fill for holes, then reflect-blur and normalize.
        depth = np.where(valid, np.minimum(samples * self.scale, FAR), FAR)
        horizontal = np.pad(depth, ((0, 0), (1, 1)), mode="reflect")
        smoothed = self.edge_weight * (horizontal[:, :-2] + horizontal[:, 2:])
        smoothed += self.center_weight * horizontal[:, 1:-1]
        vertical = np.pad(smoothed, ((1, 1), (0, 0)), mode="reflect")
        smoothed = self.edge_weight * (vertical[:-2] + vertical[2:])
        smoothed += self.center_weight * vertical[1:-1]
        normalized = (np.clip(smoothed, NEAR, FAR) - NEAR) / (FAR - NEAR)
        return normalized.astype("<f4"), float(valid.mean())


class CaptureClock:
    """Map fresh device frames to Linux's monotonic clock and select a cadence."""

    def __init__(self):
        self.offsets = deque(maxlen=180)
        self.device_time = None
        self.frame_number = None
        self.domain = None
        self.latest_arrival = time.monotonic()
        self.selected_device_time = None
        self.selected_host_time = -math.inf

    def sample(self, frame, arrival, warmup=False):
        device_time = frame.get_timestamp() * 0.001
        number = frame.get_frame_number()
        domain = frame.get_frame_timestamp_domain()
        if not math.isfinite(device_time):
            return None
        if self.domain is not None and domain != self.domain:
            # The USB clock can switch to the global domain while warming up.
            if not warmup:
                raise RuntimeError("RealSense timestamp domain changed during capture.")
            self.offsets.clear()
            self.device_time = None
            self.frame_number = None
        self.domain = domain
        if self.frame_number is not None:
            if number < self.frame_number or device_time < self.device_time:
                raise RuntimeError("RealSense capture clock restarted.")
            if number == self.frame_number or device_time == self.device_time:
                return None
        self.device_time = device_time
        self.frame_number = number
        self.latest_arrival = arrival
        self.offsets.append(arrival - device_time)
        if warmup:
            return None
        # At 30 Hz this usually selects every second frame (66.7 ms).
        if self.selected_device_time is not None and device_time - self.selected_device_time < POLICY_CAPTURE_PERIOD:
            return None
        self.selected_device_time = device_time
        capture_time = min(arrival, device_time + min(self.offsets))
        if capture_time <= self.selected_host_time:
            return None
        self.selected_host_time = capture_time
        return capture_time


def wait_for_depth(pipeline, clock):
    while time.monotonic() - clock.latest_arrival < 1.0:
        try:
            frame = pipeline.wait_for_frames(200).get_depth_frame()
        except RuntimeError:
            continue
        if frame:
            return frame
    raise RuntimeError("D435 delivered no fresh depth frame for 1 second.")


def stream_depth(args, sender):
    import pyrealsense2 as rs

    pipeline = rs.pipeline()
    config = rs.config()
    if args.serial:
        config.enable_device(args.serial)
    config.enable_stream(rs.stream.depth, DEVICE_WIDTH, DEVICE_HEIGHT, rs.format.z16, DEVICE_FPS)
    profile = pipeline.start(config)
    try:
        camera = profile.get_device()
        stream = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        intrinsics = stream.get_intrinsics()
        scale = camera.first_depth_sensor().get_depth_scale()
        if any(intrinsics.coeffs) and intrinsics.model == rs.distortion.inverse_brown_conrady:
            raise RuntimeError("The depth profile's inverse Brown-Conrady coefficients require another projection.")
        preprocessor = DepthPreprocessor(intrinsics, scale, rs.rs2_project_point_to_pixel)
        print(
            "[depth] serial={} Z16 {}x{} @ {} Hz, scale={:.6g} m, fx={:.2f}, "
            "fy={:.2f}, cx={:.2f}, cy={:.2f}".format(
                camera.get_info(rs.camera_info.serial_number), intrinsics.width, intrinsics.height,
                stream.fps(), scale, intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy,
            ),
            flush=True,
        )
        clock = CaptureClock()
        for _ in range(15):
            frame = wait_for_depth(pipeline, clock)
            clock.sample(frame, time.monotonic(), warmup=True)

        selected = accepted = published = low_validity = stale = 0
        recent_validity = deque(maxlen=300)
        accepted_times = deque(maxlen=300)
        report_at = time.monotonic() + 5.0
        while not args.frames or selected < args.frames:
            frame = wait_for_depth(pipeline, clock)
            captured = clock.sample(frame, time.monotonic())
            if captured is None:
                continue
            selected += 1
            image, validity = preprocessor.process(np.asanyarray(frame.get_data()))
            recent_validity.append(validity)
            if time.monotonic() - captured > MAX_FRAME_AGE:
                stale += 1
            else:
                good_quality = validity >= args.min_valid_fraction
                accepted += 1
                low_validity += not good_quality
                accepted_times.append(captured)
                if sender is not None:
                    packet = HEADER.pack(selected & 0xffffffff, captured) + image.tobytes()
                    packet += QUALITY_FLAG.pack(good_quality)
                    sender.sendto(packet, ("127.0.0.1", args.port))
                    published += 1
            if time.monotonic() >= report_at or selected == args.frames:
                hz = ((len(accepted_times) - 1) / (accepted_times[-1] - accepted_times[0])
                      if len(accepted_times) > 1 else 0.0)
                report = dict(selected=selected, accepted=accepted, published=published,
                              low_validity=low_validity, rejected_stale=stale,
                              valid_fraction_median=round(float(np.median(recent_validity)), 4),
                              valid_fraction_min=round(float(min(recent_validity)), 4),
                              accepted_rate_hz=round(hz, 2))
                print("[depth] " + json.dumps(report), flush=True)
                report_at = time.monotonic() + 5.0
        return accepted - low_validity
    finally:
        pipeline.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", default=SERIAL, help="D435 serial number. Pass an empty string to auto-select.")
    parser.add_argument("--port", type=int, default=DEPTH_PORT, help="Controller's local UDP depth port.")
    parser.add_argument("--min-valid-fraction", type=float, default=0.25,
                        help="Minimum observed depth fraction for preflight and quality logs.")
    parser.add_argument("--check", action="store_true", help="Measure the camera without sending UDP.")
    parser.add_argument("--frames", type=int, default=None,
                        help="Stop after this many selected frames (default: 30 for --check, otherwise continuous).")
    args = parser.parse_args()
    if args.frames is None:
        args.frames = 30 if args.check else 0
    if args.frames < 0 or (args.check and args.frames < 3):
        parser.error("--frames must be nonnegative, with at least 3 selected frames for --check.")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    if not 0.0 < args.min_valid_fraction <= 1.0:
        parser.error("--min-valid-fraction must be greater than 0 and at most 1.")
    try:
        if args.check:
            return 0 if stream_depth(args, None) >= 3 else 1
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            stream_depth(args, sender)
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print("[depth] {}".format(error), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
