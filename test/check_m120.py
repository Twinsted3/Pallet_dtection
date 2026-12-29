#!/usr/bin/env python3
"""Read-only field check. Measure a stationary target in the camera frame."""
import argparse
import math
import time
from collections import Counter

import numpy as np


def measurement(pose):
    q, p = pose.orientation, pose.position
    values = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
    if not all(map(math.isfinite, values)) or abs(sum(i*i for i in values[3:])-1)>1e-4:
        raise ValueError('Invalid pose or quaternion')
    # Front frame +Z expressed in the camera frame, projected into camera XZ.
    angle = math.atan2(2*(q.x*q.z + q.w*q.y), 1 - 2*(q.x*q.x + q.y*q.y))
    return [p.x, p.y, p.z, math.degrees(angle)]


def report(samples, counts, reference):
    n = counts['frames']
    if not n:
        raise RuntimeError('No frames on /pd_pallet_front. Check profile, ROS_DOMAIN_ID and camera.')
    print(f'frames={n} detected={len(samples)} ({len(samples)/n:.1%}) '
          f'misses={counts["miss"]} duplicate_or_out_of_order={counts["order"]} invalid={counts["bad"]}')
    if not samples:
        return
    data = np.asarray(samples)
    for column, label, target in zip(data.T, ('x_m', 'y_m', 'z_m', 'angle_y_deg'), reference):
        middle = np.median(column)
        print(f'{label} median={middle:+.4f} p95_abs_deviation={np.percentile(abs(column-middle),95):.4f}',
              '' if target is None else f'bias={middle-target:+.4f} p95_abs_error={np.percentile(abs(column-target),95):.4f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=15.0)
    for name in ('x', 'y', 'z', 'angle'):
        parser.add_argument('--'+name, type=float, help='Optional measured reference in m or degrees')
    args = parser.parse_args()
    if not 0 < args.seconds <= 3600:
        parser.error('seconds must be in (0,3600]')
    import rclpy
    from geometry_msgs.msg import PoseArray
    rclpy.init()
    node = rclpy.create_node('check_m120')
    counts, samples = Counter(), []
    last = None
    frame_id = None

    def receive(msg):
        nonlocal last, frame_id
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        counts['frames'] += 1
        if not msg.header.frame_id or (frame_id is not None and frame_id != msg.header.frame_id):
            counts['bad'] += 1
            return
        frame_id = msg.header.frame_id
        if last is not None and stamp <= last:
            counts['order'] += 1
            return
        last = stamp
        if not msg.poses:
            counts['miss'] += 1
        elif len(msg.poses) == 1:
            try:
                samples.append(measurement(msg.poses[0]))
            except ValueError:
                counts['bad'] += 1
        else:
            counts['bad'] += 1

    node.create_subscription(PoseArray, '/pd_pallet_front', receive, 10)
    try:
        end = time.monotonic()+args.seconds
        while time.monotonic()<end:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    print('camera frame', frame_id)
    report(samples, counts, [args.x, args.y, args.z, args.angle])


if __name__ == '__main__':
    main()
