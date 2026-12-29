#!/usr/bin/env python3
"""Loopback-only ROS 2 parameter panel for pallet_detection."""
import argparse
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

# Label, slider minimum/maximum/step. Integral steps denote ROS integers
# except for the fields explicitly defined with floating point steps.
GROUPS = {
    '模板匹配': {
        'thres': ['匹配阈值', 0, 1, 0.005],
        'match_method': ['匹配算法', 0, 5, 1],
        'manual_scale': ['手动指定尺度'],
        'scale_par': ['手动尺度', 0.1, 10, 0.01],
        'min_scale': ['搜索最小尺度', 0.1, 10, 0.1],
        'max_scale': ['搜索最大尺度', 0.1, 10, 0.1],
        'change_thres': ['尺度变化阈值', 0, 1, 0.005],
        'scale_change_rate_': ['每帧尺度调整量', 0, 0.5, 0.001],
    },
    '点云与地面': {
        'active_remove_floor': ['去除地面'],
        'floor_distance_thresh': ['平面距离容差 · m', 0.001, 0.2, 0.001],
        'downsample_scale': ['降采样步长', 1, 8, 1],
        **{f'{side}_{axis}_cutoff': [f'{axis.upper()} {label} · m', -5, 5, 0.01]
           for axis in 'xyz' for side, label in [('min', '下限'), ('max', '上限')]},
    },
    '区域分割': {
        'active_segment': ['区域生长分割'],
        'min_cluster_size': ['最小簇点数', 1, 10000, 1],
        'max_cluster_size': ['最大簇点数', 1, 1000000, 1],
        'neighbor_number': ['区域生长邻居数', 1, 200, 1],
        'k_search': ['法线估计邻居数', 1, 500, 1],
        'curvature_thres': ['曲率阈值', 0, 50, 0.01],
        'smooth_thresh': ['平滑角度 · °', 0, 90, 0.1],
    },
    '滤波与显示': {
        'process_noise': ['过程噪声', 0, 0.1, 0.0001],
        'measure_noise': ['测量噪声', 0.0001, 0.5, 0.0001],
        'opencv_show': ['启用 OpenCV 窗口'],
        'template_matching_show': ['显示匹配框'],
        'pallet_gt_x': ['参考 X · m', -10, 10, 0.001],
        'pallet_gt_y': ['参考 Y · m', -10, 10, 0.001],
        'pallet_gt_yaw': ['参考偏航角 · rad', -3.142, 3.142, 0.001],
    },
    '预留法线参数': {
        'normal_estimation_method': ['估计方法', 0, 3, 1],
        'border_policy_ignore': ['忽略边界'],
        'publish_normal': ['发布法线'],
        'normal_smoothing_size': ['平滑尺寸', 0.1, 100, 0.1],
        'max_depth_change_factor': ['最大深度变化因子', 0.001, 1, 0.001],
        'depth_dependent_smoothing': ['深度相关平滑'],
    },
}
FIELDS = {key: spec for group in GROUPS.values() for key, spec in group.items()}
TYPES = {key: bool if len(spec) == 1 else type(spec[-1]) for key, spec in FIELDS.items()}


def checked(changes):
    if not isinstance(changes, dict) or not changes:
        raise ValueError('没有可提交的参数')
    result = {}
    for key, val in changes.items():
        kind = TYPES.get(key)
        if kind is float and type(val) is int:
            val = float(val)
        if kind is None or type(val) is not kind or not math.isfinite(val):
            raise ValueError(f'{key} 参数名、数值或类型无效')
        if kind is int and not -(2**31) <= val < 2**31:
            raise ValueError(f'{key} 超出整数范围')
        if key in ('max_scale', 'min_scale', 'scale_par') and not 0 < val <= 100:
            raise ValueError('尺度须大于 0 且不超过 100')
        result[key] = val
    return result


class Detector:
    def __init__(self, target):
        import rclpy
        from rcl_interfaces.srv import GetParameters, SetParametersAtomically
        from rclpy.parameter import Parameter
        self.ros, self.parameter = rclpy, Parameter
        self.get_type, self.set_type = GetParameters, SetParametersAtomically
        self.node = rclpy.create_node('pallet_parameter_panel', start_parameter_services=False)
        self.reader = self.node.create_client(GetParameters, target + '/get_parameters')
        self.writer = self.node.create_client(SetParametersAtomically, target + '/set_parameters_atomically')

    def call(self, client, request):
        if not client.wait_for_service(timeout_sec=0.35):
            raise RuntimeError('等待检测节点，请检查节点名称和 ROS_DOMAIN_ID')
        future = client.call_async(request)
        self.ros.spin_until_future_complete(self.node, future, timeout_sec=4.0)
        if not future.done():
            future.cancel()
            raise RuntimeError('节点响应超时，修改结果未知，请核对读回值')
        return future.result()

    def read(self):
        values = self.call(self.reader, self.get_type.Request(names=list(FIELDS))).values
        params = {}
        for key, value in zip(FIELDS, values):
            typ = self.parameter.Type
            expected = {bool: typ.BOOL, int: typ.INTEGER, float: typ.DOUBLE}[TYPES[key]]
            # ROS 2 Jazzy returns a numeric type ID, not a Parameter.Type enum.
            if value.type != expected.value:
                raise RuntimeError(
                    f'参数 {key} 应为 {expected.name} ({expected.value})，'
                    f'节点返回类型编号 {value.type}（0 表示未设置）')
            params[key] = getattr(value, expected.name.lower() + '_value')
        if len(params) != len(FIELDS):
            raise RuntimeError('检测器返回的参数不完整')
        return params

    def write(self, changes):
        params = [self.parameter(k, value=v).to_parameter_msg() for k, v in changes.items()]
        result = self.call(self.writer, self.set_type.Request(parameters=params)).result
        if not result.successful:
            raise ValueError(result.reason or '节点拒绝了修改')


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, data, mime='application/json'):
        if isinstance(data, dict):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_request(self, write=False):
        host = self.headers.get('Host', '')
        if host.split(':')[0] not in ('127.0.0.1', 'localhost'):
            return self.reply(403, {'error': '请通过本机地址访问'})
        if not write and self.path == '/':
            return self.reply(200, self.server.page, 'text/html')
        if not write and self.path == '/schema':
            return self.reply(200, {'target': self.server.target, 'groups': GROUPS,
                                    'integers': [k for k, t in TYPES.items() if t is int]})
        if self.path not in (('/state',) if write else ('/state', '/params.yaml')):
            return self.reply(404, {'error': '未知路径'})
        try:
            changes = None
            if write:
                if (self.headers.get('Origin') != 'http://' + host or
                        self.headers.get_content_type() != 'application/json'):
                    return self.reply(403, {'error': '仅允许本机面板提交'})
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 16384:
                    raise ValueError('请求长度无效')
                changes = checked(json.loads(self.rfile.read(size)))
            with self.server.lock:
                if changes:
                    self.server.detector.write(changes)
                values = self.server.detector.read()
            if self.path == '/params.yaml':
                data = {self.server.target.lstrip('/'): {'ros__parameters': values}}
                return self.reply(200, yaml.safe_dump(data, sort_keys=False).encode(), 'text/yaml')
            return self.reply(200, {'values': values})
        except (ValueError, OverflowError) as error:
            return self.reply(400, {'error': str(error)})
        except Exception as error:
            return self.reply(503, {'error': str(error)})

    def do_GET(self):
        self.handle_request()

    def do_POST(self):
        self.handle_request(True)


def make_server(detector, target, port):
    page = Path(__file__).with_name('pallet_panel.html').read_bytes()
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.detector, server.target, server.page = detector, target, page
    server.lock = threading.Lock()
    return server


def main():
    import rclpy
    from rclpy.utilities import remove_ros_args
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', default='/pallet_detection')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args(remove_ros_args()[1:])
    target = '/' + args.target.strip('/')
    rclpy.init()
    detector = Detector(target)
    try:
        with make_server(detector, target, args.port) as server:
            print(f'{target}  http://127.0.0.1:{server.server_port}', flush=True)
            server.timeout = 0.25
            while rclpy.ok():
                server.handle_request()
    except KeyboardInterrupt:
        pass
    finally:
        detector.node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
