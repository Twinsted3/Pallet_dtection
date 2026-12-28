"""XYZ conversion preserving row order, invalid pixels, timestamps and frame IDs."""
from array import array
import numpy as np
from sensor_msgs.msg import PointCloud2, PointField


def xyz_array(msg):
    """Read by field name/offset; support row padding, either endian and float32/64."""
    if msg.point_step <= 0 or msg.row_step < msg.width * msg.point_step:
        raise ValueError('Invalid point_step or row_step')
    if len(msg.data) < msg.height * msg.row_step:
        raise ValueError('PointCloud2 data shorter than height * row_step')
    result = np.empty((msg.height, msg.width, 3), dtype=np.float32)
    fields = {field.name: field for field in msg.fields}
    endian = '>' if msg.is_bigendian else '<'
    for index, name in enumerate(('x', 'y', 'z')):
        field = fields.get(name)
        if field is None or field.count != 1:
            raise ValueError(f'Missing scalar {name} field')
        code = {PointField.FLOAT32: 'f4', PointField.FLOAT64: 'f8'}.get(field.datatype)
        if code is None:
            raise ValueError(f'{name} must be FLOAT32 or FLOAT64')
        dtype = np.dtype(endian + code)
        if field.offset + dtype.itemsize > msg.point_step:
            raise ValueError(f'{name} field exceeds point_step')
        if msg.height * msg.width:
            result[:, :, index] = np.ndarray(
                (msg.height, msg.width), dtype=dtype, buffer=msg.data,
                offset=field.offset, strides=(msg.row_step, msg.point_step))
    return result


def xyz_cloud(points, header, width=None, height=None):
    points = np.asarray(points, dtype='<f4')
    if points.ndim < 2 or points.shape[-1] != 3:
        raise ValueError('Expected an XYZ array')
    if width is None:
        height, width = points.shape[:2] if points.ndim == 3 else (1, len(points))
    if height is None or points.size != width * height * 3:
        raise ValueError('Point count does not match requested dimensions')
    data = array('B')
    data.frombytes(memoryview(np.ascontiguousarray(points)).cast('B') if points.size else b'')
    return PointCloud2(
        header=header, height=height, width=width,
        fields=[PointField(name=name, offset=i * 4, datatype=PointField.FLOAT32, count=1)
                for i, name in enumerate(('x', 'y', 'z'))],
        is_bigendian=False, point_step=12, row_step=width * 12,
        data=data,
        is_dense=bool(np.isfinite(points).all()))


def run_node(node_type, args=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    rclpy.init(args=args)
    node = None
    try:
        node = node_type()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
