"""Regression coverage for PointCloud2 layouts that naive reshape/readers corrupt."""
import struct
import numpy as np
import pytest
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from pointcloud_utils import xyz_array, xyz_cloud


@pytest.mark.parametrize('bigendian', [False, True])
@pytest.mark.parametrize('float64', [False, True])
def test_offsets_padding_endian_invalid_pixels_and_units(bigendian, float64):
    fmt = ('>' if bigendian else '<') + ('d' if float64 else 'f')
    size = 8 if float64 else 4
    point_step = 4 + 3*size
    width, height = 3, 2
    row_step = width*point_step + 8
    data = bytearray(row_step*height)
    points = np.array([[[1000, 2000, 3000], [0, 0, 0], [np.nan, 5, 6]],
                       [[-1000, 500, 1500], [1, np.inf, 3], [7, 8, 9]]], dtype=np.float32)
    fields = [PointField(name=name, offset=4+i*size,
                        datatype=PointField.FLOAT64 if float64 else PointField.FLOAT32, count=1)
              for i, name in enumerate(('z', 'x', 'y'))]
    for row in range(height):
        for col in range(width):
            for field in fields:
                struct.pack_into(fmt, data, row*row_step + col*point_step + field.offset,
                                 points[row, col, ('x', 'y', 'z').index(field.name)])
    header = Header(frame_id='depth_camera_frame')
    header.stamp.sec, header.stamp.nanosec = 123, 456789
    msg = PointCloud2(header=header, width=width, height=height, fields=fields,
                     is_bigendian=bigendian, point_step=point_step, row_step=row_step, data=bytes(data))
    np.testing.assert_equal(xyz_array(msg), points)
    converted = xyz_cloud(xyz_array(msg)*0.001, header)
    assert converted.header == header
    assert (converted.height, converted.width, converted.row_step) == (2, 3, 36)
    assert not converted.is_dense
    np.testing.assert_allclose(xyz_array(converted), points*0.001, equal_nan=True)
    organized = xyz_cloud(xyz_array(converted), converted.header, 2, 3)
    np.testing.assert_equal(xyz_array(organized).reshape(-1, 3), (points*0.001).reshape(-1, 3))


def test_invalid_layout_rejected():
    msg = xyz_cloud(np.zeros((2, 3, 3), dtype=np.float32), Header())
    with pytest.raises(ValueError, match='count'):
        xyz_cloud(xyz_array(msg), msg.header, 4, 2)
    msg.row_step = 1
    with pytest.raises(ValueError, match='row_step'):
        xyz_array(msg)
    msg.row_step = 36
    msg.data = msg.data[:-1]
    with pytest.raises(ValueError, match='shorter'):
        xyz_array(msg)


def test_missing_xyz_rejected():
    msg = xyz_cloud(np.ones((2, 2, 3)), Header())
    msg.fields.pop()
    with pytest.raises(ValueError, match='Missing scalar z'):
        xyz_array(msg)
