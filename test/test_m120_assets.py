import math
from pathlib import Path
from types import SimpleNamespace as Obj
import unittest

import cv2
import numpy as np

from check_m120 import measurement


class M120Test(unittest.TestCase):
    def test_template(self):
        folder = Path(__file__).resolve().parents[1] / "template"
        model = np.full((14, 120), 255, dtype=np.uint8)
        model[3:, 20:50] = 0
        model[3:, 70:100] = 0
        for scale in (1, 6):
            mask = cv2.imread(str(folder / f"pallet_m120_{scale}px_cm.png"), cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(mask)
            self.assertEqual(mask.dtype, np.uint8)
            np.testing.assert_equal(mask, model.repeat(scale, 0).repeat(scale, 1))

    def test_projected_heading(self):
        for angle in (-25, -10, 0, 10, 25):
            for pitch in (0, 15):
                a, p = math.radians(angle)/2, math.radians(pitch)/2
                # Compose a Y rotation and a local X pitch.
                q = Obj(x=math.cos(a)*math.sin(p), y=math.sin(a)*math.cos(p),
                        z=-math.sin(a)*math.sin(p), w=math.cos(a)*math.cos(p))
                pose = Obj(position=Obj(x=0, y=0.2, z=1.18), orientation=q)
                self.assertAlmostEqual(measurement(pose)[3], angle)
                q.w = 0
                with self.assertRaises(ValueError):
                    measurement(pose)


if __name__ == '__main__':
    unittest.main()
