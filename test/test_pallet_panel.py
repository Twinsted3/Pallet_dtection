"""Panel tests without requiring an active detector or a ROS graph."""
import json
from enum import Enum
from types import SimpleNamespace
from pathlib import Path
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import yaml
from pallet_panel import Detector, TYPES, checked, make_server


def profile(suffix=''):
    path = Path(__file__).resolve().parents[1] / 'config' / f'pallet_detection{suffix}.yaml'
    return yaml.safe_load(path.read_text(encoding='utf8'))['pallet_detection']['ros__parameters']


class FakeDetector:
    def __init__(self):
        self.values = {**profile(), **profile('_real')}
        self.offline = False

    def read(self):
        if self.offline:
            raise RuntimeError('offline')
        return self.values.copy()

    def write(self, changes):
        new = {**self.read(), **changes}
        if new['min_z_cutoff'] >= new['max_z_cutoff']:
            raise ValueError('invalid bounds')
        self.values = new


class PanelTest(unittest.TestCase):
    def test_jazzy_read(self):
        # Jazzy Parameter.Type is an Enum, ParameterValue.type is a uint8.
        class Kind(Enum):
            BOOL = 1
            INTEGER = 2
            DOUBLE = 3

        kinds = {bool: Kind.BOOL, int: Kind.INTEGER, float: Kind.DOUBLE}
        params = FakeDetector().values
        values = []
        for name in TYPES:
            kind = kinds[type(params[name])]
            field = kind.name.lower() + '_value'
            values.append(SimpleNamespace(type=kind.value, **{field: params[name]}))
        detector = Detector.__new__(Detector)
        detector.parameter = SimpleNamespace(Type=Kind)
        detector.reader = None
        detector.get_type = SimpleNamespace(Request=SimpleNamespace)
        detector.call = lambda client, req: SimpleNamespace(values=values)
        self.assertEqual(detector.read(), params)
        values[0].type = Kind.INTEGER.value
        with self.assertRaisesRegex(RuntimeError, 'thres.*DOUBLE.*2'):
            detector.read()
        values[0].type = 0
        with self.assertRaisesRegex(RuntimeError, 'thres.*DOUBLE.*0'):
            detector.read()

    def test_config(self):
        params = {**profile(), **profile('_real')}
        self.assertEqual(TYPES, {k: type(v) for k, v in params.items()})
        self.assertIs(type(checked({'thres': 1})['thres']), float)
        for patch in ({'foo': 5}, {'thres': float('nan')}, {'k_search': 1.5},
                      {'active_segment': 1}, {'thres': True}):
            with self.assertRaises(ValueError):
                checked(patch)

    def test_web(self):
        fake = FakeDetector()
        with make_server(fake, '/pallet_detection', 0) as server:
            base = f'http://127.0.0.1:{server.server_port}'
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            def send(data, origin=base):
                req = Request(base + '/state', json.dumps(data).encode(),
                              {'Content-Type': 'application/json', 'Origin': origin})
                with urlopen(req, timeout=3) as res:
                    return json.load(res)['values']
            try:
                with self.assertRaises(HTTPError) as error:
                    send({'thres': 0.6}, 'http://example.org')
                self.assertEqual(error.exception.code, 403)
                with self.assertRaises(HTTPError) as error:
                    send({'thres': 0.6, 'min_z_cutoff': 3})
                self.assertEqual(error.exception.code, 400)
                self.assertEqual(fake.values['thres'], 0.9)
                values = send({'thres': 0.6, 'min_z_cutoff': 3, 'max_z_cutoff': 4})
                self.assertEqual(values['thres'], 0.6)
                with urlopen(base + '/params.yaml', timeout=3) as res:
                    self.assertEqual(yaml.safe_load(res)['pallet_detection']['ros__parameters'], values)
                fake.offline = True
                with self.assertRaises(HTTPError) as error:
                    urlopen(base + '/state', timeout=3)
                self.assertEqual(error.exception.code, 503)
            finally:
                server.shutdown()
                thread.join()


if __name__ == '__main__':
    unittest.main()
