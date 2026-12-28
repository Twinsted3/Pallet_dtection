"""Panel tests without requiring an active detector or a ROS graph."""
import json
from pathlib import Path
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import yaml
from pallet_panel import TYPES, checked, make_server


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
