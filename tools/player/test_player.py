"""Local catalog and read-only HTTP tests, no private cartridge data required."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from serve import Catalog, Handler, ThreadingHTTPServer


class PlayerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        server.catalog = Catalog({}, [self.folder])
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_port}"

    def get(self, path):
        with urlopen(self.base + path, timeout=3) as response:
            return response.read()

    def test_publish_replace_and_remove(self):
        self.assertEqual(json.loads(self.get("/catalog")), [])
        path = self.folder / "new.gb"
        path.write_bytes(b"unfinished")
        self.assertEqual(json.loads(self.get("/catalog")), [])
        path.write_bytes(b"a" * 32768)
        first, = json.loads(self.get("/catalog"))
        url = "/rom/{id}/{sha}".format(**first)
        self.assertEqual(self.get(url), path.read_bytes())
        replacement = self.folder / "new.tmp"
        replacement.write_bytes(b"b" * 32768)
        replacement.replace(path)
        second, = json.loads(self.get("/catalog"))
        self.assertEqual(first["id"], second["id"])
        self.assertNotEqual(first["sha"], second["sha"])
        with self.assertRaises(HTTPError) as stale:
            self.get(url)
        self.assertEqual(stale.exception.code, 404)
        path.unlink()
        self.assertEqual(json.loads(self.get("/catalog")), [])

    def test_unexpected_host(self):
        request = Request(self.base + "/catalog", headers={"Host": "unknown.invalid"})
        with self.assertRaises(HTTPError) as error:
            urlopen(request, timeout=3)
        self.assertEqual(error.exception.code, 403)

    def test_only_allowed_files(self):
        path = self.folder / "weights.pt"
        path.write_bytes(b"a" * 32768)
        (self.folder / "link.gb").symlink_to(path)
        self.assertEqual(json.loads(self.get("/catalog")), [])
        for route in ("/weights.pt", "/../serve.py", "/rom/../../serve.py", "/pkg/../Cargo.toml"):
            with self.assertRaises(HTTPError) as error:
                self.get(route)
            self.assertEqual(error.exception.code, 404)
        self.assertIn(b"Pocket Oracle", self.get("/"))
