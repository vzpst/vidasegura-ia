"""Testes do canal de avisos do serve.py (sem rede externa: servidor local em porta livre)."""

from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import serve  # noqa: E402


class AlertChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = serve.make_server(0)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        request = urllib.request.Request(self.base + path, data=body, method="POST" if body else "GET",
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())

    def test_post_then_poll_only_new_alerts_of_the_room(self):
        status, first = self.request("/api/alertas/salateste1", {"nivel": 2, "titulo": "Nível 2", "texto": "x", "simulacao": True, "extra": "ignorado"})
        self.assertEqual(status, 201)
        self.assertNotIn("extra", first)
        self.request("/api/alertas/outrasala1", {"nivel": 3})
        _, listing = self.request("/api/alertas/salateste1?depois=0")
        self.assertEqual([alert["id"] for alert in listing["alertas"]], [first["id"]])
        _, empty = self.request(f"/api/alertas/salateste1?depois={first['id']}")
        self.assertEqual(empty["alertas"], [])

    def test_rejects_bad_room_and_oversized_body(self):
        with self.assertRaises(urllib.error.HTTPError) as bad_room:
            self.request("/api/alertas/x!", {"nivel": 1})
        self.assertEqual(bad_room.exception.code, 404)
        with self.assertRaises(urllib.error.HTTPError) as too_big:
            self.request("/api/alertas/salateste2", {"texto": "a" * 5000})
        self.assertEqual(too_big.exception.code, 413)

    def test_static_files_still_served_without_cache(self):
        with urllib.request.urlopen(self.base + "/cuidador.html", timeout=5) as response:
            self.assertEqual(response.status, 200)
            self.assertIn("no-store", response.headers["Cache-Control"])


if __name__ == "__main__":
    unittest.main()
