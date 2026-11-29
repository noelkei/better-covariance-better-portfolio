"""Check the secret transport and fixed market-data request scope without network."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from scripts.alpaca_source_probe import acquire_one, jobs

FAKE = {"api_key_id": "PK" + "0" * 24, "secret_key": "synthetic_test_only_" * 2}


class AlpacaSourceProbeTests(unittest.TestCase):
    def test_secrets_use_stdin_not_arguments_or_metadata_and_no_redirects(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "sample.json"
            def fake_curl(args, **kwargs):
                self.assertTrue(all(value not in " ".join(args) for value in FAKE.values()))
                self.assertNotIn("--location", args)
                self.assertIn("--config", args)
                self.assertIn(FAKE["secret_key"], kwargs["input"])
                target.write_bytes(b'{"bars":[],"symbol":"SPY"}')
                return SimpleNamespace(returncode=0, stdout=json.dumps({"http_code":200,
                    "ssl_verify_result":0,"content_type":"application/json"}),
                    stderr="test " + FAKE["secret_key"])
            with patch("scripts.alpaca_source_probe.subprocess.run", fake_curl):
                record = acquire_one(jobs()[0][1], target, FAKE)
            for value in FAKE.values():
                self.assertNotIn(value, json.dumps(record))
                self.assertNotIn(value, Path(str(target) + ".request.json").read_text())
            self.assertEqual(record["http_code"], 200)

    def test_all_jobs_are_bounded_historical_read_only_data_queries(self):
        self.assertEqual(len(jobs()), 5)
        for name, url in jobs():
            parts = urlsplit(url)
            self.assertEqual(parts.netloc, "data.alpaca.markets")
            self.assertNotIn("orders", parts.path)
            query = parse_qs(parts.query)
            if name != "actions.json":
                self.assertEqual(query["feed"], ["sip"])
                self.assertEqual(query["timeframe"], ["1Day"])
                self.assertEqual(query["end"], ["2026-09-21T23:59:59-04:00"])
                self.assertEqual(query["asof"], ["2026-09-21"])
            else:
                self.assertEqual(query["data_quality"], ["all"])

    def test_unrelated_host_cannot_receive_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "host"):
                acquire_one("https://example.org/", Path(folder)/"x", FAKE)
