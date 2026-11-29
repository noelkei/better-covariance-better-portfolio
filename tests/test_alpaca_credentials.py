"""Credential transport fixtures use obviously synthetic values and no network."""

import os
from pathlib import Path
import stat
import tempfile
import unittest

from scripts.alpaca_credentials import load_credentials, save_credentials, validate_credentials

FAKE = {"api_key_id": "PK" + "0" * 24, "secret_key": "synthetic_test_only_" * 2}


class AlpacaCredentialsTests(unittest.TestCase):
    def test_private_exclusive_storage_and_unsafe_read_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "private" / "keys.json"
            save_credentials(path, FAKE)
            self.assertEqual(load_credentials(path), FAKE)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
            with self.assertRaises(FileExistsError):
                save_credentials(path, FAKE)
            os.chmod(path, 0o644)
            with self.assertRaisesRegex(ValueError, "private"):
                load_credentials(path)

    def test_live_keys_header_injection_and_missing_secret_rejected(self):
        for values in ({**FAKE, "api_key_id": "AK" + "0" * 24},
                       {**FAKE, "secret_key": "invalid\r\nHeader: x"},
                       {"api_key_id": FAKE["api_key_id"]}):
            with self.subTest(fields=list(values)), self.assertRaises(ValueError):
                validate_credentials(values)

    def test_symlink_destination_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "keys.json"
            path.symlink_to(Path(folder) / "elsewhere.json")
            with self.assertRaises(ValueError):
                save_credentials(path, FAKE)
