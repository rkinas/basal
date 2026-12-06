"""The commit hook runs with only the Python standard library."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HOOK = Path(__file__).resolve().parents[1] / "scripts" / "check_jsonl.py"


class CheckJsonlTest(unittest.TestCase):
    def test_cli_checks_multiple_files_without_rewriting(self):
        with tempfile.TemporaryDirectory() as directory:
            good = Path(directory) / "good.jsonl"
            bad = Path(directory) / "bad.jsonl"
            good.write_text('{"state": "Zażółć"}\n\n{"questions": {}}\n', encoding="utf-8")
            bad.write_text('{}\n{"broken":\n', encoding="utf-8")
            before = {path: path.read_bytes() for path in (good, bad)}
            valid = subprocess.run([sys.executable, str(HOOK), str(good)], capture_output=True, text=True)
            self.assertEqual(valid.returncode, 0, valid.stdout + valid.stderr)
            invalid = subprocess.run(
                [sys.executable, str(HOOK), str(bad), str(good)], capture_output=True, text=True,
            )
            self.assertEqual(invalid.returncode, 1)
            self.assertIn(f"{bad}:2:", invalid.stdout)
            self.assertEqual(before, {path: path.read_bytes() for path in before})

    def test_non_standard_constants_are_invalid(self):
        with tempfile.TemporaryDirectory() as directory:
            for constant in ("NaN", "Infinity", "-Infinity"):
                path = Path(directory) / f"{constant}.jsonl"
                path.write_text(f'{{"gold": {constant}}}\n', encoding="utf-8")
                result = subprocess.run([sys.executable, str(HOOK), str(path)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 1, constant)
                self.assertIn(f"{path}:1: {constant} is not valid JSON", result.stdout)

    def test_a_byte_order_mark_is_read_as_basal_run_reads_it(self):
        """A UTF-8 file with a byte order mark, or a UTF-16 one, failed on line 1 though basal-run reads both."""
        with tempfile.TemporaryDirectory() as directory:
            for name, raw in (("bom.jsonl", '{"state": "Zażółć"}\n'.encode("utf-8-sig")),
                              ("utf16.jsonl", '{"state": "Zażółć"}\n{"questions": {}}\n'.encode("utf-16"))):
                path = Path(directory) / name
                path.write_bytes(raw)
                result = subprocess.run([sys.executable, str(HOOK), str(path)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, name + ": " + result.stdout + result.stderr)
            bad = Path(directory) / "bad16.jsonl"
            bad.write_bytes('{}\n{"broken":\n'.encode("utf-16"))
            result = subprocess.run([sys.executable, str(HOOK), str(bad)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn(f"{bad}:2:", result.stdout)


if __name__ == "__main__":
    unittest.main()
