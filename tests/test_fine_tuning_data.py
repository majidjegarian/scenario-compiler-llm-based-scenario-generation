import json
import tempfile
import unittest
from pathlib import Path

from fine_tuning.build_dataset import build_rows, missing_files, write
from fine_tuning.pytorch.dataset import IGNORE_INDEX, encode_example


class CharTokenizer:
    """One token per character; enough to check sequence layout and masking."""

    bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

    def __call__(self, text, add_special_tokens=True):
        ids = [ord(c) for c in text]
        return {"input_ids": ([self.bos_token_id] if add_special_tokens else []) + ids}


def make_triples(root, names):
    for folder in ("description", "xosc", "xodr"):
        (root / folder).mkdir()
    for name in names:
        (root / "description" / f"{name}.txt").write_text(f"{name} description")
        (root / "xosc" / f"{name}.xosc").write_text("<OpenSCENARIO/>")
        (root / "xodr" / f"{name}.xodr").write_text("<OpenDRIVE/>")


class BuildDatasetTest(unittest.TestCase):
    def test_rows_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_triples(root, ["cut_in", "braking"])
            self.assertEqual(missing_files(root), [])
            rows = build_rows(root, "xodr")
            self.assertEqual([r["input"] for r in rows], ["braking description", "cut_in description"])
            self.assertEqual(rows[0]["output"], "<OpenDRIVE/>")
            self.assertIn("(.xodr)", rows[0]["instruction"])
            write(rows, root / "xodr_dataset", ["json", "csv"])
            self.assertEqual(json.loads((root / "xodr_dataset.json").read_text()), rows)
            self.assertTrue((root / "xodr_dataset.csv").read_text().startswith('"instruction","input","output"'))

    def test_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_triples(root, ["cut_in"])
            (root / "xodr" / "cut_in.xodr").unlink()
            self.assertEqual(len(missing_files(root)), 1)


class EncodeExampleTest(unittest.TestCase):
    row = {"instruction": "make xosc", "input": "ego brakes", "output": "<X/>"}

    def test_loss_only_on_target(self):
        encoded = encode_example(CharTokenizer(), self.row, max_length=600)
        labels, ids = encoded["labels"], encoded["input_ids"]
        target = [ord(c) for c in "<X/>"] + [CharTokenizer.eos_token_id]
        self.assertEqual([t for t in labels if t != IGNORE_INDEX], target)
        start = labels.index(target[0])
        self.assertEqual(ids[start : start + len(target)], target)
        self.assertEqual(len(ids), 600)
        self.assertEqual(sum(encoded["attention_mask"]), start + len(target))

    def test_long_prompt_leaves_room_for_target(self):
        row = dict(self.row, input="x" * 1000)
        encoded = encode_example(CharTokenizer(), row, max_length=256)
        self.assertEqual(len(encoded["input_ids"]), 256)
        self.assertIn(ord("<"), [t for t in encoded["labels"] if t != IGNORE_INDEX])


if __name__ == "__main__":
    unittest.main()
