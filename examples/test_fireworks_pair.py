"""Offline tests for the paired experiment. No remote model is invoked."""
import json
from pathlib import Path
import random
import tempfile
import unittest

import fireworks_pair as pair


class PairedTests(unittest.TestCase):
    def test_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            for final in (False, True):
                for augmented in (False, True):
                    root = Path(tmp) / f"{final}-{augmented}"
                    path, train, held = pair.prepare(root, final, augmented)
                    rows = pair.load(path)
                    random.Random(0).shuffle(rows)
                    self.assertEqual(rows, held + train)
                    self.assertEqual(len(held), 32)
                    self.assertEqual(len(train), 96 if augmented else 64)
                    for item in held:
                        prompt, gold = [x["content"] for x in item["messages"]]
                        self.assertTrue(pair.correct(prompt, gold, gold))
                        self.assertFalse(pair.correct(prompt, gold, "SELECT 1;"))
                        self.assertFalse(pair.correct(prompt, gold, "DROP TABLE orders"))

    def test_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = pair.challenge("dev")
            def write(name, items):
                (root / name).write_text("".join(json.dumps(x) + "\n" for x in items))
            write("holdout.jsonl", rows)
            for label, count in (("base", 4), ("tuned", 7)):
                items = []
                for i, r in enumerate(rows):
                    gold = r["messages"][-1]["content"]
                    items.append(dict(gold=gold, index=i, answer_text=gold, truncated=i >= count))
                write(f"predictions_{label}.jsonl", items)
            self.assertEqual(pair.score(root)["wins"], 3)
            write("predictions_base.jsonl", items[:-1])
            with self.assertRaises(ValueError):
                pair.score(root)


if __name__ == "__main__":
    unittest.main()
