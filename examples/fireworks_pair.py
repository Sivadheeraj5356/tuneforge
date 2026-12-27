"""Paired GLM-5.3-Flash evaluation using Fireworks' free in-session sampler."""
import argparse
import json
import os
import random
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from fireworks_sft import PROJECT, examples, row, windows_compat


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def prepare(root, final, augmented):
    train = examples(False)
    if augmented:
        train += challenge("augment")
    dev, test = challenge("dev"), challenge("final")
    prompts = [r["messages"][0]["content"] for r in train + dev + test + examples(True)]
    if len(prompts) != len(set(prompts)):
        raise ValueError("Overlapping examples")
    held = test if final else dev
    # Invert the pinned starter's shuffle so complete families stay together.
    ordered = held + train
    indices = list(range(len(ordered)))
    random.Random(0).shuffle(indices)
    rows = [None] * len(indices)
    for index, item in zip(indices, ordered):
        rows[index] = item
    root.mkdir(parents=True, exist_ok=False)
    path = root / "input.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path, train, held


def score(root):
    held = load(root / "holdout.jsonl")
    results = {}
    for label in ("base", "tuned"):
        preds = load(root / f"predictions_{label}.jsonl")
        if not held or len(preds) != len(held):
            raise ValueError("Incomplete run")
        hits = []
        for i, (example, pred) in enumerate(zip(held, preds)):
            prompt, gold = [m["content"] for m in example["messages"]]
            if pred["index"] != i or pred["gold"] != gold:
                raise ValueError("Mismatched predictions")
            hits.append(not pred["truncated"] and correct(prompt, gold, pred["answer_text"]))
        results[label] = hits
    b, t = results["base"], results["tuned"]
    report = dict(n=len(b), base=sum(b), tuned=sum(t), delta_pp=100*(sum(t)-sum(b))/len(b),
                  wins=sum(y and not x for x,y in zip(b,t)), losses=sum(x and not y for x,y in zip(b,t)))
    (root / "paired.json").write_text(json.dumps(report, indent=2))
    print(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--augmented", action="store_true")
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    os.environ["FIREWORKS_TRAINING_TIER"] = "free"
    os.environ["WANDB_MODE"] = "disabled"
    if args.launch and (not os.getenv("FIREWORKS_API_KEY") or
                        datetime.now(timezone.utc).date().isoformat() >= "2027-01-07"):
        parser.error("Missing credentials or outside approved training window")
    if version("fireworks-ai") != "1.2.49" or version("fireworks-training-cookbook") != "2026.12.18.1":
        parser.error("Use pinned SDK and cookbook")
    windows_compat()
    from training.examples.sft import muse_glimmer_starter as starter

    path, train, held = prepare(args.root, args.final, args.augmented)
    cfg = starter.parse_args(["launch", "--model", "glm-5p3-flash", "--file", str(path),
        "--seed", "0", "--run-id", PROJECT + datetime.now(timezone.utc).strftime("-%Y%m%d%H%M%S"),
        "--log-path", str(args.root), "--n-eval", str(len(held)), "--n-train", str(len(train)),
        "--lora-rank", "16", "--batch-size", "4", "--max-eval-tokens", "2048"])
    if not starter.free_tier_requested(cfg.model) or cfg.allow_paid:
        raise RuntimeError("Free tier required")
    cfg.no_promote = not args.final
    if starter.cmd_prepare(cfg):
        raise ValueError("Rendered prompt does not fit")
    if load(args.root / "train.jsonl") != train or load(args.root / "holdout.jsonl") != held:
        raise ValueError("Unexpected split from cookbook")
    if args.launch:
        if starter.cmd_launch_serverless(cfg):
            raise RuntimeError("Training failed")
        score(args.root)


import re
import sqlite3


def challenge(split):
    tables = {"augment": ["trips", "purchases", "auctions", "stores"],
              "dev": ["visits", "events", "members", "loans"],
              "final": ["routes", "depots", "agents", "vendors"]}[split]
    rows = []
    for table in tables:
        for zone in ["red", "blue"]:
            for op, word in [("COUNT(*)", "row count"), ("SUM(units)", "total units"),
                             ("MIN(units)", "minimum units"), ("MAX(units)", "maximum units")]:
                schema = f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, units INTEGER, zone TEXT); "
                req = (f"For zone '{zone}', find the {word}. Output SQLite only." if split == "final"
                       else f"Return only SQLite for the {word} in zone '{zone}'.")
                rows.append(row(schema + req, f"SELECT {op} FROM {table} WHERE zone = '{zone}';"))
    return rows


def correct(prompt, gold, output):
    # One read-only aggregate against multiple independent in-memory fixtures.
    schema = prompt.split(";")[0]
    table = schema.split()[2]
    if not re.fullmatch("[a-z]+", table) or not output.strip().upper().startswith("SELECT "):
        return False
    for seed in range(6):
        db = sqlite3.connect(":memory:")
        try:
            db.execute(schema)
            data = [(i, None if i == 2 else i*seed-3, "red" if i % 3 else "blue")
                    for i in range(seed*3)]
            db.executemany(f"INSERT INTO {table} VALUES (?, ?, ?)", data)
            expected = db.execute(gold).fetchall()
            db.execute("PRAGMA query_only=ON")
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 4096)
            allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ}
            def authorize(action, a, b, *unused):
                ok = action in allowed or (action == sqlite3.SQLITE_FUNCTION and b in
                                            ("count", "sum", "min", "max"))
                return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY
            db.set_authorizer(authorize)
            db.set_progress_handler(lambda: 1, 10000)
            if db.execute(output).fetchmany(2) != expected:
                return False
        except (sqlite3.Error, ValueError):
            return False
        finally:
            db.close()
    return True


if __name__ == "__main__":
    main()
