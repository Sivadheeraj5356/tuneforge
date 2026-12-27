"""Small, opt-in Fireworks SFT experiment. Only generated examples enter training."""
import argparse
import json
import os
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

PROJECT = "tuneforge"


def row(prompt, answer):
    return {"messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": answer}]}


def examples(heldout):
    """Hold out entire SQLite schemas, including all prompts about those tables."""
    import sqlite3

    tables = ["tickets", "parcels"] if heldout else [
        "orders", "invoices", "shipments", "accounts", "listings", "jobs", "products", "returns"]
    rows = []
    db = sqlite3.connect(":memory:")
    try:
        for table in tables:
            schema = f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, amount INTEGER, region TEXT)"
            db.execute(schema)
            db.executemany(f"INSERT INTO {table} VALUES (?, ?, ?)",
                           [(1, 3, "east"), (2, 9, "west"), (3, 7, "east")])
            for region in ("east", "west"):
                for request, expr, expected in [
                    ("number of rows", "COUNT(*)", (2, 1)), ("total amount", "SUM(amount)", (10, 9)),
                    ("smallest amount", "MIN(amount)", (3, 9)), ("largest amount", "MAX(amount)", (7, 9))
                ]:
                    sql = f"SELECT {expr} FROM {table} WHERE region = '{region}';"
                    if db.execute(sql).fetchone()[0] != expected[int(region == "west")]:
                        raise ValueError("Incorrect SQL label")
                    rows.append(row(f"{schema}; Return only SQLite for the {request} in {region}.", sql))
    finally:
        db.close()
    return rows


def windows_compat():
    if os.name == "nt":
        # The pinned cookbook uses Unix getrusage for peak memory telemetry.
        import sys
        import psutil

        def usage(_who):
            return SimpleNamespace(ru_maxrss=psutil.Process().memory_info().peak_wset // 1024)

        temporary = "resource" not in sys.modules
        try:
            sys.modules.setdefault("resource", SimpleNamespace(RUSAGE_SELF=0, getrusage=usage))
            import training.utils.memlog  # noqa: F401
        finally:
            if temporary:
                sys.modules.pop("resource", None)


def main():
    os.environ["FIREWORKS_TRAINING_TIER"] = "free"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for this experiment")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Validate cookbook setup offline")
    mode.add_argument("--train-free", action="store_true", help="Only after confirming zero pricing")
    args = parser.parse_args()
    if args.train_free:
        if datetime.now(timezone.utc).date().isoformat() >= "2027-01-07":
            parser.error("Promotion window closed or too near cutoff")
        if not os.getenv("FIREWORKS_API_KEY"):
            parser.error("Missing FIREWORKS_API_KEY")

    train, test = examples(False), examples(True)
    prompts = {r["messages"][0]["content"] for r in train + test}
    if len(prompts) != len(train) + len(test) or len(train) != 64 or len(test) != 16:
        raise ValueError("Unexpected sizes or repeated prompts")
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output / "train.jsonl"
    for path, rows in [(source, train), (args.output / "heldout.jsonl", test)]:
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(PROJECT, len(train), "train,", len(test), "held out")
    if not (args.check or args.train_free):
        return
    os.environ["WANDB_MODE"] = "disabled"
    if version("fireworks-ai") != "1.2.49":
        parser.error("Install the pinned SDK")
    windows_compat()
    from training.examples.skill_to_weights import common, train as recipe

    if common.BASE_MODEL != "accounts/fireworks/models/glm-5p3-flash" or common.BATCH_SIZE != 4:
        parser.error("Unexpected training recipe")
    args.steps = 16
    args.max_examples = args.learning_rate = None
    args.output_model_id = PROJECT + "-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    harness = SimpleNamespace(run_dir=args.output, sft_train_path=source)
    runtime = None if args.check else common.SkillRuntime()
    try:
        result = recipe.run_sft(harness, args, runtime)
        (args.output / "result.json").write_text(json.dumps(result, default=str), encoding="utf-8")
    finally:
        if runtime is not None:
            runtime.close()


if __name__ == "__main__":
    main()
