import argparse
import json
import logging
from pathlib import Path

from .data import scan, synthetic


def main():
    parser = argparse.ArgumentParser(prog="mind")
    parser.add_argument("action", choices=["demo", "prepare", "run", "suite"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--suite", type=Path)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Label user-specified inputs as synthetic in reports",
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.out / "run.log", encoding="utf8"),
        ],
    )
    demo = args.action == "demo"
    if demo:
        if args.root:
            parser.error("demo generates its own files")
        args.root = args.out / "synthetic"
        if not args.root.exists():
            synthetic(args.root)
    if not args.root:
        parser.error("provide --root")
    if args.action == "prepare":
        print(json.dumps(scan(args.root, args.out), indent=2))
        return
    from .pipeline import run

    default = "configs/demo.json" if demo else "configs/large.json"
    c = json.loads((args.config or Path(default)).read_text(encoding="utf-8-sig"))
    runs = {"": {}}
    if args.action == "suite":
        if not args.suite:
            parser.error("provide --suite")
        runs = json.loads(args.suite.read_text(encoding="utf-8-sig"))
        if not args.prepared:
            args.prepared = args.out / "prepared"
            scan(args.root, args.prepared)
    summary = {}
    for name, overrides in runs.items():
        if name and (Path(name).name != name or name in (".", "..")):
            parser.error("invalid suite name")
        cfg = {**c, **overrides}
        if (
            name
            and "grid" not in overrides
            and any(k in overrides for k in ("beam", "cap", "fresh"))
        ):
            cfg["grid"] = [{}]
        r = run(
            args.root,
            args.out / name,
            cfg,
            args.prepared,
            demo or args.synthetic,
            args.out / "vectors.db",
        )
        if name:
            summary[name] = dict(
                gain=r["gain"],
                seed=cfg["seed"],
                version=r["version"],
                stages={k: v["gain"] for k, v in r["stages"].items()},
            )
            from .utils import dump

            dump(args.out / "summary.json", summary)
        print(args.out / name / "report.json", r["counts"], "delta", r["gain"])


if __name__ == "__main__":
    main()
