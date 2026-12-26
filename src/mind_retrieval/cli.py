import argparse, json, logging
from pathlib import Path
from .data import synthetic, scan


def main():
    parser = argparse.ArgumentParser(prog="mind")
    parser.add_argument("action", choices=["demo", "prepare", "run", "suite"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--suite", type=Path)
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
    c = json.loads((args.config or Path(default)).read_text())
    runs = {"": {}}
    if args.action == "suite":
        if not args.suite:
            parser.error("provide --suite")
        runs = json.loads(args.suite.read_text())
        if not args.prepared:
            args.prepared = args.out / "prepared"
            scan(args.root, args.prepared)
    for name, overrides in runs.items():
        cfg = {**c, **overrides}
        if (
            name
            and "grid" not in overrides
            and any(k in overrides for k in ("beam", "cap", "fresh"))
        ):
            cfg["grid"] = [{}]
        r = run(args.root, args.out / name, cfg, args.prepared, demo, args.out / "vectors.db")
        print(args.out / name / "report.json", r["counts"], "delta", r["gain"])


if __name__ == "__main__":
    main()
