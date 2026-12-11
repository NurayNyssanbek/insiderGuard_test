"""Command-line interface.

    insiderguard demo-data                 # synthetic CERT-format data in data/raw/demo
    insiderguard build [--force]           # raw logs -> labelled user-day features (Parquet)
    insiderguard evaluate                  # experiment: all detectors, seeds, CIs -> results.json
    insiderguard run [--range 418:521]     # evaluate + export the daily alert queue for the console
    insiderguard serve                     # analyst console on http://127.0.0.1:8000

Global options: --config path/to.yaml, --dataset r5.2|r6.2|demo
"""

from __future__ import annotations

import argparse
import sys

from .config import load_settings


def _range(text: str) -> tuple[int, int]:
    try:
        a, b = (int(x) for x in text.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use FIRST:LAST day indices, e.g. 418:521") from exc
    if a > b:
        raise argparse.ArgumentTypeError("FIRST must not exceed LAST")
    return a, b


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="insiderguard", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML config (default: configs/default.yaml)")
    p.add_argument("--dataset", help="override the dataset: r5.2, r6.2 or demo")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo-data", help="generate synthetic data in the raw CERT format")
    d.add_argument("--users", type=int, default=120)
    d.add_argument("--days", type=int, default=200)
    d.add_argument("--seed", type=int, default=0)

    b = sub.add_parser("build", help="build the labelled user-day feature table")
    b.add_argument("--force", action="store_true", help="rebuild even if cached")

    sub.add_parser("evaluate", help="run the experiment and write results.json")

    r = sub.add_parser("run", help="evaluate and export the daily alert queue for the console")
    r.add_argument("--range", type=_range, dest="day_range", help="day indices FIRST:LAST to export alerts for")

    s = sub.add_parser("serve", help="start the analyst console")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config, dataset=args.dataset)

    if args.command == "demo-data":
        from .data.synthetic import make_demo_data
        settings.dataset = "demo"
        path = make_demo_data(settings.raw_path, n_users=args.users, n_days=args.days, seed=args.seed)
        print(f"synthetic data written to {path}")

    elif args.command == "build":
        from .data.build import build_dataset
        from .data.validate import validate_features
        data = build_dataset(settings, force=args.force)
        validate_features(data)
        print(f"{len(data):,} user-days | {data['user'].nunique()} users | "
              f"{int(data['label'].sum())} malicious ({data['label'].mean():.3%})")

    elif args.command == "evaluate":
        from .evaluation.experiment import format_summary, run_experiment, save_results
        result = run_experiment(settings)
        save_results(result, settings)
        print(format_summary(result, settings.evaluation.k_main))
        print(f"results -> {settings.out_dir / 'results.json'}")

    elif args.command == "run":
        from .evaluation.experiment import format_summary
        from .pipeline import run
        result = run(settings, args.day_range)
        print(format_summary(result, settings.evaluation.k_main))

    elif args.command == "serve":
        import os

        import uvicorn
        os.environ["INSIDERGUARD_DATASET"] = settings.dataset
        if args.config:
            os.environ["INSIDERGUARD_CONFIG"] = args.config
        uvicorn.run("insiderguard.web.app:create_app", factory=True, host=args.host, port=args.port,
                    reload=args.reload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
