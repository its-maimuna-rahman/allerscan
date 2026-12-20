#!/usr/bin/env python3
"""
CLI for inspecting, verifying, and rendering the AllerScan SQLite reporting store.

Usage:
    python tools/report_cli.py init
    python tools/report_cli.py list [--type TYPE] [--limit N]
    python tools/report_cli.py show RUN_ID [--json]
    python tools/report_cli.py latest --type TYPE [--json]
    python tools/report_cli.py render --type TYPE [--run-id ID] [--out PATH]
    python tools/report_cli.py render --run-id ID [--out PATH]
    python tools/report_cli.py check
    python tools/report_cli.py export-json --run-id ID --out PATH
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from reporting import (  # noqa: E402
    check_db,
    get_latest_run,
    init_db,
    list_runs,
    load_run_bundle,
    render_report,
)


def _print_bundle_human(bundle: dict) -> None:
    r = bundle["run"]
    print(f"Run ID:            {r['run_id']}")
    print(f"Run UUID:          {r['run_uuid']}")
    print(f"Report Type:       {r['report_type']}")
    print(f"Generator:         {r['generator']}")
    print(f"Generated At:      {r['generated_at']}")
    print(f"Recorded At:       {r['recorded_at']}")
    print(f"Status:            {r['status']}")
    print(f"Parent Run ID:     {r['parent_run_id']}")
    print(f"Git Commit:        {r['git_commit']} (dirty={r['git_dirty']})")
    print(f"Source Fingerprint:{r['source_fingerprint']}")
    print(f"Metadata:          {json.dumps(r['metadata'], ensure_ascii=False)}")
    print(f"Metrics rows:      {len(bundle['metrics'])}")
    print(f"Checks rows:       {len(bundle['checks'])}")
    print(f"Artifacts rows:    {len(bundle['artifacts'])}")
    for k, v in bundle.items():
        if k in ("run", "metrics", "checks", "artifacts"):
            continue
        if isinstance(v, list):
            print(f"{k}: {len(v)} rows")
        elif isinstance(v, dict):
            print(f"{k}: present")


def cmd_init(_args: argparse.Namespace) -> int:
    path = init_db()
    print(f"Reporting database initialized: {path}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    runs = list_runs(report_type=args.type, limit=args.limit)
    if not runs:
        print("No report runs found.")
        return 0
    print(f"{'ID':>4}  {'TYPE':<30}  {'GENERATED_AT':<20}  {'STATUS':<7}  {'GENERATOR':<34}  UUID")
    print("-" * 130)
    for r in runs:
        print(
            f"{r['run_id']:>4}  {r['report_type']:<30}  {r['generated_at']:<20}  "
            f"{r['status']:<7}  {r['generator']:<34}  {r['run_uuid']}"
        )
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    try:
        bundle = load_run_bundle(args.run_id)
    except LookupError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(bundle, indent=2, ensure_ascii=False))
    else:
        _print_bundle_human(bundle)
    return 0


def cmd_latest(args: argparse.Namespace) -> int:
    latest = get_latest_run(args.type)
    if latest is None:
        print(f"Error: No successful run found for report_type={args.type!r}", file=sys.stderr)
        return 1
    bundle = load_run_bundle(int(latest["run_id"]))
    if args.json:
        print(json.dumps(bundle, indent=2, ensure_ascii=False))
    else:
        _print_bundle_human(bundle)
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    if not args.type and args.run_id is None:
        print("Error: Provide --type TYPE and/or --run-id ID.", file=sys.stderr)
        return 2
    try:
        md = render_report(report_type=args.type, run_id=args.run_id)
    except (LookupError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"Rendered report written to {out_path}")
    else:
        sys.stdout.write(md)
    return 0


def cmd_check(_args: argparse.Namespace) -> int:
    res = check_db()
    print(f"Database:       {res['db_path']}")
    print(f"Schema version: {res['schema_version']}")
    print(f"Journal mode:   {res['journal_mode']}")
    print(f"Foreign keys:   {res['foreign_keys_enabled']}")
    print(f"Busy timeout:   {res['busy_timeout_ms']} ms")
    print(f"Integrity:      {', '.join(res['integrity_check'])}")
    print(f"FK violations:  {len(res['foreign_key_violations'])}")
    print(f"Pending migr.:  {res['pending_migrations'] or 'none'}")
    if not res["ok"]:
        print("CHECK FAILED", file=sys.stderr)
        return 1
    print("CHECK OK")
    return 0


def cmd_export_json(args: argparse.Namespace) -> int:
    try:
        bundle = load_run_bundle(args.run_id)
    except LookupError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exported run {args.run_id} JSON to {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="AllerScan SQLite reporting store CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create or migrate the reporting SQLite DB")
    p_init.set_defaults(func=cmd_init)

    p_list = sub.add_parser("list", help="List report runs newest-first")
    p_list.add_argument("--type", default=None, help="Filter by report_type")
    p_list.add_argument("--limit", type=int, default=50, help="Max rows to display")
    p_list.set_defaults(func=cmd_list)

    p_show = sub.add_parser("show", help="Show a report run by numeric run_id")
    p_show.add_argument("run_id", type=int)
    p_show.add_argument("--json", action="store_true")
    p_show.set_defaults(func=cmd_show)

    p_latest = sub.add_parser("latest", help="Show the latest successful run for a report_type")
    p_latest.add_argument("--type", required=True)
    p_latest.add_argument("--json", action="store_true")
    p_latest.set_defaults(func=cmd_latest)

    p_render = sub.add_parser("render", help="Render a report as Markdown from SQLite")
    p_render.add_argument("--type", default=None)
    p_render.add_argument("--run-id", type=int, default=None)
    p_render.add_argument("--out", default=None)
    p_render.set_defaults(func=cmd_render)

    p_check = sub.add_parser("check", help="Run integrity, foreign key, and migration checks")
    p_check.set_defaults(func=cmd_check)

    p_exp = sub.add_parser("export-json", help="Export a report run bundle to JSON")
    p_exp.add_argument("--run-id", type=int, required=True)
    p_exp.add_argument("--out", required=True)
    p_exp.set_defaults(func=cmd_export_json)
    return ap


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
