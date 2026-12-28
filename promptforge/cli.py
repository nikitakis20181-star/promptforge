"""Command line: create API keys, or run an optimisation without the server."""

import argparse
import asyncio
import json
import sys

from .config import PLANS, Settings
from .db import Database
from .engine import Optimizer
from .llm import LLMError, make_llm
from .schemas import OptimizeRequest


async def optimize(settings: Settings, path: str) -> None:
    with open(path, encoding="utf-8") as fh:
        request = OptimizeRequest.model_validate(json.load(fh))
    llm = make_llm(settings)
    try:
        result = await Optimizer(
            llm, request, settings.concurrency,
            lambda stage, calls: print(f"{stage}: {calls} calls", file=sys.stderr)).run()
    finally:
        await llm.close()
    if settings.provider == "mock":
        print("DEMO MODE: scores are simulated.", file=sys.stderr)
    print(result.model_dump_json(indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="promptforge")
    sub = parser.add_subparsers(dest="command", required=True)
    key = sub.add_parser("create-key", help="create an active account and print its API key")
    key.add_argument("--email", required=True)
    key.add_argument("--plan", choices=PLANS, default="freelancer")
    run = sub.add_parser("optimize", help="optimise a task described in a JSON file")
    run.add_argument("file")
    args = parser.parse_args()
    settings = Settings()
    try:
        if args.command == "create-key":
            print(Database(settings.db_path).create_account(args.email, args.plan, True)[1])
        else:
            asyncio.run(optimize(settings, args.file))
    except (OSError, ValueError, LLMError) as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
