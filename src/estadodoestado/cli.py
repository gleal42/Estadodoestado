"""Command line: `estadodoestado worker` and `estadodoestado summarise <session>`.

Feature: PLN-001
Feature: PLN-002
"""

import argparse
import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

import httpx
from temporalio.client import Client
from temporalio.common import WorkflowIDConflictPolicy
from temporalio.contrib.pydantic import pydantic_data_converter

from estadodoestado import tracing
from estadodoestado.activities import Activities
from estadodoestado.models import SessionRef
from estadodoestado.store import Store
from estadodoestado.worker import workers
from estadodoestado.workflow import TASK_QUEUE, PlenarySummaryWorkflow


async def connect() -> Client:
    address = os.environ.get("TEMPORAL_ADDRESS", "localhost:7233")
    return await Client.connect(address, data_converter=pydantic_data_converter)


async def run_worker() -> None:
    tracing.start("plenary-summary")
    client = await connect()
    with ThreadPoolExecutor(max_workers=5) as pool, httpx.Client(timeout=30) as http:
        print("Worker running. Stop it with Ctrl+C; unfinished work resumes next time.")
        await asyncio.gather(*(w.run() for w in workers(client, Activities(Store(), http), pool)))


async def start(ref: SessionRef, summarise: bool) -> None:
    client = await connect()
    handle = await client.start_workflow(
        PlenarySummaryWorkflow.run,
        args=[ref, summarise],
        id=f"plenary-{ref.key}",
        task_queue=TASK_QUEUE,
        # Asking twice for a session that is still running joins the running one.
        id_conflict_policy=WorkflowIDConflictPolicy.USE_EXISTING,
    )
    print(f"Started {handle.id}. Progress: http://localhost:8233")
    print(await handle.result() or "Downloaded and split.")


def main() -> None:
    parser = argparse.ArgumentParser(prog="estadodoestado")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("worker", help="run the workflow and its steps")
    for name, text in (
        ("download", "download a session and split it by speaker"),
        ("summarise", "download a session, then summarise it"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("session", type=SessionRef.parse, help="17/02/021/2026-11-24, or link")
    args = parser.parse_args()
    if args.command == "worker":
        try:
            asyncio.run(run_worker())
        except KeyboardInterrupt:
            pass
    else:
        asyncio.run(start(args.session, summarise=args.command == "summarise"))
