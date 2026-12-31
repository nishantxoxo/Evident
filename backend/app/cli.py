import argparse
import asyncio

from app.db.session import engine
from app.services.embeddings.backfill import backfill_pending_embeddings


async def _backfill(batch_size: int, max_chunks: int | None) -> int:
    try:
        return await backfill_pending_embeddings(batch_size, max_chunks)
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(prog="evident")
    commands = parser.add_subparsers(dest="command", required=True)
    backfill = commands.add_parser(
        "backfill-embeddings",
        help="enqueue missing, pending, and failed active-model embeddings",
    )
    backfill.add_argument("--batch-size", type=int, default=250)
    backfill.add_argument("--max-chunks", type=int)
    arguments = parser.parse_args()

    if arguments.command == "backfill-embeddings":
        count = asyncio.run(_backfill(arguments.batch_size, arguments.max_chunks))
        print(f"Enqueued embedding work for {count} chunks.")


if __name__ == "__main__":
    main()
