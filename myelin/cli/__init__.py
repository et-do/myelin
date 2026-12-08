"""The ``myelin`` program.

``main`` builds the argument parser from the commands that the modules of
this package declare (see :mod:`myelin.cli.command`), makes one engine and
hands it to the command that was asked for.  A command takes everything from
that engine, the data directory included, and reads no settings of its own.

A new command is a function in one of the modules, or in a new module that
is added to ``_MODULES``.  The modules import nothing heavy at module level:
``myelin --help`` and ``myelin status`` should not wait for the ML stack, and
``myelin.integrations`` loads it.
"""

from __future__ import annotations

import argparse
import logging
import sys

from .. import __version__
from ..config import settings
from ..engine import MemoryEngine
from ..errors import DamagedIndexError
from ..log import setup_logging, suppress_noisy_loggers
from . import debug_recall, github, obsidian, operations, stats, transfer

suppress_noisy_loggers()

# `myelin --help` lists the commands in this order.
_MODULES = (operations, stats, transfer, debug_recall, obsidian, github)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="myelin", description="Neuromorphic AI memory"
    )
    parser.add_argument(
        "--version", action="version", version=f"myelin-mcp {__version__}"
    )
    sub = parser.add_subparsers(dest="command")
    commands = {c.name: c for module in _MODULES for c in module.commands}
    for command in commands.values():
        command_parser = sub.add_parser(command.name, help=command.help)
        for argument in command.arguments:
            command_parser.add_argument(*argument.names, **argument.options)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(0)

    setup_logging(level=getattr(logging, settings.log_level))

    # One engine per run.  It opens nothing until a command uses it.
    engine = MemoryEngine(settings)
    try:
        commands[args.command].run(args, engine)
    except DamagedIndexError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
    finally:
        engine.close()
