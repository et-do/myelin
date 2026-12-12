"""How a command of the ``myelin`` program is declared.

A command is a function that takes the parsed arguments and the engine.  Its
name, its arguments and its line in ``myelin --help`` stand above it::

    commands = Commands()


    @commands.add(
        "backup",
        arg("dest", help="Folder to create; must not exist or be empty"),
        help="Copy the data directory to a new folder",
    )
    def cmd_backup(args: argparse.Namespace, engine: MemoryEngine) -> None: ...

``arg`` takes what ``ArgumentParser.add_argument`` takes.  The commands of a
module belong to the program once ``myelin/cli/__init__.py`` lists the module.

An argument that names a file or a folder gets one of the types below
(``arg("input", type=existing_file, ...)``).  What a type refuses is printed as
``myelin <command>: error: argument <name>: <what is wrong>`` and the program
exits with 2 before the command runs.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..engine import MemoryEngine

Run = Callable[[argparse.Namespace, MemoryEngine], None]


@dataclass(frozen=True)
class Argument:
    """One call of ``ArgumentParser.add_argument``, made when the parser is built."""

    names: tuple[str, ...]
    options: dict[str, Any]


def arg(*names: str, **options: Any) -> Argument:
    return Argument(names, options)


# The same in every command that has it.
JSON = arg(
    "--json", action="store_true", help="Output raw JSON instead of formatted text"
)


def existing_path(text: str) -> str:
    """A file or a folder the command reads."""
    if not Path(text).exists():
        raise argparse.ArgumentTypeError(f"{text} does not exist")
    return text


def existing_file(text: str) -> str:
    if not Path(existing_path(text)).is_file():
        raise argparse.ArgumentTypeError(f"{text} is not a file")
    return text


def existing_folder(text: str) -> str:
    if not Path(existing_path(text)).is_dir():
        raise argparse.ArgumentTypeError(f"{text} is not a folder")
    return text


def folder_to_write(text: str) -> str:
    """A folder the command writes into; it is created when it is not there."""
    if Path(text).exists() and not Path(text).is_dir():
        raise argparse.ArgumentTypeError(f"{text} is not a folder")
    return text


def file_to_write(text: str) -> str:
    """A file the command writes, or ``-`` for the terminal."""
    path = Path(text)
    if text == "-":
        return text
    if path.is_dir():
        raise argparse.ArgumentTypeError(f"{text} is a folder")
    if not path.parent.is_dir():
        raise argparse.ArgumentTypeError(f"the folder {path.parent} does not exist")
    return text


@dataclass(frozen=True)
class Command:
    name: str
    help: str
    arguments: tuple[Argument, ...]
    run: Run


class Commands:
    """The commands one module defines, in the order it defines them."""

    def __init__(self) -> None:
        self._commands: list[Command] = []

    def add(self, name: str, *arguments: Argument, help: str) -> Callable[[Run], Run]:
        def register(run: Run) -> Run:
            self._commands.append(Command(name, help, arguments, run))
            return run

        return register

    def __iter__(self) -> Iterator[Command]:
        return iter(self._commands)
