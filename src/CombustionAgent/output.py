"""Output channel between the agent and its user interface.

The agent and its tools never print directly: they call ``emit`` with an ``Output``. The active
sink decides how to show it. The default sink prints to the terminal with rich; the web interface
(scripts/web.py) installs a sink that streams the same outputs into the browser chat.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from .console import console

OutputKind = Literal["message", "panel", "status", "debug"]


@dataclass
class Output:
    """One thing to show the user.

    kind:
        message  the agent's reply (Markdown)
        panel    a tool's display for the user, e.g. mechanism lists (Markdown)
        status   a short progress line, e.g. "Running Run_DRGEP..."
        debug    developer output (plain text), only emitted in debug mode
    """
    kind: OutputKind
    body: str
    title: str = ""
    style: str = "cyan"


Sink = Callable[[Output], None]


def terminal_sink(output: Output) -> None:
    """Print an output to the terminal (the behaviour of the command-line agent)."""
    if output.kind == "status":
        console.print(Text(output.body, style=f"bold {output.style}"))
        return
    # Debug bodies are printed literally, so brackets in prompts are not read as rich markup.
    content = Text(output.body) if output.kind == "debug" else Markdown(output.body)
    console.print(Panel(content, title=output.title or None, border_style=output.style, title_align="left"))


_sink: Sink = terminal_sink


def set_sink(sink: Sink) -> Sink:
    """Install a sink and return the previous one (so it can be restored)."""
    global _sink
    previous, _sink = _sink, sink
    return previous


def emit(output: Output) -> None:
    _sink(output)


def show_message(body: str, title: str = "Agent") -> None:
    emit(Output("message", body, title=title, style="cyan"))


def show_panel(body: str, title: str, style: str = "blue") -> None:
    emit(Output("panel", body, title=title, style=style))


def show_status(body: str, style: str = "cyan") -> None:
    emit(Output("status", body, style=style))


def show_debug(body: str, title: str, style: str = "yellow") -> None:
    emit(Output("debug", body, title=title, style=style))
