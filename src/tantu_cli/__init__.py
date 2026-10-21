"""tantu_cli — CLI front-end for the tantu memory system.

Uses typer for a typed, zero-boomline console interface.  The CLI
package imports from tantu_core (not the reverse).
"""

from __future__ import annotations

import typer

from tantu_core import __version__ as __version__

app: typer.Typer = typer.Typer(
    name="tantu",
    help="Local-first AI memory system",
    add_completion=False,
)


@app.command()
def version() -> None:
    """Print the tantu version and exit."""
    typer.echo(f"tantu {__version__}")


@app.command()
def mem(
    name: str = typer.Argument(..., help="Name of the memory to create"),
    description: str | None = typer.Option(
        None, "--desc", "-d", help="Optional description"
    ),
) -> None:
    """Create a new memory entry."""
    typer.echo(f"[stub] creating memory: {name}")
    if description:
        typer.echo(f"  description: {description}")
    typer.echo("  (not yet implemented)")


def run(argv: list[str] | None = None) -> int:
    """Entry-point helper that returns a system exit code."""
    try:
        app(argv)
    except KeyboardInterrupt:
        return 130
    return 0


# Allow `python -m tantu_cli` usage.
if __name__ == "__main__":
    raise SystemExit(run())
