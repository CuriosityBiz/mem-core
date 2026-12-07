"""tantu_cli — CLI front-end for the tantu memory system.

Uses typer for a typed, zero-boomline console interface.  The CLI
package imports from tantu_core (not the reverse).
"""

from __future__ import annotations

from tantu_cli.cli import app as app
from tantu_cli.connectors.commands import app as connectors_app
from tantu_core import __version__ as __version__

app.add_typer(connectors_app, name="connectors")
