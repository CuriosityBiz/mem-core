"""mem_cli — CLI front-end for the mem-core memory system.

Uses typer for a typed, zero-boomline console interface.  The CLI
package imports from mem_core (not the reverse).
"""

from __future__ import annotations

from mem_cli.cli import app as app
from mem_core import __version__ as __version__
