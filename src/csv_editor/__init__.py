"""High-Performance CSV Editor package."""

from __future__ import annotations

from csv_editor.engine._polars_bootstrap import bootstrap_polars_ooc_env

# Configure Polars 2.2+ OOC spill directory & memory budget BEFORE the first `import polars`.
bootstrap_polars_ooc_env()

__version__ = "0.1.0b1"
