"""Application entrypoint for the High-Performance CSV Editor (GUI & Headless CLI).

IMPORTANT:
Do NOT import `PySide6` or `csv_editor.ui` at module top-level so that
`csv-editor run <recipe.csvrecipe.json> --input in.csv [--output out.csv]`
runs cleanly on headless Linux servers / AWS instances without a display.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from csv_editor.i18n import (
    DEFAULT_LANGUAGE,
    SETTINGS_APP,
    SETTINGS_LANGUAGE_KEY,
    SETTINGS_ORG,
    set_language,
    t,
)


def _run_headless_cli(cli_args: list[str]) -> int:
    """Execute a saved `.csvrecipe.json` template headless without importing Qt."""
    env_lang = os.environ.get("POLARSGRID_LANG", "").strip()
    if env_lang:
        set_language(env_lang)

    parser = argparse.ArgumentParser(
        prog="csv-editor run",
        description=t("cli.description"),
    )
    parser.add_argument(
        "recipe_path",
        type=Path,
        help=t("cli.help_recipe_path"),
    )
    parser.add_argument(
        "--input",
        "-i",
        dest="input_path",
        type=Path,
        required=True,
        help=t("cli.help_input_path"),
    )
    parser.add_argument(
        "--output",
        "-o",
        dest="output_path",
        type=Path,
        default=None,
        help=t("cli.help_output_path"),
    )
    parser.add_argument(
        "--allow-code",
        action="store_true",
        default=False,
        help=t("cli.help_allow_code"),
    )

    try:
        parsed = parser.parse_args(cli_args)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1

    recipe_path: Path = parsed.recipe_path
    input_path: Path = parsed.input_path
    output_path: Path = (
        parsed.output_path
        if parsed.output_path is not None
        else input_path.with_name(f"{input_path.stem}_processed.csv")
    )

    if not recipe_path.is_file():
        print(t("cli.err_recipe_not_found", path=recipe_path), file=sys.stderr)
        return 1
    if not input_path.is_file():
        print(t("cli.err_input_not_found", path=input_path), file=sys.stderr)
        return 1

    from csv_editor.engine.recipe import Recipe, RecipeRunner

    last_pct = [-1]

    def _on_progress(pct: int, msg: str) -> None:
        if pct != last_pct[0]:
            last_pct[0] = pct
            print(f"[{pct:3d}%] {msg}", file=sys.stderr, flush=True)

    try:
        recipe = Recipe.load(recipe_path)
        if recipe.contains_code_steps() and not parsed.allow_code:
            print(
                t(
                    "cli.err_code_requires_opt_in",
                    path=recipe_path,
                    expressions=recipe.format_code_steps_preview(),
                ),
                file=sys.stderr,
            )
            return 2
        result_path = RecipeRunner.run(
            recipe=recipe,
            input_path=input_path,
            output_path=output_path,
            progress_cb=_on_progress,
            allow_code=bool(parsed.allow_code),
        )
        print(t("cli.done", path=result_path))
        return 0
    except Exception as exc:  # noqa: BLE001
        print(t("cli.err_execution", error=exc), file=sys.stderr)
        return 1


def _extract_initial_file(args: list[str]) -> Path | None:
    """Return the first positional file path argument, ignoring macOS `-psn_*` and CLI flags."""
    for arg in args:
        if not arg or arg.startswith("-psn_") or arg.startswith("-"):
            continue
        return Path(arg)
    return None


def main(argv: list[str] | None = None) -> int:
    """Start headless CLI (`csv-editor run ...`) or the PySide6 desktop GUI."""
    args = sys.argv[1:] if argv is None else list(argv)

    if args and args[0] in ("--version", "-V"):
        from csv_editor import __version__

        print(f"PolarsGrid {__version__}")
        return 0

    if args and args[0] == "run":
        return _run_headless_cli(args[1:])

    # Lazy-import Qt UI only in GUI mode, initializing saved UI language before widgets exist
    from PySide6.QtCore import QSettings

    settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
    saved_lang = str(settings.value(SETTINGS_LANGUAGE_KEY, DEFAULT_LANGUAGE) or DEFAULT_LANGUAGE)
    set_language(saved_lang)

    from csv_editor.ui.main_window import run_app

    initial_file = _extract_initial_file(args)
    return int(run_app(initial_file=initial_file))


if __name__ == "__main__":
    raise SystemExit(main())
