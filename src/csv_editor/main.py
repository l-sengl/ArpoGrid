"""Application entrypoint for the High-Performance CSV Editor (GUI & Headless CLI).

IMPORTANT:
Do NOT import `PySide6` or `csv_editor.ui` at module top-level so that
`csv-editor run <recipe.csvrecipe.json> --input in.csv [--output out.csv]`
runs cleanly on headless Linux servers / AWS instances without a display.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path
from typing import Any

from csv_editor.engine._polars_bootstrap import bootstrap_polars_ooc_env
from csv_editor.i18n import (
    DEFAULT_LANGUAGE,
    SETTINGS_APP,
    SETTINGS_LANGUAGE_KEY,
    SETTINGS_ORG,
    set_language,
    t,
)

# Guarantee Polars 2.2+ OOC env vars are initialized before any `import polars`.
bootstrap_polars_ooc_env()


def _paths_refer_to_same_file(path_a: Path, path_b: Path) -> bool:
    """Return True if `path_a` and `path_b` resolve to the same filesystem entry."""
    try:
        if path_a.exists() and path_b.exists() and os.path.samefile(path_a, path_b):
            return True
    except OSError:
        pass
    try:
        res_a = os.path.normcase(str(path_a.resolve()))
        res_b = os.path.normcase(str(path_b.resolve()))
        return res_a == res_b
    except OSError:
        return False


def _run_headless_cli(cli_args: list[str]) -> int:
    """Execute a saved `.csvrecipe.json` template headless without importing Qt."""
    env_lang = os.environ.get("ARPOGRID_LANG", "").strip()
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

    from csv_editor.engine.file_lock import DocumentLockManager
    from csv_editor.engine.importers import is_non_csv_source
    from csv_editor.engine.recipe import Recipe, RecipeRunner
    from csv_editor.engine.types import CancelToken, OperationCancelledError

    same_in_out = _paths_refer_to_same_file(input_path, output_path)
    if same_in_out and is_non_csv_source(input_path):
        print(t("cli.err_non_csv_overwrite", path=input_path), file=sys.stderr)
        return 1

    last_pct = [-1]

    def _on_progress(pct: int, msg: str) -> None:
        if pct != last_pct[0]:
            last_pct[0] = pct
            print(f"[{pct:3d}%] {msg}", file=sys.stderr, flush=True)

    cancel_token = CancelToken()
    prev_sigint_handler: Any = None
    sigint_installed = False

    def _handle_sigint(_signum: int, _frame: Any) -> None:
        if cancel_token.is_cancelled:
            raise KeyboardInterrupt
        cancel_token.cancel()

    try:
        prev_sigint_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _handle_sigint)
        sigint_installed = True
    except (ValueError, OSError):
        sigint_installed = False

    try:
        recipe = Recipe.load(recipe_path)
        requested_fmt = str(recipe.import_config.get("source_format", "auto"))
        if same_in_out and is_non_csv_source(input_path, requested=requested_fmt):
            print(t("cli.err_non_csv_overwrite", path=input_path), file=sys.stderr)
            return 1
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
        foreign_lock = DocumentLockManager().check_foreign_lock(output_path)
        if foreign_lock is not None:
            pid_part = (
                t("dialogs.lock.pid_part", pid=foreign_lock.pid)
                if foreign_lock.pid > 0
                else ""
            )
            print(
                t(
                    "cli.err_output_locked",
                    path=output_path,
                    owner=foreign_lock.owner_user,
                    host=foreign_lock.hostname,
                    pid_part=pid_part,
                ),
                file=sys.stderr,
            )
            return 1
        result_path = RecipeRunner.run(
            recipe=recipe,
            input_path=input_path,
            output_path=output_path,
            progress_cb=_on_progress,
            cancel_token=cancel_token,
            allow_code=bool(parsed.allow_code),
        )
        print(t("cli.done", path=result_path))
        return 0
    except (OperationCancelledError, KeyboardInterrupt):
        print(t("cli.err_cancelled"), file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        print(t("cli.err_execution", error=exc), file=sys.stderr)
        return 1
    finally:
        if sigint_installed:
            try:
                signal.signal(signal.SIGINT, prev_sigint_handler)
            except (ValueError, OSError):
                pass


def _extract_initial_file(args: list[str]) -> Path | None:
    """Return the first positional file path argument, ignoring macOS `-psn_*` and CLI flags."""
    for arg in args:
        if not arg or arg.startswith("-psn_") or arg.startswith("-"):
            continue
        return Path(arg)
    return None


def _run_gui(args: list[str]) -> int:
    """Start the PySide6 desktop GUI with a fast splash screen and lazy module loading."""
    from csv_editor.crash_log import install_crash_hook, write_crash_entry

    # Install crash logging before importing Qt or engine modules so early startup errors are saved.
    install_crash_hook()

    splash = None
    try:
        from PySide6.QtCore import QSettings

        settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        saved_lang = str(
            settings.value(SETTINGS_LANGUAGE_KEY, DEFAULT_LANGUAGE) or DEFAULT_LANGUAGE
        )
        set_language(saved_lang)

        from csv_editor.ui.splash import (
            StartupSplash,
            create_gui_application,
            show_crash_dialog,
        )

        app, created_app = create_gui_application(sys.argv)
        install_crash_hook(on_exception=show_crash_dialog, enable_faulthandler=False)

        splash = StartupSplash(initial_status=t("startup.loading_ui"))
        splash.show()
        app.processEvents()

        splash.set_status(t("startup.loading_engine"), progress=0.45)
        from csv_editor.ui.main_window import run_app

        initial_file = _extract_initial_file(args)
        return int(
            run_app(
                initial_file=initial_file,
                splash=splash,
                manage_event_loop=created_app,
            )
        )
    except Exception as exc:  # noqa: BLE001
        if splash is not None:
            splash.safe_close()
        log_path, tb_text = write_crash_entry(
            type(exc),
            exc,
            exc.__traceback__,
            context="startup",
        )
        if sys.stderr is not None:
            try:
                print(tb_text, file=sys.stderr)
            except OSError:
                pass
        try:
            from csv_editor.ui.splash import show_crash_dialog as _show_dialog

            _show_dialog(exc, log_path, tb_text)
        except Exception:  # noqa: BLE001
            pass
        return 1
    finally:
        if splash is not None:
            splash.safe_close()


def main(argv: list[str] | None = None) -> int:
    """Start headless CLI (`csv-editor run ...`) or the PySide6 desktop GUI."""
    args = sys.argv[1:] if argv is None else list(argv)

    if args and args[0] in ("--version", "-V"):
        from csv_editor import __version__

        print(f"ArpoGrid {__version__}")
        return 0

    if args and args[0] == "run":
        return _run_headless_cli(args[1:])

    return _run_gui(args)


if __name__ == "__main__":
    raise SystemExit(main())
