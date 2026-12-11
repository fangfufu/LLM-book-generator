"""CLI and GUI entry point for LLM Book Generator."""

from __future__ import annotations

import argparse
import logging
import pathlib
import signal
import sys
import threading
from typing import Any

from src.config import load_config
from src.orchestrator import run_generation_process
from src.utils import ensure_latex_renderer_configured


def _install_sigint_handler(stop_event: threading.Event) -> Any:
    previous = signal.getsignal(signal.SIGINT)
    press_count = 0

    def _handler(_signum: int, _frame: Any) -> None:
        nonlocal press_count
        press_count += 1
        if press_count == 1:
            stop_event.set()
            logging.warning(
                "Interrupt received: finishing current step and pausing at "
                "the next checkpoint (press Ctrl+C again to abort immediately)."
            )
        else:
            logging.critical("Second interrupt received; aborting immediately.")
            signal.signal(signal.SIGINT, previous)
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handler)
    return previous


def run_cli(
    config_path: str | None = None,
    memory_dir_override: str | None = None,
    *,
    assemble_only: bool = False,
) -> None:
    """Runs the command-line book generation or zero-LLM assembly process."""
    config = load_config(config_path) if config_path else load_config()
    debug_options = config.get("debug_options", {})
    log_output_path = debug_options.get("log_output_path")

    log_handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_output_path:
        try:
            pathlib.Path(log_output_path).parent.mkdir(parents=True, exist_ok=True)
            log_handlers.append(logging.FileHandler(log_output_path, mode="w"))
        except Exception as exc:
            print(
                f"Failed to configure file logging: {exc}. "
                "Falling back to console logging.",
                file=sys.stderr,
            )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=log_handlers,
        force=True,
    )

    stop_event = threading.Event()
    prev_handler = None
    if threading.current_thread() is threading.main_thread():
        prev_handler = _install_sigint_handler(stop_event)

    try:
        logging.info(
            "Starting %s from CLI...",
            "DOCX/Markdown re-assembly" if assemble_only else "book generation",
        )
        run_generation_process(
            config_path=config_path,
            memory_dir_override=memory_dir_override,
            assemble_only=assemble_only,
            stop_event=stop_event,
        )
        logging.info("CLI run finished.")
    finally:
        if prev_handler is not None:
            signal.signal(signal.SIGINT, prev_handler)


def main() -> None:
    """Main entry point for CLI and PySide6 GUI execution."""
    parser = argparse.ArgumentParser(description="LLM Book Generator")
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run in command-line interface mode.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to the configuration YAML file (default: config.yaml).",
    )
    parser.add_argument(
        "--memory-dir",
        default=None,
        help=(
            "Optional explicit Basic Memory backing directory (overrides "
            "api_settings.memory_dir so multiple books share a universe)."
        ),
    )
    parser.add_argument(
        "--assemble-only",
        action="store_true",
        help=(
            "Skip LLM calls and re-emit .docx, _Marketing.docx, and .md "
            "directly from Basic Memory checkpoints."
        ),
    )
    args = parser.parse_args()

    ensure_latex_renderer_configured()

    if args.cli or args.assemble_only:
        run_cli(
            config_path=args.config,
            memory_dir_override=args.memory_dir,
            assemble_only=args.assemble_only,
        )
    else:
        try:
            from gui import main as run_gui

            run_gui()
        except ImportError as exc:
            print(f"Could not import GUI components: {exc}", file=sys.stderr)
            print(
                "Please ensure PySide6 is installed (`pip install PySide6`).",
                file=sys.stderr,
            )
            sys.exit(1)


if __name__ == "__main__":
    main()
