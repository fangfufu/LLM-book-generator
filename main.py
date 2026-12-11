import argparse
import logging
import pathlib
import sys

import matplotlib

from src.config import load_config
from src.orchestrator import run_generation_process


def run_cli(config_path=None, memory_dir_override=None):
    """Runs the command-line book generation process."""
    # Load configuration
    if config_path:
        config = load_config(config_path)
    else:
        config = load_config()
    debug_options = config.get("debug_options", {})
    log_output_path = debug_options.get("log_output_path")

    # Configure logging
    log_handlers = [logging.StreamHandler(sys.stdout)]
    if log_output_path:
        try:
            log_dir = pathlib.Path(log_output_path).parent
            log_dir.mkdir(parents=True, exist_ok=True)
            log_handlers.append(logging.FileHandler(log_output_path, mode="w"))
        except Exception as e:
            # Can't use logger here.
            print(
                f"Failed to configure file logging: {e}. "
                f"Falling back to console logging.",
                file=sys.stderr,
            )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=log_handlers,
        force=True,
    )

    logging.info("Starting book generation process from CLI...")
    run_generation_process(
        config_path=config_path, memory_dir_override=memory_dir_override
    )
    logging.info("Book generation process finished.")


def main():
    """Main entry point for the application."""
    parser = argparse.ArgumentParser(description="LLM Book Generator")
    parser.add_argument(
        "--cli", action="store_true", help="Run in command-line interface mode."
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
            "api_settings.memory_dir so multiple books can share a universe)."
        ),
    )
    args = parser.parse_args()

    # Configure Matplotlib to use LaTeX and load amsmath
    matplotlib.rcParams["text.usetex"] = True
    matplotlib.rcParams["text.latex.preamble"] = (
        r"\usepackage{amsmath}  \usepackage{amssymb}"
    )
    # Ensure matplotlib doesn't try to use a GUI backend
    matplotlib.pyplot.switch_backend("Agg")

    if args.cli:
        run_cli(config_path=args.config, memory_dir_override=args.memory_dir)
    else:
        # Run the GUI application
        try:
            from gui import main as run_gui

            run_gui()
        except ImportError as e:
            print(f"Could not import GUI components: {e}", file=sys.stderr)
            print(
                "Please ensure PySide6 is installed (`pip install PySide6`).",
                file=sys.stderr,
            )
            sys.exit(1)


if __name__ == "__main__":
    main()
