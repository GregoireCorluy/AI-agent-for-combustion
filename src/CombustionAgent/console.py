import logging

from rich.console import Console
from rich.logging import RichHandler


console = Console()

"""logging.basicConfig(
    level=logging.DEBUG,
    format="%(message)s",
    handlers=[RichHandler()]
)"""

def setup_logging(level: int = logging.INFO, log_file: str | None = None) -> None:
    handlers: list[logging.Handler] = [RichHandler(console=console, show_path=False)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=level, format="%(message)s", handlers=handlers, force=True)
    # Quiet the noisy libraries
    for noisy in ("transformers", "urllib3", "matplotlib", "numba", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

logger = logging.getLogger("CombustionAgent")