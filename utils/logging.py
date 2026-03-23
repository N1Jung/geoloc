from typing import Callable
import logging
from rich.console import Console
from rich.table import Table
from rich.logging import RichHandler
from rich.theme import Theme
from rich.text import Text
from datetime import datetime


custom_theme = Theme(
    {
        "logging.level.info": "bold cyan",
        "logging.level.warning": "bold yellow",
        "logging.level.error": "bold red",
    }
)


FormatTimeCallable = Callable[[datetime], Text]


class LogHandler(RichHandler):
    def render_message(self, record, message):
        level_style = f"logging.level.{record.levelname.lower()}"
        return Text(message, style=level_style)


def setup_logging(level="INFO", console=None):
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%d.%m.%Y %X]",
        handlers=[LogHandler(rich_tracebacks=True, console=console, markup=True)],
    )


console = Console(markup=True, theme=custom_theme)
setup_logging(console=console)
logger = logging.getLogger("geolog")


def log_experiment_rich(exp_id, params, results):
    table = Table(title=f"Experiment {exp_id}")

    table.add_column("Type", style="cyan", no_wrap=True)
    table.add_column("Name", style="magenta")
    table.add_column("Value", style="green")

    for k, v in params.items():
        table.add_row("param", k, str(v))

    for k, v in results.items():
        table.add_row("result", k, str(v))

    console.log(table)
