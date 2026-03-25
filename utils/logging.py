import os
from typing import Callable, Dict
import logging
from rich.console import Console
from rich.table import Table
from rich.logging import RichHandler
from rich.theme import Theme
from rich.text import Text
from datetime import datetime
import cairosvg


custom_theme = Theme(
    {
        "logging.level.info": "bold cyan",
        "logging.level.warning": "bold yellow",
        "logging.level.error": "bold red",
    }
)


FormatTimeCallable = Callable[[datetime], Text]


class LogHandler(RichHandler):
    def render_message(self, record: logging.LogRecord, message: str) -> Text:
        level_style = f"logging.level.{record.levelname.lower()}"
        return Text(message, style=level_style)


def setup_logging(level: str = "INFO", console: Console = None) -> None:
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%d.%m.%Y %X]",
        handlers=[LogHandler(rich_tracebacks=True, console=console, markup=True)],
    )


CONSOLE = Console(markup=True, theme=custom_theme)
setup_logging(console=CONSOLE)
LOGGER = logging.getLogger("geolog")


def log_experiment_rich(exp_id: str, params: Dict, results: Dict) -> Table:
    table = Table(title=f"Experiment {exp_id}")

    table.add_column("Type", style="cyan", no_wrap=True)
    table.add_column("Name", style="magenta")
    table.add_column("Value", style="green")

    for k, v in params.items():
        table.add_row("param", k, str(v))

    for k, v in results.items():
        table.add_row("result", k, str(v))

    CONSOLE.print(table)
    return table


def save_table_png(table: Table, filename: str) -> None:
    console = Console(record=True, file=None)
    console.print(table)
    svg_path = f"{filename}.svg"
    png_path = f"{filename}.png"
    console.save_svg(svg_path)
    cairosvg.svg2png(url=svg_path, write_to=png_path)
    if os.path.exists(svg_path):
        os.remove(svg_path)
