import csv
import os
from typing import Callable, Dict
import logging
from rich.console import Console
from rich.table import Table
from rich.logging import RichHandler
from rich.theme import Theme
from rich.text import Text
from rich.align import Align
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

CONSOLE = Console(markup=True, theme=custom_theme)


class LogHandler(RichHandler):
    def render_message(self, record: logging.LogRecord, message: str) -> Text:
        level_style = f"logging.level.{record.levelname.lower()}"
        return Text(message, style=level_style)


def setup_logging(level: str = "INFO", console: Console = None) -> None:
    logging.root.handlers.clear()

    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%d.%m.%Y %X]",
        handlers=[
            LogHandler(
                rich_tracebacks=True,
                markup=True,
                show_time=True,
                show_level=True,
                console=console or CONSOLE,
            )
        ],
    )


setup_logging()
LOGGER = logging.getLogger("geolog")


def log_experiment_rich(exp_id: str, params: Dict, results: Dict) -> Table:
    table = Table(title=f"Experiment {exp_id}")

    table.add_column("Type", style="cyan", no_wrap=True)
    table.add_column("Name", style="magenta")
    table.add_column("Value", style="green")

    model_name = params["name"]
    version = params["version"]
    table.add_row("model", "name", model_name)
    table.add_row("model", "version", version)

    for k, v in params.items():
        if k not in ["name", "version"]:
            table.add_row("param", k, str(v))

    for k, v in results.items():
        table.add_row("result", k, str(v))

    CONSOLE.print(Align.center(table))
    return table


def save_table_png(table: Table, filename: str) -> None:
    out_dir = os.path.dirname(filename)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    console = Console(record=True, file=open(os.devnull, "w"))
    console.print(Align.center(table))

    svg_path = f"{filename}.svg"
    png_path = f"{filename}.png"

    console.save_svg(svg_path)
    cairosvg.svg2png(url=svg_path, write_to=png_path)

    if os.path.exists(svg_path):
        os.remove(svg_path)


def save_table_csv(table: Table, filename: str) -> None:
    out_dir = os.path.dirname(filename)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    csv_path = f"{filename}.csv"
    headers = [col.header for col in table.columns]
    columns_data = [col._cells for col in table.columns]
    rows = list(zip(*columns_data))

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
