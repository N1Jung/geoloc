from vpr_datasets import create_split_dataset
from argparse import ArgumentParser
from utils.logging import LOGGER
from utils.config import load_config
from utils.random import set_seed
from models import ModelFacade
from dotenv import load_dotenv


def main():
    load_dotenv()
    set_seed()
    parser = ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--db")
    parser.add_argument("--q")
    parser.add_argument("--splits", nargs="+")
    args, _ = parser.parse_known_args()
    data = create_split_dataset(
        args.dataset, args.splits if args.splits else [], args.db, args.q
    )
    parser.add_argument("--only", action="store_true")
    args, _ = parser.parse_known_args()
    if not args.only:
        data.init_argparse(parser)
    LOGGER.info(f"Loaded dataset {args.dataset}")
    parser.add_argument("--model")
    parser.add_argument("--script")
    parser.add_argument("--config")
    parser.add_argument("--path", nargs="+")
    args, _ = parser.parse_known_args()

    if not ((args.model and args.script) or args.config):
        raise ValueError(
            "Either both --model and --script or --config must be specified"
        )

    if args.only and not args.path and not args.config:
        raise ValueError(
            "The argument --only requires --path set or be specified in the config"
        )

    if args.path:
        data.load_dataset(args.path, load_only_ref=args.only, splits=args.splits)

    if args.config:
        cfg = load_config(args.config)
        model = ModelFacade.get(cfg["model"])
        model_config = cfg["config"]
        model_config["name"] = cfg["model"]
        model_config["version"] = cfg["version"]
        cfg["config"] = model_config
        model.set_config(cfg)
        model.init_argparse(parser)
        load_path = cfg["config"].get("path", None)
        if load_path:
            data.load_dataset(load_path, load_only_ref=args.only, splits=args.splits)
        model.set_dataset(data)
        LOGGER.info(f"Loaded model {cfg['model']}")
        num_of_scripts = len(cfg["scripts"])
        if num_of_scripts == 0:
            LOGGER.error("No scripts have provided to run")
        elif num_of_scripts == 1:
            model.run_script(*cfg["scripts"])
        else:
            model.run_pipeline(*cfg["scripts"])
    else:
        model = ModelFacade.get(args.model)
        model.init_argparse(parser)
        model.set_dataset(data)
        LOGGER.info(f"Loaded model {args.model}")
        model.run_script(args.script)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOGGER.exception(
            "Failed to initialize dataset or model or script. "
            "Check that the configuration file and/or command-line arguments are valid, "
            "all required fields are present, and that the model, dataset and script have been registered properly."
        )
