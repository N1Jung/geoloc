from vpr_datasets import DatasetFacade
from argparse import ArgumentParser
from utils.logging import logger
from models import ModelFacade


def main():
    parser = ArgumentParser()
    # parser.add_argument("--data", required=True)
    # args, _ = parser.parse_known_args()
    # nordland = DatasetFacade.get(args.data)
    # nordland.init_argparse(parser)
    # data = nordland.get_dataset()
    # logger.info("Runnning map")
    # data.map(lambda batch: {"index2": batch["index"]})
    parser.add_argument('--model', required=True)
    parser.add_argument('--script', required=True)
    args = parser.parse_args()
    model = ModelFacade.get(args.model)
    model.run_script(args.script)


if __name__ == "__main__":
    main()
