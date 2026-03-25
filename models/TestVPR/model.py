from models.base import VPRModel, script, register_model
from utils import logging
from time import sleep


@register_model("Test")
class TestVPR(VPRModel):
    def init_argparse(self, parser):
        return super().init_argparse(parser)

    def bark():
        logging.LOGGER.info("bark")

    @script("hello")
    def hello():
        logging.LOGGER.info("hello")
        sleep(1)

    @script("bye")
    def bye():
        logging.LOGGER.info("bye")
