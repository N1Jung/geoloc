from models.base import VPRModel, script, register_model
from utils import logging


@register_model('Test')
class TestVPR(VPRModel):
        
    def init_argparse(self, parser):
        return super().init_argparse(parser)

    def bark():
        logging.logger.info("bark")

    @script('hello')
    def hello():
        logging.logger.info("hello")
        raise ValueError('Value')

    def bye():
        logging.logger.info("bye")
