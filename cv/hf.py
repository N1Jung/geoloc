from huggingface_hub import HfApi
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument("--author")
args = parser.parse_args()

api = HfApi()

models = api.list_models(author=args.author)

for i, model in enumerate(models):
    print(model.modelId)
