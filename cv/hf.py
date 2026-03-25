from huggingface_hub import HfApi
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument('--author')
args = parser.parse_args()

api = HfApi()

# Liste alle Modelle des Autors "IDEA-Research" auf
models = api.list_models(author=args.author)

# Die IDs der Modelle ausgeben
for i, model in enumerate(models):
    print(model.modelId)