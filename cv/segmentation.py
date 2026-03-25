import os

from matplotlib import pyplot as plt
import numpy as np
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam3Processor, Sam3Model
import torch
from torch.amp import autocast

from ultralytics.models.sam import SAM3SemanticPredictor


def run_sam_3(file_path: str):
    overrides = dict(
        conf=0.25,
        task="segment",
        mode="predict",
        model="weights/sam3.pt",
        half=True,  # Use FP16 for faster inference
        save=True,
    )
    predictor = SAM3SemanticPredictor(overrides=overrides)
    from PIL import Image
    img = Image.open(file_path).convert("RGB")

    # text=["tunnel", "train track", "house", "overhead wire", "benton", "forest", "sky", "grass", "stone", "tree"]
    results = predictor(img)
    print(results)
    

def run_segmentation(file_path: str):
    from transformers import Sam3Processor, Sam3Model
    import torch
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = Sam3Model.from_pretrained("facebook/sam3").to(device)
    processor = Sam3Processor.from_pretrained("facebook/sam3")

    # Load image
    image = [Image.open(f).convert("RGB") for f in file_path]
    # boxes = run_object_detection(image)
    # Segment using text prompt
    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    # Post-process results
    results = processor.post_process_semantic_segmentation(
        outputs,
        threshold=0.5,
        mask_threshold=0.5,
        target_sizes=inputs.get("original_sizes").tolist()
    )

    # plot_segmentation(image, results['masks'].detach().cpu().numpy())
    return results


def run_object_detection(image, text_queries="railway tracks. tunnel. forest. beton. house. grass. sky."):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gd_id = "IDEA-Research/grounding-dino-base"
    gd_processor = AutoProcessor.from_pretrained(gd_id)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id).to(device)
    inputs = gd_processor(images=image, text=text_queries, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = gd_model(**inputs)
        
    return outputs


def plot_segmentation(image, masks):
    image = np.array(image)
    masks = np.array(masks)  # (M, H, W)

    plt.figure(figsize=(10, 10))
    plt.imshow(image)

    # Erstelle ein kombiniertes farbiges Overlay
    overlay = np.zeros((*image.shape[:2], 4))  # RGBA

    for mask in masks:
        color = np.concatenate(
            [np.random.random(3), [0.7]]
        )  # Zufallsfarbe mit Alpha 0.5
        overlay[mask] = color

    plt.imshow(overlay)
    plt.title(f"Bild ID")
    plt.axis("off")
    plt.show()
    

if __name__ == '__main__':
    from dotenv import load_dotenv
    from time import time
    load_dotenv()
    os.listdir()
    file_path = os.listdir('/home/nicolas/uni/ws25/geoloc/vpr_datasets/Nordland/data/fall')[435]
    print(file_path)
    # file_path = [os.path.join('/home/nicolas/uni/ws25/geoloc/vpr_datasets/Nordland/data/fall', f) for f in file_path]
    start = time()
    run_sam_3(os.path.join('/home/nicolas/uni/ws25/geoloc/vpr_datasets/Nordland/data/fall', file_path))
    end = time()
    print(f"Execution took {end - start} seconds")
    
    