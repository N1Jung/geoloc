from matplotlib import pyplot as plt
import torch
from PIL import Image
import numpy as np
from transformers import (
    AutoProcessor, 
    AutoModelForZeroShotObjectDetection,
    Sam2Processor,
    Sam2VideoProcessor, 
    Sam2Model, 
    pipeline,
)

# 1. Setup & Geräteauswahl
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# 2. Grounding DINO laden (Detektion per Text)
gd_id = "IDEA-Research/grounding-dino-base"
gd_processor = AutoProcessor.from_pretrained(gd_id)
gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id).to(device)

# 3. SAM 2 laden (Hiera-Tiny für maximale Geschwindigkeit)
sam2_id = "facebook/sam2-hiera-tiny"
# sam2_processor = Sam2Processor.from_pretrained(sam2_id)
# sam2_model = Sam2Model.from_pretrained(sam2_id, torch_dtype=dtype).to(device)
sam2_model = pipeline('mask-generation')

def grounded_sam2_hf_pipeline(image_path, text_queries="railway tracks. tunnel. forest. beton. house. grass. sky."):
    image = Image.open(image_path).convert("RGB")
    
    # --- SCHRITT 1: Bounding Boxes finden ---
    inputs = gd_processor(images=image, text=text_queries, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = gd_model(**inputs)
    
    # Post-Processing der Detektionen
    target_sizes = torch.tensor([image.size[::-1]])
    results = gd_processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, text_threshold=0.3, target_sizes=target_sizes
    )[0]

    if len(results["boxes"]) == 0:
        return []

    # --- SCHRITT 2: Masken mit SAM 2 generieren ---
    # SAM 2 Processor bereitet das Bild und die Box-Prompts vor
    sam_inputs = sam2_processor(
        images=image, 
        input_boxes=[results["boxes"].cpu().numpy()], 
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        sam_outputs = sam2_model(**sam_inputs)

    # Masken extrahieren
    # masks = sam2_processor.post_process_masks(
    #     sam_outputs.pred_masks, 
    #     sam_inputs["original_sizes"] )
    print(sam_outputs.pred_masks)
    # Ergebnisse zusammenführen
    final_output = []
    for i, (box, label, score) in enumerate(zip(results["boxes"], results["labels"], results["scores"])):
        final_output.append({
            "id": i,
            "label": label,
            "confidence": score.item(),
            "mask": 0, # Erste Batch-Dimension, i-te Maske
            "box": box.cpu().numpy()
        })

    return final_output

# Testlauf
results = grounded_sam2_hf_pipeline("/home/nicolas/uni/ws25/geoloc/vpr_datasets/Nordland/data/fall/00010_11624.jpg")
for item in results:
    print(f"ID {item['id']}: {item['label']} ({item['confidence']:.2f})")
    
    
def plot_segmentation(image, masks):
    image = np.array(image)
    masks = np.array(masks)  # (M, H, W)
    print(masks.shape)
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
    

image_path = "/home/nicolas/uni/ws25/geoloc/vpr_datasets/Nordland/data/fall/00010_11624.jpg"   
plot_segmentation(Image.open(image_path).convert("RGB"), [m['mask'].cpu().numpy() for m in results])
