from matplotlib import pyplot as plt
import numpy as np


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
    plt.title("Bild ID")
    plt.axis("off")
    plt.show()
