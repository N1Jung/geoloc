from PIL import Image


def scale_image_for_patches(image, target_size=1024, patch_size=16):
    w, h = image.size
    scale = target_size / max(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    final_w = (new_w // patch_size) * patch_size
    final_h = (new_h // patch_size) * patch_size
    final_w = max(final_w, patch_size)
    final_h = max(final_h, patch_size)
    return image.resize((final_w, final_h), resample=Image.LANCZOS)


def explode(): ...
