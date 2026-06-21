import numpy as np
import albumentations as A
import cv2
from PIL import Image

#Suru ma image RGB ma hunxa teslai BRG ma lana parxa opencv use garna

def pil_to_cv2(img : Image.Image) ->np.ndarray:
    return cv2.cvtColor(np.array(img) , cv2.COLOR_RGB2BGR)

def cv2_to_pil(img : np.ndarray) ->Image.Image :
    return Image.fromarray(cv2.cvtColor(img , cv2.COLOR_BGR2RGB))

"""Albumentations works with opencv images which are numpy arrays in BGR format"""

# Augmentation pipeline — simulates real phone camera conditions

def augment(img: Image.Image) -> Image.Image:
    # Convert PIL to numpy
    img_np = np.array(img)
    
    AUGMENT_PIPELINE = A.Compose([
    A.Rotate(limit=10, border_mode=cv2.BORDER_REFLECT_101, p=0.7),
    A.Perspective(scale=(0.02, 0.07), p=0.5),
    A.RandomBrightnessContrast(
        brightness_limit=0.30,
        contrast_limit=0.25,
        p=0.75
    ),
    A.HueSaturationValue(
        hue_shift_limit=6,
        sat_shift_limit=20,
        val_shift_limit=15,
        p=0.4
    ),
    A.OneOf([
        A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        A.MotionBlur(blur_limit=5, p=1.0),
    ], p=0.5),
    A.GaussNoise(p=0.5),                    # ← removed var_limit
    A.CLAHE(clip_limit=2.0, p=0.3),
    A.ImageCompression(quality_range=(60, 95), p=0.6),   # ← quality_range not lower/upper
    A.LongestMaxSize(max_size=224),
    A.PadIfNeeded(
        min_height=224,
        min_width=224,
        border_mode=cv2.BORDER_CONSTANT,    # ← removed value= param
    ),
])
    
    augmented = AUGMENT_PIPELINE(image=img_np)["image"]
    
    # Convert back to PIL
    return Image.fromarray(augmented)
