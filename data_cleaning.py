"""Data cleaning utilities for MNIST images."""
import numpy as np

def clean_images(images):
    """Convert to float32, replace invalid values, and scale pixels to [0, 1]."""
    images = np.asarray(images)
    images = np.nan_to_num(images, nan=0.0, posinf=255.0, neginf=0.0)
    images = np.clip(images, 0, 255).astype(np.float32)
    return images / 255.0

def clean_labels(labels):
    """Convert labels to integer class IDs 0-9."""
    labels = np.asarray(labels).astype(np.int64)
    if np.any((labels < 0) | (labels > 9)):
        raise ValueError("Labels must be digit classes 0 through 9.")
    return labels
