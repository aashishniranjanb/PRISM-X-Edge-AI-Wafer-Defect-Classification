import numpy as np
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
import torch

def extract_texture_features(image):
    image = image.squeeze().cpu().numpy()

    lbp = local_binary_pattern(image, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
    lbp_hist = lbp_hist.astype("float")
    lbp_hist /= (lbp_hist.sum() + 1e-6)

    glcm = graycomatrix((image * 255).astype(np.uint8),
                        distances=[1],
                        angles=[0],
                        symmetric=True,
                        normed=True)

    contrast = graycoprops(glcm, 'contrast')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]

    texture_vec = np.hstack([lbp_hist, contrast, homogeneity, energy, correlation])
    return torch.tensor(texture_vec, dtype=torch.float32)
