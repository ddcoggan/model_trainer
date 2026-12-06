import numpy as np
import os
import os.path as op
import glob
from PIL import Image
import torch
import torchvision.transforms as transforms
import math
import itertools
from types import SimpleNamespace
import torchvision.transforms.functional as F

class Blur:

    """
    This class is used to augment images with Gaussian blur.
        sigmas: sigma or list thereof for the Gaussian blur (in pixels)
        probs: probability of applying blur or list thereof for per-sigma probs
    If both sigmas and probs are lists, they should be the same length
    """

    def __init__(self, args):
        super().__init__()

        self.args = args
        self.Blur = B = SimpleNamespace(**args.Blur)
        self.sigmas = B.sigmas
        self.probability = B.probability
        self.sigma_probs = B.sigma_probs if hasattr(B, 'sigma_probs') else None
        self.blur_transforms = {sigma: transforms.GaussianBlur(
            kernel_size=sigma*6+1, sigma=sigma) for sigma in B.sigmas if sigma > 0}
        self.blur_transforms[0] = lambda x: x

        # sigma and probability pairings
        if self.sigma_probs is not None:
            assert len(B.sigma_probs) == len(B.sigmas), (
                'If sigmas_probs is specified, it must match length of sigma list.')
            sigma_probs = np.array(B.sigma_probs)
            sigma_probs = sigma_probs / sigma_probs.sum() * B.probability
            self.sigma_probs_cumsum = list(np.cumsum(sigma_probs))
        else:
            self.sigma_probs_cumsum = torch.linspace(0, B.probability,
                                                   len(B.sigmas) + 1)[1:].tolist()
        sigma_print = self.sigmas.copy()
        sigma_cs_print = self.sigma_probs_cumsum.copy()
        if max(B.sigmas) > 0 and B.probability < 1:
            sigma_print.append(1.0)
            sigma_cs_print.append(1.0)
        print(f'sigma levels: {sigma_print}')
        print(f'sigma probabilities (cumulative): {sigma_cs_print}')

    def __call__(self, image):

        sigma = next(v for v, p in zip(self.sigmas, self.sigma_probs_cumsum) if torch.rand(1) < p)
        return self.blur_transforms[sigma](image)

    """    
    # Code for viewing tensor as image
    import matplotlib.pyplot as plt
    plt.imshow(image.permute(1,2,0))
    plt.show()
    """

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"

        
if __name__ == '__main__':
    args = {
        "probability": 1,
        "sigmas": [1, 2, 3, 4, 5, 6, 7, 8],
    }
    blur = Blur(args)

