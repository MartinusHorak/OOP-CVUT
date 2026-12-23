from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np


class Segmenter(ABC):

    @abstractmethod
    def segment(self, gray: np.ndarray) -> np.ndarray:
        pass

class OtsuSegmenter(Segmenter):
    def segment(self, gray: np.ndarray) -> np.ndarray:
        threshold_value, mask = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )

        print(threshold_value)

        return mask
    
class AdaptiveSegmenter(Segmenter):

    def __init__(self, block_size: int = 301, c: int = 4) -> None:

        if block_size < 3 or block_size % 2 == 0:
            raise ValueError(
                "Block size must be an odd number greater than 1."
            )

        self._block_size = block_size
        self._c = c

    def segment(self, gray: np.ndarray) -> np.ndarray:

        mask = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV,
            self._block_size,
            self._c
        )

        return mask

if __name__ == "__main__":

    # Image path
    image_path = Path(__file__).parent / "Data" / "washers_01.png"

    # Load image
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Conversion to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Conversion to CIELAB
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    # Extraction of b channel
    b_channel = lab[:, :, 2]

    # Gaussian filtering
    filtered = cv2.GaussianBlur(b_channel, (9, 9), 0)

    # Create segmentation objects
    otsu = OtsuSegmenter()
    adaptive = AdaptiveSegmenter()

    # Image segmentation
    otsu_mask = otsu.segment(filtered)
    adaptive_mask = adaptive.segment(filtered)

    # Display images
    cv2.imshow("Original image", image)
    cv2.imshow("Otsu segmentation", otsu_mask)
    cv2.imshow("Adaptive segmentation", adaptive_mask)

    cv2.waitKey(0)
    cv2.destroyAllWindows()