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
    def segment(self, gray: np.ndarray) -> np.ndarray:
        pass

if __name__ == "__main__":

    image_path = Path(__file__).parent / "Data" / "washers_01.png"

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Conversion to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Create an instance of OtsuSegmenter
    otsu = OtsuSegmenter()

    # Image segmentation
    binary_image = otsu.segment(gray)

    # Image dimensions
    print(f"Original image: {image.shape}")
    print(f"Grayscale image: {gray.shape}")
    print(f"Binary image: {binary_image.shape}")

    # Display images
    cv2.imshow("Original image", image)
    cv2.imshow("Grayscale image", gray)
    cv2.imshow("Binary image", binary_image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print(image.shape)
    print(image.dtype)

    cv2.imshow("Original image", image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()