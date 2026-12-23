import os
from abc import ABC, abstractmethod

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

    gray = np.array([
        [220, 220, 220, 220, 220],
        [220,  40,  40,  40, 220],
        [220,  40, 220,  40, 220],
        [220,  40,  40,  40, 220],
        [220, 220, 220, 220, 220]
    ], dtype=np.uint8)

    otsu = OtsuSegmenter()

    binary_image = otsu.segment(gray)

    print(binary_image)