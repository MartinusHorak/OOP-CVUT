"""Obě metody dostanou jednokanálový obraz a vrátí bílá tělesa na černém pozadí."""

from abc import ABC, abstractmethod

import cv2
import numpy as np


class Segmenter(ABC):
    @abstractmethod
    def segment(self, gray: np.ndarray) -> np.ndarray:
        """Převede jednokanálový snímek na masku s hodnotami 0 a 255."""


class OtsuSegmenter(Segmenter):
    def segment(self, gray: np.ndarray) -> np.ndarray:
        # První výstup funkce je vypočtený práh, druhý je maska.
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        return mask


class AdaptiveSegmenter(Segmenter):
    def __init__(self, block_size: int = 101, c: int = 4) -> None:
        if block_size < 3 or block_size % 2 == 0:
            raise ValueError("Velikost okolí musí být liché číslo alespoň 3.")
        self._block_size = block_size
        self._c = c

    def segment(self, gray: np.ndarray) -> np.ndarray:
        # Místní práh je průměr v okolí pixelu zmenšený o konstantu C.
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
            self._block_size, self._c,
        )
