"""Řízení zpracování jednoho obrázku bez vazby na soubory nebo konzoli."""

import cv2
import numpy as np

from detection import WasherDetector
from segmentation import Segmenter


class WasherCounter:
    def __init__(self, segmenter: Segmenter, detector: WasherDetector,
                 dark_background: bool = False, channel: str = "auto") -> None:
        self._segmenter = segmenter
        self._detector = detector
        self._dark_background = dark_background
        self._channel = channel

    def process(self, image: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
        """Vstup je barevný obraz BGR. Vrací počet, vyznačený obraz a dvojici masek vedle sebe."""
        scale = min(1.0, 1200 / max(image.shape[:2]))
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        gray = self._prepare(image)
        mask = self._segmenter.segment(gray)
        mask = self._clean(mask)
        # Lesklá podložka může být i světlejší než podklad.
        reverse = self._clean(self._segmenter.segment(cv2.bitwise_not(gray)))
        objects = self._detector.combine(mask, reverse)
        count, marked = self._draw(image, objects)
        return count, marked, np.hstack((mask, reverse))

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        image = cv2.GaussianBlur(image, (9, 9), 0)
        channel = self._channel
        if channel == "auto":
            saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
            channel = "lab-b" if np.median(saturation) > 40 else "gray"

        if channel == "lab-b":
            # Složka b* rozlišuje modrý a žlutý odstín. Hnědé dřevo mívá
            # vyšší hodnotu než šedý kov, i když se místně mění jas.
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 2]
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if self._channel == "auto":
                # Na zmenšeném snímku medián potlačí drobné předměty.
                # Odečteme odhad jasu pozadí a posuneme výsledek do rozsahu uint8.
                h, w = gray.shape
                small = cv2.resize(gray, (max(1, w // 6), max(1, h // 6)),
                                   interpolation=cv2.INTER_AREA)
                background = cv2.resize(cv2.medianBlur(small, 25), (w, h))
                gray = cv2.addWeighted(gray, 1, background, -1, 150)
        if self._dark_background:
            gray = cv2.bitwise_not(gray)
        return gray

    @staticmethod
    def _clean(mask: np.ndarray) -> np.ndarray:
        # Uzavření zacelí malé trhliny, otevření odstraní drobné bílé skvrny.
        large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, large)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, small)

    @staticmethod
    def _draw(image: np.ndarray, objects: list) -> tuple[int, np.ndarray]:
        marked = image.copy()
        count = 0
        # Číslování shora dolů podle horní hrany vnějšího obrysu.
        for outer, hole in sorted(objects, key=lambda pair: cv2.boundingRect(pair[0])[1]):
            if hole is None:
                cv2.drawContours(marked, [outer], -1, (0, 140, 255), 2)
                continue
            count += 1
            cv2.drawContours(marked, [outer], -1, (45, 205, 20), 2)
            cv2.drawContours(marked, [hole], -1, (255, 190, 0), 2)
            (x, y), r = cv2.minEnclosingCircle(hole)
            font = cv2.FONT_HERSHEY_SIMPLEX
            size = min(0.65, r / 36)
            text = str(count)
            (w, h), _ = cv2.getTextSize(text, font, size, 1)
            position = (int(x - w / 2), int(y + h / 2))
            cv2.putText(marked, text, position, font, size, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(marked, text, position, font, size, (255, 255, 255), 1, cv2.LINE_AA)
        return count, marked


