"""Řízení zpracování jednoho obrázku bez vazby na soubory nebo konzoli."""

import cv2
import numpy as np

from detection import WasherDetector
from segmentation import Segmenter


class WasherCounter:
    def __init__(self, segmenter: Segmenter, detector: WasherDetector,
                 dark_background: bool = False, channel: str = "gray") -> None:
        self._segmenter = segmenter
        self._detector = detector
        self._dark_background = dark_background
        self._channel = channel

    def process(self, image: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
        """Vstup je barevný obraz BGR. Vrací počet, vyznačený obraz a masku."""
        scale = min(1.0, 1200 / max(image.shape[:2]))
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        gray = self._prepare(image)
        mask = self._segmenter.segment(gray)
        mask = self._clean(mask)
        objects = self._detector.detect(mask)
        count, marked = self._draw(image, objects)
        return count, marked, mask

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        if self._channel == "lab-b":
            # Složka b* rozlišuje modrý a žlutý odstín. Hnědé dřevo mívá
            # vyšší hodnotu než šedý kov, i když se místně mění jas.
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 2]
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 0)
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


def test_photo() -> None:
    """Porovnání obou metod na jednom snímku. Spustí se jen při přímém spuštění."""
    from pathlib import Path
    from segmentation import AdaptiveSegmenter, OtsuSegmenter

    base = Path(__file__).resolve().parent
    path = base / "Data" / "washers_04.jpg"
    output = base / "Results"
    output.mkdir(exist_ok = True)
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"Obrázek nelze načíst: {path}")

    detector = WasherDetector()
    methods = {
        "otsu": OtsuSegmenter(),
        "adaptive": AdaptiveSegmenter(block_size=301, c=4),
    }
    for name, method in methods.items():
        counter = WasherCounter(method, detector, channel="lab-b")
        count, marked, mask = counter.process(image)
        print(f"{name}: {count} podložek")
        for label, result in [("detekce", marked), ("maska", mask)]:
            target = output / f"{path.stem}_{name}_{label}.png"
            if not cv2.imwrite(str(target), result):
                raise OSError(f"Nelze zapsat soubor {target}")
    print(f"Výsledky jsou ve složce {output}")


if __name__ == "__main__":
    test_photo()
