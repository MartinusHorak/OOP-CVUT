"""Podložku poznáme podle vnějšího obrysu a vnořeného otvoru."""

from math import hypot, pi

import cv2
import numpy as np


class WasherDetector:
    def __init__(self, min_circularity: float = 0.65) -> None:
        if not 0 < min_circularity <= 1:
            raise ValueError("Mez kruhovitosti musí být v intervalu (0, 1].")
        self._min_circularity = min_circularity

    def detect(self, mask: np.ndarray) -> list[tuple[np.ndarray, np.ndarray | None]]:
        """Vrací dvojice (vnější kontura, kontura otvoru nebo None)."""
        contours, hierarchy = cv2.findContours(
            mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        if hierarchy is None:
            return []

        # U každé kontury OpenCV uvádí indexy [další, předchozí, první dítě, rodič].
        links = hierarchy[0]
        height, width = mask.shape
        min_area = max(60, 0.0005 * width * height)
        objects = []
        for i, outer in enumerate(contours):
            if links[i][3] != -1:  # Vnořenou konturu nepočítáme jako nový předmět.
                continue
            x, y, w, h = cv2.boundingRect(outer)
            if x == 0 or y == 0 or x + w == width or y + h == height:
                continue  # Oříznuté objekty vynecháme.
            area = cv2.contourArea(outer)
            if area < min_area:
                continue

            holes = []
            child = links[i][2]
            while child != -1:
                hole = contours[child]
                if cv2.contourArea(hole) > max(25, 0.01 * area) and self._is_round(hole):
                    holes.append(hole)
                child = links[child][0]  # Další dítě téhož rodiče.

            if self._is_round(outer):
                accepted = None
                for hole in holes:
                    if self._fits(outer, hole):
                        accepted = hole
                        break  # Jeden kruhový předmět započítáme nejvýše jednou.
                objects.append((outer, accepted))
            elif len(holes) >= 2:
                objects.extend(self._split_group(outer, holes))
        return objects

    def _is_round(self, contour: np.ndarray) -> bool:
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return False
        area = cv2.contourArea(contour)
        circularity = 4 * pi * area / perimeter**2
        # Druhé kritérium pomůže odlišit např. čtverec od kruhu.
        _, radius = cv2.minEnclosingCircle(contour)
        fill = area / (pi * radius**2)
        return circularity >= self._min_circularity and fill >= 0.70

    @staticmethod
    def _fits(outer: np.ndarray, hole: np.ndarray) -> bool:
        (x, y), radius = cv2.minEnclosingCircle(outer)
        (hx, hy), _ = cv2.minEnclosingCircle(hole)
        ratio = cv2.contourArea(hole) / cv2.contourArea(outer)
        offset = hypot(hx - x, hy - y)
        return 0.03 <= ratio <= 0.72 and offset <= 0.25 * radius

    def _split_group(self, outer: np.ndarray, holes: list[np.ndarray]) -> list:
        """Při sloučení blízkých podložek v masce rozdělí obrys mezi otvory."""
        centers = np.array([cv2.minEnclosingCircle(h)[0] for h in holes])
        # Každému bodu obvodu přiřadíme nejbližší střed. Řádky jsou body,
        # sloupce jsou otvory. Pro srovnání stačí druhé mocniny vzdáleností.
        distances = np.sum((outer - centers)**2, axis=2)
        nearest = np.argmin(distances, axis=1)
        result = []
        for j, hole in enumerate(holes):
            part = outer[nearest == j]
            if len(part) >= 5 and self._is_round(part) and self._fits(part, hole):
                result.append((part, hole))
        return result

    def combine(self, mask: np.ndarray, reverse: np.ndarray) -> list:
        """Spojí světlé a tmavé kandidáty podle polohy a porovná rozměry."""
        candidates = self.detect(mask) + self.detect(reverse)
        rings = []
        circles = []
        # Přednost mají objekty s otvorem. Jeden střed započteme jen jednou.
        for outer, hole in candidates:
            if hole is None:
                continue
            (x, y), radius = cv2.minEnclosingCircle(outer)
            if any(hypot(x - u, y - v) < 0.6 * max(radius, r)
                   for u, v, r in circles):
                continue
            circles.append((x, y, radius))
            rings.append((outer, hole))

        # V sadě mají podložky podobnou velikost. Velká mince s barevným
        # středem může po prahování také obsahovat zdánlivý otvor.
        if len(rings) >= 3:
            typical = np.median([r for _, _, r in circles])
            for i, (_, _, radius) in enumerate(circles):
                if radius > 1.45 * typical:
                    rings[i] = (rings[i][0], None)

        for outer, hole in candidates:
            if hole is not None:
                continue
            (x, y), radius = cv2.minEnclosingCircle(outer)
            if all(hypot(x - u, y - v) >= 0.6 * max(radius, r)
                   for u, v, r in circles):
                circles.append((x, y, radius))
                rings.append((outer, None))
        return rings
