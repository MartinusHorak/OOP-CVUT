"""Počítání podložek. Spuštění bez argumentů zpracuje složku Data vedle skriptu."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from counter import WasherCounter
from detection import WasherDetector
from segmentation import AdaptiveSegmenter, OtsuSegmenter


BASE = Path(__file__).resolve().parent
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def find_images(source: Path) -> list[Path]:
    if not source.exists():
        raise FileNotFoundError(f"Cesta neexistuje: {source}")
    files = [source] if source.is_file() else sorted(source.iterdir())
    images = [p for p in files if p.is_file() and p.suffix.lower() in EXTENSIONS]
    if not images:
        raise ValueError(f"Nenalezen žádný podporovaný snímek v {source}.")
    return images


def load_counts(path: Path) -> dict[str, int]:
    """Načte ruční počty podle názvu souboru včetně přípony."""
    counts = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        separator = ";" if ";" in stream.readline() else ","
        stream.seek(0)
        reader = csv.DictReader(stream, delimiter=separator)
        if not {"soubor", "podlozky"}.issubset(reader.fieldnames or []):
            raise ValueError(f"V {path} chybí záhlaví soubor;podlozky.")
        for row in reader:
            name = (row["soubor"] or "").strip()
            count = (row["podlozky"] or "").strip()
            if not name or name in counts or not count.isdecimal():
                raise ValueError(f"Neplatný nebo duplicitní záznam v {path}, řádek {reader.line_num}.")
            counts[name] = int(count)
    return counts


def save_csv(path: Path, header: list[str], rows: list) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(header)
        writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
    images = find_images(args.source)
    # Při výběru jedné fotky hledáme referenci ve stejné složce jako fotku.
    reference = args.truth or images[0].parent / "pocty.csv"
    counts = load_counts(reference) if args.truth or reference.exists() else {}
    missing = [p.name for p in images if p.name not in counts]
    if missing:
        print("Chybí ruční počty pro", ", ".join(missing))
        print("Pro úplné vyhodnocení doplň", reference)

    methods = {}
    if args.method in ("otsu", "both"):
        methods["otsu"] = OtsuSegmenter()
    if args.method in ("adaptive", "both"):
        methods["adaptive"] = AdaptiveSegmenter(block_size=args.block_size, c=args.c)

    detector = WasherDetector()
    results = []
    summary = []
    for name, segmenter in methods.items():
        counter = WasherCounter(segmenter, detector, args.dark_background, args.channel)
        folder = args.output / name
        folder.mkdir(parents=True, exist_ok=True)
        errors = []

        for path in images:
            # Čtení přes NumPy podporuje také cesty s diakritikou ve Windows.
            data = np.fromfile(path, dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
            if image is None:
                raise ValueError(f"Nelze načíst snímek {path}.")

            number, marked, mask = counter.process(image)
            for label, result in [("detekce", marked), ("maska", mask)]:
                target = folder / f"{path.name}_{label}.png"
                cv2.imencode(".png", result)[1].tofile(target)

            expected = counts.get(path.name)
            error = None
            if expected is not None:
                error = abs(number - expected)
                errors.append(error)
            results.append([path.name, name, args.channel, number, expected, error])
            print(f"{name:9} | {path.name} | nalezeno {number}")

        # Souhrn počítáme jen pro úplně označenou sadu.
        total = len(images)
        if len(errors) == total:
            correct = errors.count(0)
            percent = 100 * correct / total
            mae = sum(errors) / total
            print(f"{name}: přesná shoda {correct}/{total} ({percent:.2f} %), MAE {mae:.3f} ks")
            summary.append([name, args.channel, total, total, correct,
                            f"{percent:.2f}".replace(".", ","), f"{mae:.3f}".replace(".", ",")])
        else:
            summary.append([name, args.channel, total, len(errors), "", "", ""])

    save_csv(args.output / "vysledky.csv",
             ["soubor", "metoda", "kanal", "nalezeno", "rucne", "absolutni_chyba"], results)
    save_csv(args.output / "porovnani.csv",
             ["metoda", "kanal", "snimku", "s_referenci", "spravne", "shoda_procent", "mae_ks"],
             summary)
    print("Výsledky jsou ve složce", args.output.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description="Detekce a počítání podložek z fotografií.")
    parser.add_argument("source", nargs="?", type=Path, default=BASE / "Data",
                        help="jedna fotografie nebo složka, výchozí Data")
    parser.add_argument("--method", choices=["otsu", "adaptive", "both"], default="both")
    parser.add_argument("--channel", choices=["gray", "lab-b", "auto"], default="auto",
                        help="auto podle sytosti, lab-b pro šedý kov na teplém podkladu, gray pro jasový kontrast")
    parser.add_argument("--truth", type=Path, help="ruční počty, výchozí pocty.csv vedle fotek")
    parser.add_argument("--output", type=Path, default=BASE / "Results" / "porovnani",
                        help="výstupní složka, výchozí Results/porovnani")
    parser.add_argument("--dark-background", action="store_true", help="obrátí kontrast")
    parser.add_argument("--block-size", type=int, default=101, help="lichá šířka okolí")
    parser.add_argument("--c", type=int, default=4, help="konstanta adaptivního prahu")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, cv2.error, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
