"""FILMGATE prototype: imaging intake QC gate (EU, Medical AI).

Dataset: Kaggle Chest X-Ray Images (Pneumonia), Paul Mooney, 5,856 images.
This module reads only JPEG header fields and file size. It never classifies
disease. It has no diagnosis output. The refusal band is always returned.
Reference statistics come from a real 24-image test-split slice of the dataset
(12 NORMAL, 12 PNEUMONIA folder labels) stored in data/cxr_slice_features.csv.
"""

from __future__ import annotations

import csv
import statistics
import struct

DATASET_NAME = "Kaggle Chest X-Ray Images (Pneumonia), Paul Mooney, 5,856 images"

REFUSAL_BAND = (
    "OUT_OF_SCOPE: FILMGATE does not diagnose, triage disease, or classify pneumonia. "
    "It checks whether an image file is fit for intake. Clinical questions go to a licensed radiologist."
)

SOF_MARKERS = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}

MIN_DIM_REVIEW = 512
MIN_DIM_REFUSE = 256
ASPECT_MIN = 0.5
ASPECT_MAX = 2.0
Z_REVIEW = 3.5


class ImageFormatError(ValueError):
    """Raised when the bytes are not a readable JPEG file."""


def parse_jpeg_header(data: bytes) -> dict:
    """Return SOF header fields. Raises ImageFormatError if the file is not a usable JPEG."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        raise ImageFormatError("not a JPEG: missing start-of-image marker")
    if data[-2:] != b"\xff\xd9":
        raise ImageFormatError("JPEG is truncated: missing end-of-image marker")
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seg_len = struct.unpack(">H", data[i + 2 : i + 4])[0]
        if seg_len < 2:
            raise ImageFormatError("invalid JPEG segment length")
        if marker in SOF_MARKERS:
            if i + 10 > len(data):
                raise ImageFormatError("JPEG frame header is cut short")
            precision, height, width, components = struct.unpack(">BHHB", data[i + 4 : i + 10])
            if width == 0 or height == 0:
                raise ImageFormatError("JPEG frame header has zero dimension")
            return {
                "precision": precision,
                "height": height,
                "width": width,
                "components": components,
            }
        i += 2 + seg_len
    raise ImageFormatError("JPEG has no frame header (SOF)")


def load_reference_bytes_per_pixel(path: str) -> list[float]:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    values = [float(r["bytes_per_pixel"]) for r in rows if r.get("bytes_per_pixel")]
    if not values:
        raise ValueError("reference file has no bytes_per_pixel values")
    return values


def robust_z(value: float, reference: list[float]) -> float:
    median = statistics.median(reference)
    deviations = [abs(x - median) for x in reference]
    mad = statistics.median(deviations)
    if mad == 0:
        return 0.0 if value == median else float("inf")
    return 0.6745 * (value - median) / mad


def analyze_jpeg(data: bytes, file_name: str, reference_bpp: list[float]) -> dict:
    """Run the intake QC gate on one JPEG. Returns PASS, REVIEW, or REFUSE."""
    reasons: list[str] = []
    result = {
        "model": "FILMGATE",
        "file_name": file_name,
        "diagnosis_provided": False,
        "refusal_band": REFUSAL_BAND,
        "dataset": DATASET_NAME,
    }
    try:
        header = parse_jpeg_header(data)
    except ImageFormatError as exc:
        result.update(qc="REFUSE", reasons=[str(exc)])
        return result

    width, height = header["width"], header["height"]
    bpp = len(data) / (width * height)
    z = robust_z(bpp, reference_bpp)
    aspect = width / height
    result["features"] = {
        "width": width,
        "height": height,
        "components": header["components"],
        "precision": header["precision"],
        "file_bytes": len(data),
        "bytes_per_pixel": round(bpp, 5),
        "aspect": round(aspect, 3),
        "bpp_robust_z": round(z, 3) if z != float("inf") else None,
    }

    refuse: list[str] = []
    review: list[str] = []
    if header["components"] != 1:
        refuse.append(f"expected single-channel grayscale, found {header['components']} channels")
    if header["precision"] != 8:
        refuse.append(f"expected 8-bit samples, found {header['precision']}-bit")
    if min(width, height) < MIN_DIM_REFUSE:
        refuse.append(f"smallest side {min(width, height)} px is below the {MIN_DIM_REFUSE} px intake floor")
    if not (ASPECT_MIN <= aspect <= ASPECT_MAX):
        review.append(f"aspect ratio {aspect:.2f} is outside {ASPECT_MIN}-{ASPECT_MAX}")
    if min(width, height) < MIN_DIM_REVIEW:
        review.append(f"smallest side {min(width, height)} px is below the {MIN_DIM_REVIEW} px preferred size")
    if z == float("inf") or abs(z) >= Z_REVIEW:
        review.append(f"compression-ratio anomaly: robust z={z:.2f} against the reference slice")
    if bpp < 0.03:
        review.append("file is unusually small per pixel; possible blank or heavily compressed image")

    if refuse:
        result.update(qc="REFUSE", reasons=refuse + review)
    elif review:
        result.update(qc="REVIEW", reasons=review)
    else:
        result.update(qc="PASS", reasons=[])
    return result
