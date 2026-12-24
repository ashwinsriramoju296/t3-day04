import os
import struct
import unittest

from t3d4 import filmgate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "data", "cxr_slice_features.csv")


def synthetic_jpeg(width=1024, height=1024, components=1, precision=8, pad=90000):
    """Build a synthetic JPEG-shaped byte string for tests. No real pixel data."""
    sof_body = struct.pack(">BHHB", precision, height, width, components) + b"\x01\x01\x11\x00"
    sof = b"\xff\xc0" + struct.pack(">H", len(sof_body) + 2) + sof_body
    filler = b"\x00" * pad
    return b"\xff\xd8" + sof + b"\xff\xda" + filler + b"\xff\xd9"


class FilmGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = filmgate.load_reference_bytes_per_pixel(REF)

    def test_reference_slice_has_24_real_images(self):
        self.assertEqual(len(self.reference), 24)
        self.assertTrue(all(v > 0 for v in self.reference))

    def test_clean_synthetic_image_passes(self):
        # 1024x1024 with about 100k bytes gives bpp ~0.095, inside the real reference range.
        data = synthetic_jpeg(pad=90000)
        result = filmgate.analyze_jpeg(data, "synthetic_ok.jpeg", self.reference)
        self.assertEqual(result["qc"], "PASS")
        self.assertFalse(result["diagnosis_provided"])
        self.assertIn("OUT_OF_SCOPE", result["refusal_band"])

    def test_refusal_band_always_present(self):
        for data in [b"not a jpeg", synthetic_jpeg(components=3), synthetic_jpeg(precision=16)]:
            result = filmgate.analyze_jpeg(data, "synthetic_bad.jpeg", self.reference)
            self.assertEqual(result["qc"], "REFUSE")
            self.assertIn("does not diagnose", result["refusal_band"].lower())
            self.assertFalse(result["diagnosis_provided"])

    def test_truncated_file_is_refused(self):
        data = synthetic_jpeg()[:-2]
        result = filmgate.analyze_jpeg(data, "synthetic_cut.jpeg", self.reference)
        self.assertEqual(result["qc"], "REFUSE")
        self.assertIn("truncated", result["reasons"][0])

    def test_small_and_anomalous_images_go_to_review(self):
        small = filmgate.analyze_jpeg(
            synthetic_jpeg(width=300, height=300, pad=9000), "synthetic_small.jpeg", self.reference
        )
        self.assertEqual(small["qc"], "REVIEW")
        dense = filmgate.analyze_jpeg(
            synthetic_jpeg(width=800, height=800, pad=300000), "synthetic_dense.jpeg", self.reference
        )
        self.assertEqual(dense["qc"], "REVIEW")

    def test_direct_parse_errors(self):
        with self.assertRaises(filmgate.ImageFormatError):
            filmgate.parse_jpeg_header(b"")
        with self.assertRaises(filmgate.ImageFormatError):
            filmgate.parse_jpeg_header(b"\xff\xd8\xff\xd9")


if __name__ == "__main__":
    unittest.main()
