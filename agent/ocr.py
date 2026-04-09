"""
OCR Engine — macOS Vision framework for reading game screen text.

Uses Apple's Neural Engine via VNRecognizeTextRequest for fast,
GPU-accelerated OCR (~0.3s per frame vs 165s with PaddleOCR on CPU).

Falls back to PaddleOCR if not on macOS.
"""
import os
import re
import sys
import logging
import subprocess

logger = logging.getLogger(__name__)

# Path to compiled Vision OCR binary (relative to this file)
_VISION_BINARY = os.path.join(os.path.dirname(__file__), "bin", "vision_ocr")


def _vision_available():
    """Check if the macOS Vision OCR binary exists and is executable."""
    return sys.platform == "darwin" and os.path.isfile(_VISION_BINARY) and os.access(_VISION_BINARY, os.X_OK)


class OCREngine:
    """OCR engine. Uses macOS Vision framework (fast, GPU) with PaddleOCR fallback.

    Returns list of dicts: [{text, confidence, x, y}, ...]
    where (x, y) is the center of the detected text bounding box.
    """

    def __init__(self, lang: str = "en", ref_width: int = 1440, ref_height: int = 2560):
        self._ref_width = ref_width
        self._ref_height = ref_height
        self._use_vision = _vision_available()
        self._paddle_ocr = None
        self._cached_path = None
        self._cached_texts = None

        if self._use_vision:
            logger.info("OCR: using macOS Vision framework (Neural Engine)")
        else:
            logger.info("OCR: falling back to PaddleOCR (CPU)")
            self._init_paddle(lang)

    def _init_paddle(self, lang):
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        for name in ["ppocr", "paddle", "paddleocr", "paddlex"]:
            logging.getLogger(name).setLevel(logging.ERROR)
        from paddleocr import PaddleOCR
        self._paddle_ocr = PaddleOCR(lang=lang)

    def read_all(self, image_path: str) -> list:
        """Full-screen OCR. Returns cached results if same file (by mtime)."""
        try:
            mtime = os.path.getmtime(image_path)
        except OSError:
            mtime = None

        cache_key = f"{image_path}:{mtime}"
        if self._cached_path == cache_key and self._cached_texts is not None:
            return self._cached_texts

        if self._use_vision:
            self._cached_texts = self._run_vision(image_path)
        else:
            self._cached_texts = self._run_paddle(image_path)
        self._cached_path = cache_key
        return self._cached_texts

    def read_region(self, image_path: str, crop_box: tuple) -> list:
        """OCR a specific region. crop_box = (x1, y1, x2, y2) in pixels.

        Returns text dicts with coordinates adjusted to full-image space.
        """
        from PIL import Image
        img = Image.open(image_path)
        x1, y1, x2, y2 = crop_box
        cropped = img.crop((x1, y1, x2, y2))

        temp_path = "/tmp/4x_ocr_crop.png"
        cropped.save(temp_path)

        if self._use_vision:
            texts = self._run_vision(temp_path, img_width=x2 - x1, img_height=y2 - y1)
        else:
            texts = self._run_paddle(temp_path)

        for t in texts:
            t["x"] += x1
            t["y"] += y1
        return texts

    def _run_vision(self, image_path: str, img_width: int = None, img_height: int = None) -> list:
        """Run macOS Vision framework OCR via compiled binary.

        The binary outputs tab-separated lines:
            confidence\tx,y,w,h\ttext
        where x,y,w,h are in reference coordinates (1440x2560).
        Vision uses bottom-left origin with normalized coords, so
        the binary converts to pixel coords using ref dimensions.
        """
        try:
            result = subprocess.run(
                [_VISION_BINARY, image_path],
                capture_output=True, text=True, timeout=10,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            logger.error("Vision OCR failed: %s", e)
            return []

        if result.returncode != 0:
            logger.error("Vision OCR error: %s", result.stderr.strip())
            return []

        # Parse elapsed time from stderr
        for line in result.stderr.strip().splitlines():
            if "OCR time" in line:
                logger.debug("Vision %s", line.strip())

        texts = []
        w = img_width or self._ref_width
        h = img_height or self._ref_height

        for line in result.stdout.strip().splitlines():
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            try:
                confidence = float(parts[0])
                coords = parts[1].split(",")
                # Vision binary outputs: x, y (bottom-left origin), width, height
                # in reference resolution (1440x2560)
                bx = float(coords[0])
                by = float(coords[1])
                bw = float(coords[2])
                bh = float(coords[3])
                text = parts[2].strip()

                if confidence < 0.5 or not text:
                    continue

                # Convert from reference coords to actual image coords
                sx = w / self._ref_width
                sy = h / self._ref_height

                # Vision uses bottom-left origin — convert to top-left
                cx = int((bx + bw / 2) * sx)
                cy = int((h - (by + bh / 2) * sy))

                texts.append({
                    "text": text,
                    "confidence": round(confidence, 3),
                    "x": cx,
                    "y": cy,
                })
            except (ValueError, IndexError):
                continue

        return texts

    def _run_paddle(self, image_path: str) -> list:
        """Run PaddleOCR on an image file."""
        results = list(self._paddle_ocr.predict(image_path))
        texts = []
        for res in results:
            rec_texts = res.get("rec_texts", [])
            rec_scores = res.get("rec_scores", [])
            dt_polys = res.get("dt_polys", [])
            for i, (text, score) in enumerate(zip(rec_texts, rec_scores)):
                if score < 0.5 or not text.strip():
                    continue
                box = dt_polys[i] if i < len(dt_polys) else [[0, 0]] * 4
                cx = int((box[0][0] + box[2][0]) / 2)
                cy = int((box[0][1] + box[2][1]) / 2)
                texts.append({
                    "text": text.strip(),
                    "confidence": round(score, 3),
                    "x": cx,
                    "y": cy,
                })
        return texts
