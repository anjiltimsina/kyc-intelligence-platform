"""
extractor.py
Wraps PaddleOCR. Takes a PIL image, returns a validated OCRResult.

Design principles:
  - NEVER fabricate or fill missing fields. Missing = rejection.
  - Confidence is computed per-field, not as a naive block average.
  - Two-pass: raw → validate → preprocess → validate → reject with reason.
  - OCRBlock carries spatial metadata for layout-aware parsing.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Thresholds
# ─────────────────────────────────────────────────────────────────────────────

# A single block below this is discarded outright.
MIN_BLOCK_CONFIDENCE: float = 0.45

# If the page-level weighted average is below this, fail immediately.
MIN_PAGE_CONFIDENCE: float = 0.68

# Minimum blocks to consider the image readable at all.
MIN_BLOCKS_REQUIRED: int = 6

# Critical fields that MUST be present for each document type.
# Only include fields that actually appear on the physical document.
REQUIRED_FIELDS: dict[str, list[str]] = {
    "citizenship": [
        "document_number",  # Certificate No.
        "full_name",
        "dob",
        "gender",
        "birth_place",
        "permanent_address",
    ],
    "pan": [
        "document_number",  # 9-digit PAN
        "full_name",
        "dob",
        "father_name",
        "address",
    ],
    "license": [
        # DL No is often blank on sample cards — we do NOT require it
        # to avoid rejecting valid uploads. Adjust per your issuer rules.
        "blood_group",
        "address",
        "license_office",
        "issue_date",
        "expiry_date",
        "category",
    ],
}

# Per-field minimum confidence.  Higher for identity-critical numbers.
FIELD_MIN_CONFIDENCE: dict[str, float] = {
    "document_number": 0.88,   # citizenship cert no / PAN / DL no
    "dob":             0.82,
    "full_name":       0.78,
    "father_name":     0.72,
    "gender":          0.75,
    "blood_group":     0.80,
    "address":         0.65,
    "permanent_address": 0.65,
    "birth_place":     0.65,
    "license_office":  0.68,
    "issue_date":      0.82,
    "expiry_date":     0.82,
    "category":        0.72,
}


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class OCRBlock:
    """
    One detected text region from PaddleOCR.

    bbox layout (clockwise from top-left):
        [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
    """
    text:       str
    confidence: float
    bbox:       list[list[float]]

    # ── spatial helpers ──────────────────────────────────────────────────────

    @property
    def x(self) -> float:
        """Left edge."""
        return self.bbox[0][0]

    @property
    def y(self) -> float:
        """Top edge."""
        return self.bbox[0][1]

    @property
    def x2(self) -> float:
        """Right edge."""
        return self.bbox[1][0]

    @property
    def y2(self) -> float:
        """Bottom edge."""
        return self.bbox[2][1]

    @property
    def width(self) -> float:
        return self.x2 - self.x

    @property
    def height(self) -> float:
        return self.y2 - self.y

    @property
    def center_x(self) -> float:
        return (self.x + self.x2) / 2

    @property
    def center_y(self) -> float:
        return (self.y + self.y2) / 2

    @property
    def area(self) -> float:
        return self.width * self.height

    def __repr__(self) -> str:
        return f"OCRBlock({self.text!r}, conf={self.confidence:.2f})"


@dataclass
class FieldConfidence:
    """
    Confidence record for a single parsed field.

    Components
    ----------
    ocr_score:
        Mean OCR engine confidence of the blocks that yielded the value.
    layout_score:
        How reliably the value was located (label→value proximity, etc.).
        1.0 = regex match on raw text (highest), 0.7 = spatial fallback.
    final_score:
        ocr_score * layout_score  — used for threshold checks.
    """
    field_name:   str
    raw_value:    str
    ocr_score:    float     # [0, 1]  — from OCR engine
    layout_score: float     # [0, 1]  — from extraction method
    final_score:  float     # ocr_score × layout_score

    @classmethod
    def make(
        cls,
        field_name:   str,
        raw_value:    str,
        blocks:       list[OCRBlock],
        layout_score: float,
    ) -> "FieldConfidence":
        ocr = (
            sum(b.confidence for b in blocks) / len(blocks)
            if blocks else 0.0
        )
        return cls(
            field_name=field_name,
            raw_value=raw_value,
            ocr_score=round(ocr, 4),
            layout_score=round(layout_score, 4),
            final_score=round(ocr * layout_score, 4),
        )


@dataclass
class OCRResult:
    """
    Full OCR extraction result.

    is_valid = False  →  caller must ask user to re-upload.
                         NEVER fill or guess missing fields.
    """
    blocks:             list[OCRBlock]
    is_valid:           bool
    rejection_reason:   Optional[str]        = None
    missing_fields:     list[str]            = field(default_factory=list)
    low_conf_fields:    list[FieldConfidence] = field(default_factory=list)
    page_confidence:    float                = 0.0   # weighted page average
    field_confidences:  dict[str, FieldConfidence] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# OCRExtractor
# ─────────────────────────────────────────────────────────────────────────────

class OCRExtractor:
    """
    Singleton wrapper around PaddleOCR.

    Public API
    ----------
    extract(img)                        → list[OCRBlock]
    extract_with_validation(img, type)  → OCRResult
    extract_text_only(img)              → str
    """

    _instance = None
    _ocr      = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    # ── Model loading ────────────────────────────────────────────────────────

    def _load(self) -> None:
        if self._ocr is not None:
            return
        try:
            from paddleocr import PaddleOCR
            from app.core.config import settings

            logger.info("Loading PaddleOCR model …")
            self._ocr = PaddleOCR(
                use_angle_cls=True,
                lang="en",
                
            )
            logger.info("PaddleOCR ready.")
        except Exception as exc:
            logger.error("Failed to load PaddleOCR: %s", exc)
            raise

    # ── Public methods ───────────────────────────────────────────────────────

    def extract(self, img: Image.Image) -> list[OCRBlock]:
        """
        Raw pass: return all blocks above MIN_BLOCK_CONFIDENCE,
        sorted top-to-bottom (15 px row buckets), left-to-right.
        """
        self._load()
        arr     = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        results = self._ocr.ocr(arr, cls=True)

        blocks: list[OCRBlock] = []
        if not results or not results[0]:
            return blocks

        for line in results[0]:
            bbox, (text, conf) = line
            text = text.strip()
            if not text or conf < MIN_BLOCK_CONFIDENCE:
                continue
            blocks.append(OCRBlock(text=text, confidence=float(conf), bbox=bbox))

        # Stable row-then-column sort using 15 px buckets
        blocks.sort(key=lambda b: (round(b.y / 15) * 15, b.x))
        return blocks

    def extract_with_validation(
        self,
        img:      Image.Image,
        doc_type: str,
        retry:    bool = True,
    ) -> OCRResult:
        """
        Two-pass extraction with strict validation.

        Pass 1 → raw image.
        Pass 2 → preprocessed image (only if pass 1 fails).
        If both fail → return best result with rejection_reason set.
        NEVER fills or guesses missing fields.
        """
        blocks = self.extract(img)
        result = self._validate(blocks, doc_type)
        if result.is_valid:
            return result

        if not retry:
            logger.warning("OCR rejected [%s]: %s", doc_type, result.rejection_reason)
            return result

        logger.info("Pass 1 failed — retrying with preprocessed image …")
        blocks2 = self.extract(self._preprocess(img))
        result2 = self._validate(blocks2, doc_type)

        if result2.is_valid:
            logger.info("Pass 2 succeeded.")
            return result2

        # Neither pass succeeded — return whichever had better page confidence.
        best = result2 if result2.page_confidence > result.page_confidence else result
        logger.warning(
            "Both passes failed [%s]. Returning best (conf=%.2f): %s",
            doc_type, best.page_confidence, best.rejection_reason,
        )
        return best

    def extract_text_only(self, img: Image.Image) -> str:
        """Convenience: full page text as a single string."""
        return " ".join(b.text for b in self.extract(img))

    # ── Validation ───────────────────────────────────────────────────────────

    def _validate(self, blocks: list[OCRBlock], doc_type: str) -> OCRResult:
        """
        Three-stage gate:
          1. Enough blocks?
          2. Page-level weighted confidence acceptable?
          3. All required fields present AND above per-field threshold?
        """

        # ── Gate 1: minimum block count ──────────────────────────────────────
        if len(blocks) < MIN_BLOCKS_REQUIRED:
            return OCRResult(
                blocks=blocks,
                is_valid=False,
                rejection_reason=(
                    f"Only {len(blocks)} text regions detected "
                    f"(need ≥ {MIN_BLOCKS_REQUIRED}). "
                    "Upload a clearer, well-lit image."
                ),
            )

        # ── Gate 2: page confidence (area-weighted) ──────────────────────────
        # Larger blocks (more ink) carry more weight.
        total_area   = sum(b.area for b in blocks) or 1.0
        page_conf    = sum(b.confidence * b.area for b in blocks) / total_area

        if page_conf < MIN_PAGE_CONFIDENCE:
            return OCRResult(
                blocks=blocks,
                is_valid=False,
                rejection_reason=(
                    f"Page OCR confidence {page_conf:.0%} is below the "
                    f"{MIN_PAGE_CONFIDENCE:.0%} threshold. "
                    "Upload a sharper, evenly-lit image."
                ),
                page_confidence=round(page_conf, 4),
            )

        # ── Gate 3: required field presence + per-field confidence ────────────
        required = REQUIRED_FIELDS.get(doc_type, [])
        all_text  = " ".join(b.text.lower() for b in blocks)

        missing:   list[str]             = []
        low_conf:  list[FieldConfidence] = []
        fc_map:    dict[str, FieldConfidence] = {}

        for field_name in required:
            # keyword probe (label or value heuristic)
            probe = field_name.replace("_", " ").lower()

            # Find blocks that plausibly carry this field's label or value.
            candidate_blocks = [
                b for b in blocks
                if probe in b.text.lower() or field_name in b.text.lower()
            ]

            if not candidate_blocks:
                # Field completely absent from the page.
                missing.append(field_name)
                continue

            # Per-field OCR confidence = min of candidate blocks.
            # We use min (not mean) because a single blurry digit in a
            # document number can corrupt the whole value.
            worst_conf  = min(b.confidence for b in candidate_blocks)
            fc = FieldConfidence.make(
                field_name=field_name,
                raw_value="<detected>",
                blocks=candidate_blocks,
                layout_score=1.0,  # label probe is exact — full layout score
            )
            # Override final_score to use worst-block logic.
            fc = FieldConfidence(
                field_name=fc.field_name,
                raw_value=fc.raw_value,
                ocr_score=worst_conf,
                layout_score=fc.layout_score,
                final_score=round(worst_conf * fc.layout_score, 4),
            )
            fc_map[field_name] = fc

            threshold = FIELD_MIN_CONFIDENCE.get(field_name, 0.65)
            if fc.final_score < threshold:
                low_conf.append(fc)

        if missing:
            return OCRResult(
                blocks=blocks,
                is_valid=False,
                rejection_reason=(
                    f"Required fields not found: {', '.join(missing)}. "
                    "Upload a clearer image."
                ),
                missing_fields=missing,
                page_confidence=round(page_conf, 4),
                field_confidences=fc_map,
            )

        if low_conf:
            details = ", ".join(
                f"{fc.field_name} ({fc.final_score:.0%})"
                for fc in low_conf
            )
            return OCRResult(
                blocks=blocks,
                is_valid=False,
                rejection_reason=(
                    f"Low confidence on critical fields: {details}. "
                    "Upload a sharper image."
                ),
                low_conf_fields=low_conf,
                page_confidence=round(page_conf, 4),
                field_confidences=fc_map,
            )

        return OCRResult(
            blocks=blocks,
            is_valid=True,
            page_confidence=round(page_conf, 4),
            field_confidences=fc_map,
        )

    # ── Image pre-processing ─────────────────────────────────────────────────

    def _preprocess(self, img: Image.Image) -> Image.Image:
        """
        Enhance a low-quality scan for a second OCR pass.

        Pipeline
        --------
        1. Convert to grayscale.
        2. Denoise (fast non-local means, h=10).
        3. CLAHE contrast normalisation — handles uneven lighting.
        4. Adaptive threshold — binarise.
        5. Deskew (minAreaRect angle correction).
        """
        arr  = np.array(img.convert("RGB"))
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

        # Denoise
        gray = cv2.fastNlMeansDenoising(gray, h=10)

        # CLAHE — better than simple equalizeHist for documents with shadows
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray  = clahe.apply(gray)

        # Adaptive binarisation
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,
            C=10,
        )

        # Deskew
        coords = np.column_stack(np.where(binary > 0))
        if coords.shape[0] > 0:
            angle = cv2.minAreaRect(coords)[-1]
            angle = -(90 + angle) if angle < -45 else -angle
            if abs(angle) > 0.5:
                h, w   = binary.shape
                M      = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
                binary = cv2.warpAffine(
                    binary, M, (w, h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                )

        return Image.fromarray(binary)


# Module-level singleton
ocr_extractor = OCRExtractor()