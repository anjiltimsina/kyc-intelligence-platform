"""
matcher.py
Face similarity scoring between selfie and ID document photo.

Production decision thresholds (tuned for ArcFace buffalo_l):
  ≥ 0.40  → MATCH        (verified)
  0.30-0.40 → LOW_CONFIDENCE (flag for manual review)
  < 0.30  → NO_MATCH     (reject — different person)

Why these thresholds?
ArcFace cosine similarity is NOT the same as percentage.
0.40 cosine similarity on ArcFace = ~99.5% same-person probability.
These values are from the InsightFace benchmark papers.
"""


"""
>>>>>> Complete system architecture for face recognition and the preview

Selfie
   │
   ▼
 detector.py
   │
   ▼
512-D Embedding A

ID Photo
   │
   ▼
 detector.py
   │
   ▼
512-D Embedding B

        │
        ▼
 matcher.py
        │
        ▼
 Cosine Similarity
        │
        ▼
 MATCH / REVIEW / REJECT

"""

# In System exact workflow
"""
Selfie
   ↓
Face Detector
   ↓
Landmarks
   ↓
Face Alignment
   ↓
ArcFace (w600k_r50.onnx)
   ↓
512-D Embedding A


ID Photo
   ↓
Face Detector
   ↓
Landmarks
   ↓
Face Alignment
   ↓
ArcFace (w600k_r50.onnx)
   ↓
512-D Embedding B


Embedding A
      vs
Embedding B
   ↓
Cosine Similarity
   ↓
0.84
   ↓
MATCH

"""


import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
from PIL import Image

from app.ml.face.detector import face_detector, DetectionResult

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Thresholds
# ─────────────────────────────────────────────

THRESHOLD_MATCH          = 0.40   # verified same person
THRESHOLD_LOW_CONFIDENCE = 0.30   # borderline — flag for review
# below 0.30 = NO_MATCH


class FaceMatchDecision(str, Enum):
    MATCH          = "match"
    LOW_CONFIDENCE = "low_confidence"
    NO_MATCH       = "no_match"


# ─────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────

@dataclass
class FaceMatchResult:
    """
    Complete face match result.
    Passed directly into the risk scoring engine.
    """
    decision:              FaceMatchDecision
    similarity_score:      float              # cosine similarity 0.0-1.0
    is_valid:              bool               # False = detection failed
    rejection_reason:      Optional[str]      # shown to user if is_valid=False

    # Detection metadata
    selfie_det_score:      float = 0.0        # face detection confidence in selfie
    id_det_score:          float = 0.0        # face detection confidence in ID
    selfie_face_count:     int   = 0
    id_face_count:         int   = 0

    @property
    def is_match(self) -> bool:
        return self.decision == FaceMatchDecision.MATCH

    @property
    def needs_review(self) -> bool:
        return self.decision == FaceMatchDecision.LOW_CONFIDENCE

    def to_dict(self) -> dict:
        return {
            "decision":          self.decision.value,
            "similarity_score":  round(self.similarity_score, 4),
            "is_valid":          self.is_valid,
            "rejection_reason":  self.rejection_reason,
            "selfie_det_score":  round(self.selfie_det_score, 4),
            "id_det_score":      round(self.id_det_score, 4),
            "thresholds": {
                "match":          THRESHOLD_MATCH,
                "low_confidence": THRESHOLD_LOW_CONFIDENCE,
            },
        }


# ─────────────────────────────────────────────
# Matcher
# ─────────────────────────────────────────────

class FaceMatcher:
    """
    Orchestrates detection + similarity scoring.

    Usage:
        result = face_matcher.match(selfie_img, id_img)
        if not result.is_valid:
            return {"error": result.rejection_reason}
        if result.decision == FaceMatchDecision.NO_MATCH:
            return {"decision": "rejected", "reason": "face mismatch"}
    """

    def match(
        self,
        selfie_img: Image.Image,
        id_img:     Image.Image,
    ) -> FaceMatchResult:
        """
        Full face match pipeline.

        Steps:
          1. Detect + embed selfie face
          2. Detect + embed ID face
          3. Compute cosine similarity
          4. Apply decision thresholds
        """

        # ── Step 1: selfie ────────────────────────────────────
        selfie_result = face_detector.detect_selfie(selfie_img)

        if not selfie_result.is_valid:
            return FaceMatchResult(
                decision=FaceMatchDecision.NO_MATCH,
                similarity_score=0.0,
                is_valid=False,
                rejection_reason=selfie_result.rejection_reason,
                selfie_face_count=selfie_result.face_count,
            )

        # ── Step 2: ID document ───────────────────────────────
        id_result = face_detector.detect_id_photo(id_img)

        if not id_result.is_valid:
            return FaceMatchResult(
                decision=FaceMatchDecision.NO_MATCH,
                similarity_score=0.0,
                is_valid=False,
                rejection_reason=id_result.rejection_reason,
                selfie_det_score=selfie_result.face.det_score,
                selfie_face_count=selfie_result.face_count,
                id_face_count=id_result.face_count,
            )

        # ── Step 3: cosine similarity ─────────────────────────
        similarity = self._cosine_similarity(
            selfie_result.face.embedding,
            id_result.face.embedding,
        )

        logger.info(
            f"Face match: similarity={similarity:.4f} "
            f"selfie_det={selfie_result.face.det_score:.2f} "
            f"id_det={id_result.face.det_score:.2f}"
        )

        # ── Step 4: decision ──────────────────────────────────
        decision = self._apply_threshold(similarity)

        return FaceMatchResult(
            decision=decision,
            similarity_score=float(similarity),
            is_valid=True,
            rejection_reason=None,
            selfie_det_score=selfie_result.face.det_score,
            id_det_score=id_result.face.det_score,
            selfie_face_count=selfie_result.face_count,
            id_face_count=id_result.face_count,
        )

    def _cosine_similarity(
        self,
        emb1: np.ndarray,
        emb2: np.ndarray,
    ) -> float:
        """
        Cosine similarity between two ArcFace embeddings.
        Both embeddings are L2-normalized by InsightFace,
        so dot product = cosine similarity directly.
        Result range: -1.0 to 1.0 (real faces: 0.0 to 1.0)
        """
        emb1 = emb1 / (np.linalg.norm(emb1) + 1e-9)
        emb2 = emb2 / (np.linalg.norm(emb2) + 1e-9)
        similarity = float(np.dot(emb1, emb2))
        # Clip to [0, 1] — negative similarity = definitely different person
        return max(0.0, similarity)

    def _apply_threshold(self, similarity: float) -> FaceMatchDecision:
        if similarity >= THRESHOLD_MATCH:
            return FaceMatchDecision.MATCH
        elif similarity >= THRESHOLD_LOW_CONFIDENCE:
            return FaceMatchDecision.LOW_CONFIDENCE
        else:
            return FaceMatchDecision.NO_MATCH


face_matcher = FaceMatcher()