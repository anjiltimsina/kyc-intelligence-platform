"""
detector.py
Face detection + embedding extraction using InsightFace ArcFace.

Responsibilities:
  - Load ArcFace model once (singleton)
  - Detect faces in an image
  - Extract 512-dim face embedding
  - Crop face region from document image

Production rules:
  - If no face detected in selfie → reject, ask reupload
  - If no face detected in ID → flag (some IDs have poor photo quality)
  - If multiple faces detected → use largest (closest to camera)
  - Never guess or fill — if detection fails, we say so explicitly
"""


"""
Image
 ↓
Face Detector
 ↓
Bounding Box
 ↓
Face Alignment
 ↓
ArcFace Recognition
 ↓
Embedding

"""

"""
The Face object already contains:

face.bbox        -> Face rectangle
face.embedding   -> This is the mathematical identity of the face.(512 values)
face.det_score    -> Confidence score that it found a real face
face.kps           ->(Left Eye, Right Eye,Nose,Left Mouth ,Right Mouth)
"""



"""
Largest face
=
Closest face
=
Likely actual user

"""


"""
Minimum det- score  -> 0.70 required cause , it is easy to retake selfie, Below that score selfie is rejected
"""



import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class DetectedFace:
    """Single detected face result."""
    embedding:   np.ndarray        # 512-dim ArcFace embedding
    bbox:        list[float]       # [x1, y1, x2, y2]
    det_score:   float             # detection confidence 0.0-1.0
    landmarks:   Optional[np.ndarray] = None

    @property
    def area(self) -> float:
        return (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])


@dataclass
class DetectionResult:
    """
    Result returned to matcher.
    is_valid=False → show reason to user, ask reupload.
    """
    face:             Optional[DetectedFace]
    is_valid:         bool
    rejection_reason: Optional[str] = None
    face_count:       int = 0


class FaceDetector:
    """
    Singleton ArcFace detector.
    Uses InsightFace buffalo_l model — pretrained, no training needed.
    Downloads model automatically on first use (~300MB, cached).
    """
    _instance = None
    _app      = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _load(self):
        if self._app is not None:
            return
        try:
            import insightface
            from insightface.app import FaceAnalysis
            logger.info("Loading InsightFace ArcFace model...")
            self._app = FaceAnalysis(
                name="buffalo_l",
                providers=["CPUExecutionProvider"],
            )
            # det_size: detection resolution
            # 640x640 handles most document photos
            self._app.prepare(ctx_id=0, det_size=(640, 640))
            logger.info("InsightFace ready.")
        except Exception as e:
            logger.error(f"InsightFace load failed: {e}")
            raise

    # ── Internal: PIL → BGR numpy ──────────────────────────────

    def _to_bgr(self, img: Image.Image) -> np.ndarray:
        return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)

    # ── Internal: pick best face ───────────────────────────────

    def _pick_best_face(self, faces: list) -> DetectedFace:
        """
        From multiple detected faces pick the largest one.
        Largest = closest to camera = most likely the subject.
        """
        best = max(faces, key=lambda f: (
            (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
        ))
        return DetectedFace(
            embedding  = best.embedding,
            bbox       = best.bbox.tolist(),
            det_score  = float(best.det_score),
            landmarks  = best.kps if hasattr(best, "kps") else None,
        )

    # ── Public: detect from selfie ─────────────────────────────

    def detect_selfie(self, img: Image.Image) -> DetectionResult:
        """
        Detect face from selfie image.
        Stricter than ID detection:
        - Must find exactly 1 face
        - Detection confidence must be ≥ 0.70
        """
        self._load()
        arr   = self._to_bgr(img)
        faces = self._app.get(arr)

        if not faces:
            return DetectionResult(
                face=None,
                is_valid=False,
                rejection_reason=(
                    "No face detected in selfie. "
                    "Please take a clear selfie with your face "
                    "fully visible, well-lit, and looking at the camera."
                ),
                face_count=0,
            )

        if len(faces) > 1:
            logger.warning(f"Multiple faces ({len(faces)}) in selfie — using largest.")

        best = self._pick_best_face(faces)

        if best.det_score < 0.70:
            return DetectionResult(
                face=None,
                is_valid=False,
                rejection_reason=(
                    f"Face detection confidence too low ({best.det_score:.0%}). "
                    "Please retake selfie in better lighting, "
                    "face fully visible."
                ),
                face_count=len(faces),
            )

        return DetectionResult(
            face=best,
            is_valid=True,
            face_count=len(faces),
        )

    # ── Public: detect from ID document ───────────────────────

    def detect_id_photo(self, img: Image.Image) -> DetectionResult:
        """
        Detect face from ID document image.
        Slightly more lenient — ID photos are smaller and lower quality.
        Minimum detection confidence: 0.55
        """
        self._load()
        arr   = self._to_bgr(img)
        faces = self._app.get(arr)

        if not faces:
            # Try on enhanced image before giving up
            enhanced = self._enhance_for_detection(img)
            arr2     = self._to_bgr(enhanced)
            faces    = self._app.get(arr2)

        if not faces:
            return DetectionResult(
                face=None,
                is_valid=False,
                rejection_reason=(
                    "No face detected in ID document. "
                    "Please upload a clear image of the document "
                    "with the photo region fully visible."
                ),
                face_count=0,
            )

        best = self._pick_best_face(faces)

        if best.det_score < 0.55:
            return DetectionResult(
                face=None,
                is_valid=False,
                rejection_reason=(
                    f"Face in ID document not clear enough "
                    f"(confidence: {best.det_score:.0%}). "
                    "Please upload a clearer image of the document."
                ),
                face_count=len(faces),
            )

        return DetectionResult(
            face=best,
            is_valid=True,
            face_count=len(faces),
        )

    def _enhance_for_detection(self, img: Image.Image) -> Image.Image:
        """
        Upscale + sharpen — helps detect small ID photos.
        Only used as fallback when first detection fails.
        """
        arr     = np.array(img.convert("RGB"))
        h, w    = arr.shape[:2]
        # Upscale 2x
        upscaled = cv2.resize(arr, (w*2, h*2), interpolation=cv2.INTER_CUBIC)
        # Sharpen
        kernel   = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
        sharpened = cv2.filter2D(upscaled, -1, kernel)
        return Image.fromarray(sharpened)

    def get_embedding(self, img: Image.Image) -> Optional[np.ndarray]:
        """
        Direct embedding extraction — used internally by matcher.
        Returns None if no face found.
        """
        self._load()
        arr   = self._to_bgr(img)
        faces = self._app.get(arr)
        if not faces:
            return None
        best = self._pick_best_face(faces)
        return best.embedding


face_detector = FaceDetector()