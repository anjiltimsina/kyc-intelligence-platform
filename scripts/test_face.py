"""
test_face.py
Test face match on real document photos.
Run: python scripts/test_face.py
"""

"""
I am testing the face recognition here and working fine man 

"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from PIL import Image
from app.ml.face.matcher import face_matcher, FaceMatchDecision


def test(selfie_path: str, id_path: str, label: str):
    print(f"\n{'='*55}")
    print(f"Test: {label}")

    selfie = Image.open(selfie_path).convert("RGB")
    id_img = Image.open(id_path).convert("RGB")

    result = face_matcher.match(selfie, id_img)

    if not result.is_valid:
        print(f"INVALID: {result.rejection_reason}")
        return

    print(f"Similarity score : {result.similarity_score:.4f}")
    print(f"Decision         : {result.decision.value.upper()}")
    print(f"Selfie det score : {result.selfie_det_score:.3f}")
    print(f"ID det score     : {result.id_det_score:.3f}")

    if result.decision == FaceMatchDecision.MATCH:
        print("→ VERIFIED: Face matches ID document")
    elif result.decision == FaceMatchDecision.LOW_CONFIDENCE:
        print("→ FLAG: Low confidence, needs manual review")
    else:
        print("→ REJECTED: Face does not match ID document")


if __name__ == "__main__":
    # Add your test image paths here
    test(
        selfie_path=r"D:\Fastapi KYC Verification\scripts\face_detection_testing_images\anjil_bhai.jpeg",
        id_path    =r"D:\Fastapi KYC Verification\scripts\face_detection_testing_images\anjil_citizenship.jpeg",
        label      ="same person test",
    )