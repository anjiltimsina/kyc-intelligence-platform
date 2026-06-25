"""
I Created this file inorder to check how the ocr is runing with the pancard image okay 
"""

from PIL import Image
from app.ml.ocr.extractor import ocr_extractor
from app.ml.ocr.parser import parse_document

def run(image_path: str):
    img = Image.open(image_path)

    ocr_result = ocr_extractor.extract_with_validation(
        img=img,
        doc_type="pan"
    )

    if not ocr_result.is_valid:
        print("Rejected:", ocr_result.rejection_reason)
        return

    parsed = parse_document(ocr_result.blocks)

    print(parsed.to_dict())


if __name__ == "__main__":
    run(r"D:\Fastapi KYC Verification\app\ml\ocr\pancard.jpg")