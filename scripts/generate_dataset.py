import os
import random 
import json
from pathlib import Path
from PIL import Image
from tqdm import tqdm

from fake_data import generate_person
from document_templates import (
    build_citizenship_card, build_pan_card, build_driving_license
)
from tamper_engine import apply_random_tamper
from augmentation import augment

# ── Config ────────────────────────────────────────────
SAMPLES_PER_CLASS = 300
OUTPUT_DIR = Path("D:/Fastapi KYC Verification/data/synthetic")
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

DOC_BUILDERS = {
    "citizenship": build_citizenship_card,
    "pan":         build_pan_card,
    "license":     build_driving_license,
}
CLASSES = ["clean", "tampered"]


# ── Helpers ───────────────────────────────────────────
def save_samples(samples: list, output_dir: Path, label: str, doc_type: str) -> list:
    manifest = []
    for i, img in enumerate(samples):
        try:
            if not isinstance(img, Image.Image):
                print(f"  [SKIP] sample {i} is not a PIL Image: {type(img)}")
                continue

            if img.mode != "RGB":
                img = img.convert("RGB")

            filename = f"{doc_type}_{label}_{i:04d}.jpg"
            filepath = output_dir / filename
            img.save(filepath, format="JPEG", quality=92)
            manifest.append({
                "file":     str(filepath),
                "label":    label,
                "doc_type": doc_type,
            })

        except Exception as e:
            print(f"  [ERROR] saving sample {i}: {e}")

    return manifest


# ── Main ──────────────────────────────────────────────
def main():
    manifest = []
    total_saved = 0

    for doc_type, builder in DOC_BUILDERS.items():
        print(f"\n{'='*50}")
        print(f"  Generating: {doc_type.upper()}")
        print(f"{'='*50}")

        for cls in CLASSES:
            out_dir = OUTPUT_DIR / doc_type / cls
            out_dir.mkdir(parents=True, exist_ok=True)

            samples  = []
            errors   = 0

            with tqdm(total=SAMPLES_PER_CLASS, desc=f"  {cls:8s}", unit="img") as pbar:
                for i in range(SAMPLES_PER_CLASS):
                    try:
                        person = generate_person()
                        img    = builder(person)

                        if img is None:
                            errors += 1
                            pbar.update(1)
                            continue

                        if cls == "tampered":
                            img = apply_random_tamper(img)
                            if img is None:
                                errors += 1
                                pbar.update(1)
                                continue

                        img = augment(img)
                        if img is None:
                            errors += 1
                            pbar.update(1)
                            continue

                        samples.append(img)

                    except Exception as e:
                        errors += 1
                        print(f"\n  [ERROR] sample {i}: {e}")
                        import traceback
                        traceback.print_exc()
                        pbar.upate(1)

                    pbar.update(1)

            print(f"  Collected : {len(samples)}/{SAMPLES_PER_CLASS}  (errors: {errors})")

            entries = save_samples(samples, out_dir, cls, doc_type)
            manifest.extend(entries)
            total_saved += len(entries)

            print(f"  Saved     : {len(entries)} images → {out_dir}")

    # ── Save manifest ──────────────────────────────────
    manifest_path = OUTPUT_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # ── Summary ────────────────────────────────────────
    print(f"\n{'='*50}")
    print(f"  DONE — Total saved: {total_saved}")
    print(f"  Manifest: {manifest_path}")
    print(f"{'='*50}")
    print("\n  Dataset structure:")
    for doc_type in DOC_BUILDERS:
        for cls in CLASSES:
            count = len(list((OUTPUT_DIR / doc_type / cls).glob("*.jpg")))
            print(f"    data/synthetic/{doc_type}/{cls}/  →  {count} images")
    print(f"\n  Collected : {len(samples)}/{SAMPLES_PER_CLASS}  (errors: {errors})")

if __name__ == "__main__":
    main()