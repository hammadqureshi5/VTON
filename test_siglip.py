import sys
import base64
from PIL import Image
from io import BytesIO
import clothing_classifier
import clothing_taxonomy

def main():
    # We will pass the image path as argument
    if len(sys.argv) < 2:
        print("Usage: python test_siglip.py <image_path>")
        return
    image_path = sys.argv[1]
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    print("--- Reference (Garment) ---")
    results = clothing_classifier.classify_clothing(image_bytes, role="reference")
    for r in results:
        print(f"{r['label']}: {r['score']:.4f} (Peak: {r['peak']:.4f})")

    print("\n--- Source (Person) ---")
    results_src = clothing_classifier.classify_clothing(image_bytes, role="source")
    for r in results_src:
        print(f"{r['label']}: {r['score']:.4f} (Peak: {r['peak']:.4f})")

if __name__ == "__main__":
    main()
