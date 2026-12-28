"""Predict whether a railway track image is defective or non-defective."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model

IMAGE_SIZE = (120, 120)
CLASS_NAMES = {0: "Defective", 1: "Non defective"}


def predict_image(image_path: Path, model_path: Path) -> tuple[str, float]:
    model = load_model(model_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    image = cv2.resize(image, IMAGE_SIZE)
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)

    probabilities = model.predict(image, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))
    return CLASS_NAMES[predicted_index], float(probabilities[predicted_index])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a railway track image")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "models"
        / "railway_track_fault_detection_cnn.keras",
        help="Path to the trained Keras model",
    )
    args = parser.parse_args()

    label, confidence = predict_image(args.image, args.model)
    print(f"Prediction: {label}")
    print(f"Model score: {confidence:.2%}")
    print("Note: Academic prototype only; not for operational railway safety decisions.")


if __name__ == "__main__":
    main()
