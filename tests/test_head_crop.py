import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import head_crop


class FakeCascade:
    def __init__(self, detections):
        self._detections = detections

    def empty(self):
        return False

    def detectMultiScale(self, gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)):
        return self._detections


class HeadCropTests(unittest.TestCase):
    def _encode(self, image):
        success, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(success)
        return encoded.tobytes()

    def test_returns_original_when_no_face_detected(self):
        image = np.zeros((120, 160, 3), dtype=np.uint8)
        image_bytes = self._encode(image)

        with patch.object(head_crop, "face_cascade", FakeCascade([])):
            result = head_crop.crop_head_from_bytes(image_bytes)

        self.assertEqual(result, image_bytes)

    def test_crops_below_detected_face(self):
        image = np.full((200, 240, 3), 255, dtype=np.uint8)
        image_bytes = self._encode(image)

        with patch.object(head_crop, "face_cascade", FakeCascade([(10, 20, 60, 40)])):
            result = head_crop.crop_head_from_bytes(image_bytes)

        decoded = cv2.imdecode(np.frombuffer(result, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape[0], 140)
        self.assertEqual(decoded.shape[1], 240)


if __name__ == "__main__":
    unittest.main()
