# import logging

# import cv2
# import numpy as np
# import os

# log = logging.getLogger(__name__)

# def _load_face_cascade():
#     candidate = os.path.join(os.path.dirname(__file__), "haarcascade_frontalface_default.xml")
#     cascade = cv2.CascadeClassifier(str(candidate))
#     return cascade

# face_cascade = _load_face_cascade()


# def crop_head_from_bytes(image_bytes: bytes) -> bytes:
#     """Crop the image from the bottom of the detected face down; otherwise return original."""
#     if face_cascade.empty():
#         log.warning("Face cascade not loaded; skipping crop.")
#         return image_bytes

#     try:
#         np_arr = np.frombuffer(image_bytes, np.uint8)
#         orig_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

#         if orig_img is None:
#             log.warning("Could not decode image bytes.")
#             return image_bytes

#         gray = cv2.cvtColor(orig_img, cv2.COLOR_BGR2GRAY)
        
#         # Detect faces
#         faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

#         if len(faces) == 0:
#             log.info("No face detected; skipping crop.")
#             return image_bytes

#         # Find the largest face by area
#         largest_area = 0
#         best_face = None
#         for (x, y, w, h) in faces:
#             area = w * h
#             if area > largest_area:
#                 largest_area = area
#                 best_face = (x, y, w, h)

#         x, y, w, h = best_face
        
#         # The bottom line of the face box
#         crop_y = y + h
        
#         # Crop from crop_y to the bottom, keeping full width
#         cropped_img = orig_img[crop_y:, :]
        
#         if cropped_img.size == 0:
#             return image_bytes

#         success, encoded_img = cv2.imencode(".jpg", cropped_img)
#         if not success:
#             log.warning("Failed to encode cropped image.")
#             return image_bytes

#         return encoded_img.tobytes()

#     except Exception as exc:
#         log.error("Exception during crop: %s", exc)
#         return image_bytes
