"""
Shared face detection / embedding helpers (InsightFace buffalo_l).

buffalo_l = RetinaFace detector + ArcFace (ResNet50) recognition. Embeddings are
512-d and L2-normalized, so a dot product is the cosine similarity. The model
(~280 MB) is downloaded to ~/.insightface/models on first use. Its license allows
non-commercial research use only.
"""

import cv2
import numpy as np
from PIL import Image


DET_SIZE = (640, 640)


def load_face_model():
    # Imported here so that scripts which only read the CSV outputs do not need insightface.
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=-1, det_size=DET_SIZE)
    return app


def read_image(path):
    """BGR array for InsightFace; works for jpg/png/webp (cv2 cannot read some webp/gif)."""
    image = cv2.imread(str(path))
    if image is None:
        with Image.open(path) as pil:
            image = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    return image


def detect_faces(app, path, min_size=30, min_score=0.6):
    """List of (bbox [x1, y1, x2, y2], det_score, embedding) for faces large enough to recognize."""
    image = read_image(path)
    faces = []
    for face in app.get(image):
        x1, y1, x2, y2 = face.bbox
        if min(x2 - x1, y2 - y1) < min_size or face.det_score < min_score:
            continue
        faces.append(([int(v) for v in face.bbox], float(face.det_score), face.normed_embedding.astype(np.float32)))
    return faces
