# perception.py
# Simple wrapper around YOLOv5 via torch.hub. Returns detection summaries per frame.

import torch
import numpy as np
import cv2

class YOLOv5Detector:
    def __init__(self, model_name="yolov5s", device=None, conf_thres=0.25):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # loads the ultralytics/yolov5 repo model
        self.model = torch.hub.load("ultralytics/yolov5", model_name, pretrained=True).to(self.device)
        self.model.conf = conf_thres

    def detect(self, image_bgr):
        """
        Input: OpenCV BGR image (H,W,3)
        Output: list of detections: dict with keys: 'class_id','name','conf','xyxy' (x1,y1,x2,y2)
        """
        # convert to RGB
        img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = self.model(img, size=640)  # returns a results object
        # results.pandas().xyxy[0] is a pandas DataFrame
        df = results.pandas().xyxy[0]
        dets = []
        for _, row in df.iterrows():
            dets.append({
                "class_id": int(row["class"]),
                "name": row["name"],
                "conf": float(row["confidence"]),
                "xyxy": [float(row["xmin"]), float(row["ymin"]), float(row["xmax"]), float(row["ymax"])]
            })
        return dets

def detections_to_feature_vector(detections, image_shape, max_objects=5):
    """
    Convert detection list to a fixed-size numeric vector for RL observation.
    For each object (up to max_objects) we store: class_id, conf, cx_norm, cy_norm, w_norm, h_norm
    If fewer objects, pad with zeros.
    """
    H, W = image_shape[:2]
    vec = []
    # sort by confidence descending
    detections_sorted = sorted(detections, key=lambda d: d["conf"], reverse=True)
    for det in detections_sorted[:max_objects]:
        x1,y1,x2,y2 = det["xyxy"]
        cx = (x1 + x2) / 2.0 / W
        cy = (y1 + y2) / 2.0 / H
        w = (x2 - x1) / W
        h = (y2 - y1) / H
        vec.extend([det["class_id"], det["conf"], cx, cy, w, h])
    # pad
    needed = max_objects*6 - len(vec)
    if needed>0:
        vec.extend([0.0]*needed)
    return np.array(vec, dtype=np.float32)
