"""STEP 3 - Vision: find a named object in the camera image -> pixel (u, v)."""
import cv2
import numpy as np

# HSV ranges (OpenCV: H 0-179). Simple colour detector used for the simulator.
COLOR_RANGES = {
    "red": [((0, 150, 100), (8, 255, 255)), ((172, 150, 100), (179, 255, 255))],
    "green": [((45, 120, 80), (75, 255, 255))],
    "yellow": [((22, 120, 120), (35, 255, 255))],
    "blue": [((100, 120, 60), (130, 255, 255))],
    "orange": [((10, 150, 100), (20, 255, 255))],
    "purple": [((130, 100, 40), (160, 255, 255))],
    "cyan": [((80, 120, 60), (95, 255, 255))],
    "pink": [((150, 60, 120), (171, 200, 255))],  # lighter than red (low saturation), hue just below it
}


def color_mask(rgb, color):
    """White pixels where the picture has the given colour."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLOR_RANGES[color]:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    return mask


def colour_word(phrase):
    return next((c for c in COLOR_RANGES if c in phrase), None)


CONTAINER_WORDS = {"bowl", "tray", "box"}
# "Big" (bowl/tray) versus "small" (cube/ball/can) is decided by SIZE.
# Overhead camera (640x480, always ~1 m away): pixels are enough. In that view a cube/ball/can
# blob is ~300-700 px, a bowl/tray 1500+.
BIG_BLOB = 900
# The wrist camera is at changing distances, so there we convert to real-world area (m^2)
# using the depth image: area_m2 = pixels * (depth / focal_length)^2.
# Cube/ball/can: up to ~0.0045 m^2 (with side faces), bowl/tray: 0.0097 m^2 and up.
BIG_BLOB_M2 = 0.0065
BIG_BOX_M2 = 0.0070
MAX_OBJECT_M2 = 0.05   # nothing on the table is bigger than this


def real_area(area_px, depth, K, pixels):
    """Convert an area in pixels to m^2, using the median depth of the pixels (ys, xs)."""
    ys, xs = pixels
    z = float(np.median(depth[ys, xs]))
    return area_px * (z / K[0, 0]) ** 2


class ColorDetector:
    """Beginner-friendly detector: looks for the colour word in the phrase.

    When two things share a colour (a red cube and a red bowl) the SIZE of the colour blob
    decides: "bowl/tray/box" = the big blob, anything else = the biggest small blob.
    Pass `depth` and `K` (as the wrist camera does) to judge size in real-world units."""

    def find(self, rgb, phrase, depth=None, K=None):
        color = colour_word(phrase)
        if color is None:
            raise ValueError(f"No known colour in {phrase!r}. Known: {list(COLOR_RANGES)}")
        mask = color_mask(rgb, color)
        # glue together the lit top and the shaded sides of the same object
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        blobs = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 20:
                continue
            if depth is None:
                big = area >= BIG_BLOB
            else:
                big = real_area(area, depth, K, np.nonzero(labels == i)) >= BIG_BLOB_M2
            blobs.append((area, i, big))
        if not blobs:
            raise RuntimeError(f"Could not see a {phrase} in the image.")
        wants_container = any(w in CONTAINER_WORDS for w in phrase.split())
        pool = [(a, i) for a, i, big in blobs if big == wants_container] or [(a, i) for a, i, _ in blobs]
        _, best = max(pool)
        # centre of the chosen blob only (not of every pixel of that colour)
        ys, xs = np.nonzero(labels == best)
        return int(xs.mean()), int(ys.mean())


class DinoDetector:
    """Upgrade: GroundingDINO finds ANY object from a text phrase.

    Uses the Hugging Face version (plain PyTorch, no CUDA compiling needed).
    The weights (~700 MB) download automatically on first use."""

    MODEL_ID = "IDEA-Research/grounding-dino-tiny"
    MAX_BOX_FRACTION = 0.05  # a box bigger than 5% of the image is not a tabletop object
    # pixels (640x480 view). Measured on real detections: cube/ball/can boxes are 340-830,
    # bowl/tray boxes 1800-4500, so 1300 sits in the middle of the gap.
    BIG_BOX_AREA = 1300

    def __init__(self):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(self.MODEL_ID)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.MODEL_ID).to(self.device).eval()

    def find(self, rgb, phrase, depth=None, K=None):
        """With `depth` and `K` (wrist camera) box size is judged in real-world m^2."""
        from PIL import Image
        image = Image.fromarray(rgb)
        inputs = self.processor(images=image, text=phrase.lower() + ".",
                                return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=0.25, text_threshold=0.2,
            target_sizes=[image.size[::-1]])[0]
        # Tabletop objects are small. Ignore huge boxes (e.g. the robot's own hand
        # sitting under the camera, which DINO sometimes calls a "bowl").
        h, w = rgb.shape[:2]
        color = colour_word(phrase)
        mask = color_mask(rgb, color) if color else None
        wants_container = any(wd in CONTAINER_WORDS for wd in phrase.split())
        candidates = []
        for box, score in zip(results["boxes"].tolist(), results["scores"].tolist()):
            x0, y0, x1, y1 = box
            area = (x1 - x0) * (y1 - y0)
            if depth is None:
                too_big = area > self.MAX_BOX_FRACTION * w * h
                big = area >= self.BIG_BOX_AREA
            else:
                ys, xs = np.mgrid[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
                ys, xs = np.clip(ys.ravel(), 0, h - 1), np.clip(xs.ravel(), 0, w - 1)
                m2 = real_area(area, depth, K, (ys, xs))
                too_big, big = m2 > MAX_OBJECT_M2, m2 >= BIG_BOX_M2
            if too_big:
                continue
            # A red cube and a red bowl look alike to the model, so use SIZE as well:
            # "bowl/tray/box" must be a big box, anything else a small one.
            if big != wants_container:
                continue
            if mask is not None:  # a "red cube" box must actually contain red
                patch = mask[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
                if patch.size == 0 or (patch > 0).mean() < 0.15:
                    continue
            candidates.append((score, box))
        if not candidates:
            raise RuntimeError(f"GroundingDINO could not find {phrase!r}.")
        score, (x0, y0, x1, y1) = max(candidates)
        print(f"[dino] '{phrase}' score {score:.2f}")
        return int((x0 + x1) / 2), int((y0 + y1) / 2)


def make_detector(kind="color"):
    return DinoDetector() if kind == "dino" else ColorDetector()
