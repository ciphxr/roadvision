"""AI layer: YOLO detection, severity, duplicate scoring, priority scoring.

Detection uses a trained YOLO model at models/road_damage.pt (override with YOLO_WEIGHTS).
Without weights the app runs, stores no detections, and says so. DEMO_MODE=1 generates
random boxes purely for UI testing and is labelled "demo-random" everywhere.
"""
import math, os, random
from PIL import Image

CLASSES = {"D00": "Longitudinal Crack", "D10": "Transverse Crack",
           "D20": "Alligator Crack", "D40": "Pothole"}
ALIASES = {"longitudinal crack": "D00", "transverse crack": "D10",
           "alligator crack": "D20", "pothole": "D40"}
WEIGHTS = os.environ.get("YOLO_WEIGHTS", os.path.join(os.path.dirname(__file__), "models", "road_damage.pt"))
CONF = float(os.environ.get("YOLO_CONF", "0.25"))
DEMO = os.environ.get("DEMO_MODE") == "1"
SEVERITY_VERSION = "heuristic-bbox-v0"
DUP_RADIUS_M = 50
_model, _tried = None, False


def _load():
    global _model, _tried
    if not _tried:
        _tried = True
        if os.path.exists(WEIGHTS):
            from ultralytics import YOLO
            _model = YOLO(WEIGHTS)
    return _model


def mode():
    return "yolo" if os.path.exists(WEIGHTS) else ("demo" if DEMO else "no-model")


def _code(name, idx):
    n = str(name).strip()
    if n.upper() in CLASSES:
        return n.upper()
    if n.lower() in ALIASES:
        return ALIASES[n.lower()]
    return list(CLASSES)[idx] if idx < 4 else n


def detect(path):
    m = _load()
    if m:
        res = m.predict(path, conf=CONF, verbose=False)[0]
        out = []
        for b in res.boxes:
            i = int(b.cls)
            x1, y1, x2, y2 = [round(float(v), 4) for v in b.xyxyn[0].tolist()]
            out.append({"damage_class": _code(res.names[i], i), "confidence": round(float(b.conf), 3),
                        "bbox": [x1, y1, x2, y2]})
        return out, "yolo:" + os.path.basename(WEIGHTS)
    if DEMO:
        out = []
        for _ in range(random.randint(1, 3)):
            x, y = random.uniform(.05, .6), random.uniform(.3, .7)
            w, h = random.uniform(.1, .35), random.uniform(.05, .25)
            out.append({"damage_class": random.choice(list(CLASSES)), "confidence": round(random.uniform(.4, .95), 3),
                        "bbox": [round(x, 4), round(y, 4), round(min(x + w, 1), 4), round(min(y + h, 1), 4)]})
        return out, "demo-random"
    return [], "no-model"


def severity(bbox):
    """Placeholder. Box size alone does not establish real severity (see spec 7.2);
    replace with a model trained on expert-labelled severity data."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    level = 0 if w * h < .03 else 1 if w * h < .12 else 2
    if max(w, h) > .6:
        level = max(level, 1)
    return ["Minor", "Moderate", "Severe"][level]


def analyze(path):
    dets, detector = detect(path)
    for d in dets:
        d["severity"] = severity(d["bbox"])
    return {"detections": dets, "detector": detector, "image_hash": image_hash(path)}


def image_hash(path):
    """64-bit average hash. Swap for CNN embeddings + cosine similarity for better recall."""
    im = Image.open(path).convert("L").resize((8, 8))
    px = list(im.getdata())
    avg = sum(px) / 64
    return format(sum(1 << i for i, p in enumerate(px) if p >= avg), "016x")


def hash_similarity(a, b):
    return 1 - bin(int(a, 16) ^ int(b, 16)).count("1") / 64


def haversine(lat1, lng1, lat2, lng2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lng2 - lng1) / 2) ** 2
    return 6371000 * 2 * math.asin(math.sqrt(a))


def duplicate_score(dist_m, img_sim, class_overlap):
    prox = max(0.0, 1 - dist_m / DUP_RADIUS_M)
    score = 0.4 * prox + 0.4 * img_sim + 0.2 * class_overlap
    return round(score, 3), dist_m <= DUP_RADIUS_M and score >= 0.55


CLASS_W = {"D40": 3, "D20": 3, "D10": 2, "D00": 1.5}
SEV_W = {"Minor": 1, "Moderate": 2, "Severe": 3}
ROAD_W = {"Arterial": 1.5, "Collector": 1.2, "Local": 1.0}


def priority(classes, severities, count, road_class, history):
    """Transparent rule-based scoring (spec 7.4 fallback: no labelled history to train on)."""
    if not count:
        return "Low", 0.5
    s = max(CLASS_W.get(c, 1) for c in classes) + 1.5 * max(SEV_W[v] for v in severities)
    s += 0.3 * min(count, 5) + 0.5 * min(history, 3)
    s = round(s * ROAD_W.get(road_class, 1.0), 2)
    return ("High" if s >= 10 else "Medium" if s >= 6 else "Low"), s
