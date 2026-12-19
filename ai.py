"""AI layer: YOLO detection, severity, duplicate scoring, priority scoring.

Detector priority:
  1. Roboflow hosted model "road-i6r92/6" (https://universe.roboflow.com/xiangjie-zeng/road-i6r92,
     CC BY 4.0, author XiangJie Zeng) when configured in the OS credential vault or environment.
  2. Your own YOLO weights at models/road_damage.pt (override with YOLO_WEIGHTS).
  3. DEMO_MODE=1: random boxes for UI testing only, labelled "demo-random".
With none of these the app runs, stores no detections, and says so.
"""
import math, os, random
from PIL import Image
from credentials import get_api_key

CLASSES = {"D00": "Longitudinal Crack", "D10": "Transverse Crack", "D20": "Alligator Crack", "D40": "Pothole",
           "EDGE": "Edge Breakage", "RUT": "Rutting", "LINE": "Worn Line Marking"}
ALIASES = {"longitudinal crack": "D00", "longitudinal cracks": "D00", "transverse crack": "D10",
           "alligator crack": "D20", "pothole": "D40", "gnaw the edges": "EDGE", "rutting": "RUT",
           "white-line-wear": "LINE"}
# The Roboflow model also finds these, but they are not damage: skipped by default.
RF_IGNORE = {n.strip().lower() for n in os.environ.get("ROBOFLOW_IGNORE", "Manhole cover,Repair").split(",") if n.strip()}
WEIGHTS = os.environ.get("YOLO_WEIGHTS", os.path.join(os.path.dirname(__file__), "models", "road_damage.pt"))
CONF = float(os.environ.get("YOLO_CONF", "0.25"))
DEMO = os.environ.get("DEMO_MODE") == "1"
RF_KEY = get_api_key("roboflow")
RF_MODEL = os.environ.get("ROBOFLOW_MODEL_ID", "road-i6r92/6")
RF_URL = os.environ.get("ROBOFLOW_API_URL", "https://serverless.roboflow.com")
RF_CONF = float(os.environ.get("ROBOFLOW_CONF", "0.25"))
RF_MAX_SIDE = 1280  # photos are downscaled before upload; boxes are normalised so results are unaffected
SEVERITY_VERSION = "heuristic-bbox-v0"
DUP_RADIUS_M = 50
_model, _tried, _rf = None, False, None


def _load():
    global _model, _tried
    if not _tried:
        _tried = True
        if os.path.exists(WEIGHTS):
            from ultralytics import YOLO
            _model = YOLO(WEIGHTS)
    return _model


def mode():
    if RF_KEY:
        return "roboflow"
    return "yolo" if os.path.exists(WEIGHTS) else ("demo" if DEMO else "no-model")


def _code(name, idx):
    n = str(name).strip()
    if n.upper() in CLASSES:
        return n.upper()
    if n.lower() in ALIASES:
        return ALIASES[n.lower()]
    return list(CLASSES)[idx] if idx < 4 else n


def _rf_client():
    global _rf
    if _rf is None:
        from inference_sdk import InferenceConfiguration, InferenceHTTPClient
        _rf = InferenceHTTPClient(api_url=RF_URL, api_key=RF_KEY).configure(
            InferenceConfiguration(confidence_threshold=RF_CONF, api_key_transport="header"))
    return _rf


def _detect_roboflow(path):
    import tempfile
    im = Image.open(path).convert("RGB")
    im.thumbnail((RF_MAX_SIDE, RF_MAX_SIDE))
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as t:
        tmp = t.name
    try:
        im.save(tmp, "JPEG", quality=90)
        res = _rf_client().infer(tmp, model_id=RF_MODEL)  # raises on auth/network errors on purpose
    finally:
        os.remove(tmp)
    W, H = res.get("image", {}).get("width") or im.width, res.get("image", {}).get("height") or im.height
    out = []
    for p in res.get("predictions", []):
        name = str(p.get("class", "")).strip().lower()
        if name in RF_IGNORE or name not in ALIASES:
            continue
        x1, y1 = max(0, (p["x"] - p["width"] / 2) / W), max(0, (p["y"] - p["height"] / 2) / H)
        x2, y2 = min(1, (p["x"] + p["width"] / 2) / W), min(1, (p["y"] + p["height"] / 2) / H)
        out.append({"damage_class": ALIASES[name], "confidence": round(float(p["confidence"]), 3),
                    "bbox": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]})
    return out, "roboflow:" + RF_MODEL


def detect(path):
    if RF_KEY:
        return _detect_roboflow(path)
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


CLASS_W = {"D40": 3, "D20": 3, "RUT": 2.5, "D10": 2, "D00": 1.5, "EDGE": 1.5, "LINE": 0.5}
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
