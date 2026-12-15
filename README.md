# RoadVision AI (Flask)

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000 and log in as `admin@roadvision.local` / `admin123` (change it). Residents self-register; promote others on the Users page.
Set `SECRET_KEY` before deploying.

## Enabling real detection (spec 7.1)
1. `pip install ultralytics`
2. Download RDD2022, convert annotations to YOLO format (classes D00, D10, D20, D40), split train/val/test.
3. Train: `yolo detect train model=yolov8n.pt data=rdd.yaml epochs=50 imgsz=640`
4. Copy `runs/detect/train/weights/best.pt` to `models/road_damage.pt` and restart.

`DEMO_MODE=1 python app.py` shows fake random boxes so you can test the UI without a model.

## What is real vs placeholder
- **Detection**: YOLO via Ultralytics once weights exist. No weights means nothing is detected, and the UI says so.
- **Severity**: bounding-box heuristic (`heuristic-bbox-v0`). The spec notes this is insufficient; replace with a model trained on expert severity labels.
- **Duplicates**: GPS distance (50 m) + perceptual image hash + category overlap. Swap `ai.image_hash` for CNN embeddings and cosine similarity when ready.
- **Priority**: transparent rule-based score (`rule_based_v1`), as the spec prescribes without labelled history. Road type stands in for traffic volume. Admins can override; every assessment is kept for audit.
- **Statuses**: the spec was cut off at section 15, so I assumed Submitted, Under Review, Verified, Scheduled, In Progress, Resolved, Rejected. Edit `STATUSES` in `app.py`.
