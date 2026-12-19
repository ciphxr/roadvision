import csv, io, json, os, secrets, sqlite3, uuid
from functools import wraps
from flask import (Flask, Response, abort, flash, g, jsonify, redirect, render_template,
                   request, send_from_directory, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash
import ai
from credentials import get_api_key

BASE = os.path.dirname(os.path.abspath(__file__))
IDN_BOUNDARY = os.path.join(BASE, "data", "indonesia.geojson")
IDN_LAKES = os.path.join(BASE, "data", "indonesia_lakes.geojson")
app = Flask(__name__)
app.config.update(SECRET_KEY=os.environ.get("SECRET_KEY", "dev-change-me"),
                  UPLOAD_FOLDER=os.path.join(BASE, "uploads"), MAX_CONTENT_LENGTH=32 * 1024 * 1024,
                  DATABASE=os.path.join(BASE, "roadvision.db"))
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

ROLES = ["resident", "inspector", "administrator", "maintenance_officer"]
STAFF = ("inspector", "administrator", "maintenance_officer")
STATUSES = ["Submitted", "Under Review", "Verified", "Scheduled", "In Progress", "Resolved", "Rejected"]
ROAD_CLASSES = ["Arterial", "Collector", "Local"]
EXT = {"jpg", "jpeg", "png", "webp"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(user_id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL,
  password_hash TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'resident');
CREATE TABLE IF NOT EXISTS reports(report_id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users,
  road_name TEXT NOT NULL, description TEXT, road_class TEXT DEFAULT 'Local', latitude REAL NOT NULL,
  longitude REAL NOT NULL, status TEXT NOT NULL DEFAULT 'Submitted', created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS images(image_id INTEGER PRIMARY KEY, report_id INTEGER NOT NULL REFERENCES reports ON DELETE CASCADE,
  image_path TEXT NOT NULL, upload_date TEXT DEFAULT CURRENT_TIMESTAMP, image_hash TEXT, detector TEXT);
CREATE TABLE IF NOT EXISTS detections(detection_id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL REFERENCES images ON DELETE CASCADE,
  damage_class TEXT NOT NULL, confidence_score REAL, bounding_box TEXT);
CREATE TABLE IF NOT EXISTS severity_assessments(assessment_id INTEGER PRIMARY KEY,
  detection_id INTEGER NOT NULL REFERENCES detections ON DELETE CASCADE, severity TEXT, model_version TEXT);
CREATE TABLE IF NOT EXISTS duplicate_matches(match_id INTEGER PRIMARY KEY, report_id INTEGER NOT NULL REFERENCES reports ON DELETE CASCADE,
  matched_report_id INTEGER NOT NULL REFERENCES reports ON DELETE CASCADE, similarity_score REAL, distance_m REAL,
  review_status TEXT DEFAULT 'pending');
CREATE TABLE IF NOT EXISTS priority_assessments(priority_id INTEGER PRIMARY KEY, report_id INTEGER NOT NULL REFERENCES reports ON DELETE CASCADE,
  priority_level TEXT, assessment_method TEXT, score REAL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS maintenance_records(maintenance_id INTEGER PRIMARY KEY, report_id INTEGER NOT NULL REFERENCES reports ON DELETE CASCADE,
  action_description TEXT, completion_date TEXT, status TEXT);
"""


def db():
    if "db" not in g:
        g.db = sqlite3.connect(app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys=ON")
    return g.db


@app.teardown_appcontext
def close_db(_):
    d = g.pop("db", None)
    if d:
        d.close()


def init_db():
    with sqlite3.connect(app.config["DATABASE"]) as c:
        c.executescript(SCHEMA)
        if not c.execute("SELECT 1 FROM users").fetchone():
            c.execute("INSERT INTO users(name,email,password_hash,role) VALUES(?,?,?,?)",
                      ("Administrator", "admin@roadvision.local", generate_password_hash("admin123"), "administrator"))
            print("Seeded admin@roadvision.local / admin123 - change this password.")


init_db()


# ---------- auth / security ----------
def token():
    return session.setdefault("_csrf", secrets.token_hex(16))


app.jinja_env.globals.update(csrf_token=token, STATUSES=STATUSES, ROAD_CLASSES=ROAD_CLASSES,
                             CLASSES=ai.CLASSES, ROLES=ROLES, STAFF=STAFF)


@app.before_request
def load_user():
    if request.method == "POST" and request.form.get("_csrf") != session.get("_csrf"):
        abort(400)
    g.user = None
    if session.get("uid"):
        g.user = db().execute("SELECT * FROM users WHERE user_id=?", (session["uid"],)).fetchone()


def login_required(f):
    @wraps(f)
    def w(*a, **k):
        if not g.user:
            return redirect(url_for("login", next=request.path))
        return f(*a, **k)
    return w


def roles_required(*roles):
    def deco(f):
        @wraps(f)
        @login_required
        def w(*a, **k):
            if g.user["role"] not in roles:
                abort(403)
            return f(*a, **k)
        return w
    return deco


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name, email, pw = (request.form.get(k, "").strip() for k in ("name", "email", "password"))
        if not name or "@" not in email or len(pw) < 8:
            flash("Enter your name, a valid email, and a password of at least 8 characters.", "error")
        elif db().execute("SELECT 1 FROM users WHERE email=?", (email.lower(),)).fetchone():
            flash("That email is already registered. Log in instead.", "error")
        else:
            db().execute("INSERT INTO users(name,email,password_hash,role) VALUES(?,?,?,'resident')",
                         (name, email.lower(), generate_password_hash(pw)))
            db().commit()
            flash("Account created. You can log in now.", "ok")
            return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        u = db().execute("SELECT * FROM users WHERE email=?", (request.form.get("email", "").strip().lower(),)).fetchone()
        if u and check_password_hash(u["password_hash"], request.form.get("password", "")):
            session.clear()
            session["uid"] = u["user_id"]
            nxt = request.args.get("next", "")
            return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("home"))
        flash("Email or password is incorrect.", "error")
    return render_template("login.html")


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------- queries ----------
REPORT_SQL = """
SELECT r.*, u.name AS author,
 (SELECT group_concat(DISTINCT d.damage_class) FROM detections d JOIN images i USING(image_id) WHERE i.report_id=r.report_id) AS classes,
 (SELECT COUNT(*) FROM detections d JOIN images i USING(image_id) WHERE i.report_id=r.report_id) AS n_det,
 (SELECT image_path FROM images WHERE images.report_id=r.report_id ORDER BY image_id LIMIT 1) AS preview_image,
 (SELECT priority_level FROM priority_assessments p WHERE p.report_id=r.report_id ORDER BY priority_id DESC LIMIT 1) AS priority,
 (SELECT MAX(CASE s.severity WHEN 'Severe' THEN 3 WHEN 'Moderate' THEN 2 ELSE 1 END) FROM severity_assessments s
    JOIN detections d USING(detection_id) JOIN images i USING(image_id) WHERE i.report_id=r.report_id) AS sev_rank
FROM reports r JOIN users u USING(user_id)"""
SEV = {3: "Severe", 2: "Moderate", 1: "Minor"}


def _point_in_ring(lng, lat, ring):
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        cross = (lng - x1) * (y2 - y1) - (lat - y1) * (x2 - x1)
        if (abs(cross) < 1e-10 and min(x1, x2) <= lng <= max(x1, x2)
                and min(y1, y2) <= lat <= max(y1, y2)):
            return True
        if (y1 > lat) != (y2 > lat) and lng < (x2 - x1) * (lat - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _read_polygons(path):
    with open(path, encoding="utf-8") as boundary_file:
        features = json.load(boundary_file)["features"]
    polygons = []
    for feature in features:
        geometry = feature["geometry"]
        if geometry["type"] == "Polygon":
            coordinates = [geometry["coordinates"]]
        elif geometry["type"] == "MultiPolygon":
            coordinates = geometry["coordinates"]
        else:
            raise ValueError(f"Unsupported boundary geometry: {geometry['type']}")
        for rings in coordinates:
            outer = tuple((point[0], point[1]) for point in rings[0])
            bounds = (min(p[0] for p in outer), min(p[1] for p in outer),
                      max(p[0] for p in outer), max(p[1] for p in outer))
            holes = tuple(tuple((point[0], point[1]) for point in ring) for ring in rings[1:])
            polygons.append((bounds, outer, holes))
    return polygons


_IDN_POLYGONS = _read_polygons(IDN_BOUNDARY)
_IDN_WATER_POLYGONS = _read_polygons(IDN_LAKES)


def _inside_polygons(lat, lng, polygons):
    for (min_lng, min_lat, max_lng, max_lat), outer, holes in polygons:
        if min_lng <= lng <= max_lng and min_lat <= lat <= max_lat and _point_in_ring(lng, lat, outer):
            if not any(_point_in_ring(lng, lat, hole) for hole in holes):
                return True
    return False


def is_indonesian_land(lat, lng):
    if not (-90 <= lat <= 90 and -180 <= lng <= 180):
        return False
    return (_inside_polygons(lat, lng, _IDN_POLYGONS)
            and not _inside_polygons(lat, lng, _IDN_WATER_POLYGONS))


def fetch_reports(where="", params=()):
    rows = db().execute(f"{REPORT_SQL} {where} ORDER BY r.created_at DESC, r.report_id DESC", params).fetchall()
    return [dict(r, severity=SEV.get(r["sev_rank"])) for r in rows]


def can_view(rep):
    return g.user["role"] in STAFF or rep["user_id"] == g.user["user_id"]


# ---------- report creation ----------
def create_report(form, files):
    conn, saved = db(), []
    try:
        lat, lng = float(form["latitude"]), float(form["longitude"])
        rc = form.get("road_class") if form.get("road_class") in ROAD_CLASSES else "Local"
        rid = conn.execute("INSERT INTO reports(user_id,road_name,description,road_class,latitude,longitude) VALUES(?,?,?,?,?,?)",
                           (g.user["user_id"], form["road_name"].strip(), form.get("description", "").strip(), rc, lat, lng)).lastrowid
        classes, sevs, count, hashes = [], [], 0, []
        for f in files:
            name = f"{uuid.uuid4().hex}.{f.filename.rsplit('.', 1)[1].lower()}"
            path = os.path.join(app.config["UPLOAD_FOLDER"], name)
            f.save(path)
            saved.append(path)
            a = ai.analyze(path)
            iid = conn.execute("INSERT INTO images(report_id,image_path,image_hash,detector) VALUES(?,?,?,?)",
                               (rid, name, a["image_hash"], a["detector"])).lastrowid
            hashes.append(a["image_hash"])
            for d in a["detections"]:
                did = conn.execute("INSERT INTO detections(image_id,damage_class,confidence_score,bounding_box) VALUES(?,?,?,?)",
                                   (iid, d["damage_class"], d["confidence"], json.dumps(d["bbox"]))).lastrowid
                conn.execute("INSERT INTO severity_assessments(detection_id,severity,model_version) VALUES(?,?,?)",
                             (did, d["severity"], ai.SEVERITY_VERSION))
                classes.append(d["damage_class"]); sevs.append(d["severity"]); count += 1
        # duplicate detection: nearby reports, then image + category similarity
        pad = 0.0006
        near = conn.execute("SELECT * FROM reports WHERE report_id!=? AND latitude BETWEEN ? AND ? AND longitude BETWEEN ? AND ?",
                            (rid, lat - pad, lat + pad, lng - pad, lng + pad)).fetchall()
        history = 0
        for o in near:
            dist = ai.haversine(lat, lng, o["latitude"], o["longitude"])
            if dist > ai.DUP_RADIUS_M:
                continue
            history += 1
            oh = [r["image_hash"] for r in conn.execute("SELECT image_hash FROM images WHERE report_id=?", (o["report_id"],))]
            oc = {r["damage_class"] for r in conn.execute(
                "SELECT d.damage_class FROM detections d JOIN images i USING(image_id) WHERE i.report_id=?", (o["report_id"],))}
            sim = max((ai.hash_similarity(a, b) for a in hashes for b in oh if a and b), default=0)
            overlap = len(set(classes) & oc) / max(len(set(classes) | oc), 1)
            score, flag = ai.duplicate_score(dist, sim, overlap)
            if flag:
                conn.execute("INSERT INTO duplicate_matches(report_id,matched_report_id,similarity_score,distance_m) VALUES(?,?,?,?)",
                             (rid, o["report_id"], score, round(dist, 1)))
        level, score = ai.priority(classes, sevs, count, rc, history)
        conn.execute("INSERT INTO priority_assessments(report_id,priority_level,assessment_method,score) VALUES(?,?,?,?)",
                     (rid, level, "rule_based_v1", score))
        conn.commit()
        return rid
    except Exception:
        conn.rollback()
        for p in saved:
            if os.path.exists(p):
                os.remove(p)
        app.logger.exception("report creation failed")
        return None


@app.route("/submit", methods=["GET", "POST"])
@login_required
def submit():
    if request.method == "POST":
        f = request.form
        files = [x for x in request.files.getlist("photos") if x and x.filename]
        errs = []
        if not f.get("road_name", "").strip():
            errs.append("Enter the road name.")
        try:
            lat, lng = float(f.get("latitude", "")), float(f.get("longitude", ""))
            if not (-90 <= lat <= 90 and -180 <= lng <= 180):
                raise ValueError
        except ValueError:
            errs.append("Pick the damage location on the map or use your current location.")
        else:
            if not is_indonesian_land(lat, lng):
                errs.append("Choose a location on land in Indonesia.")
        if not files:
            errs.append("Upload at least one photo.")
        elif any("." not in x.filename or x.filename.rsplit(".", 1)[1].lower() not in EXT for x in files):
            errs.append("Photos must be JPG, PNG, or WebP.")
        ajax = request.headers.get("X-Requested-With") == "fetch"
        if not errs:
            rid = create_report(f, files)
            if rid:
                if ajax:
                    r = fetch_reports("WHERE r.report_id=?", (rid,))[0]
                    return jsonify(ok=True, id=rid, url=url_for("report", rid=rid), road=r["road_name"], lat=r["latitude"],
                                   lng=r["longitude"], status=r["status"], priority=r["priority"], severity=r["severity"],
                                   n_det=r["n_det"], mode=ai.mode(),
                                   classes=[ai.CLASSES.get(c, c) for c in (r["classes"] or "").split(",") if c])
                flash("Report submitted and analysed.", "ok")
                return redirect(url_for("report", rid=rid))
            errs.append("Analysis failed, so nothing was saved. Try again with a different photo.")
        if ajax:
            return jsonify(ok=False, errors=errs), 400
        for e in errs:
            flash(e, "error")
        return render_template("submit.html", form=f)
    return render_template("submit.html", form=None)


# ---------- pages ----------
@app.route("/")
@login_required
def home():
    return render_template("home.html", mode=ai.mode(),
                           carto_api_key=get_api_key("carto") or "")


@app.route("/history")
@login_required
def history():
    return render_template("history.html", reports=fetch_reports("WHERE r.user_id=?", (g.user["user_id"],)))


@app.route("/map")
@login_required
def map_page():
    return redirect(url_for("home"))


@app.route("/api/reports")
@login_required
def api_reports():
    return jsonify([{"id": r["report_id"], "road": r["road_name"], "lat": r["latitude"], "lng": r["longitude"],
                     "status": r["status"], "priority": r["priority"], "severity": r["severity"],
                     "classes": [ai.CLASSES.get(c, c) for c in (r["classes"] or "").split(",") if c]}
                    for r in fetch_reports("WHERE r.status!='Rejected'")])


@app.route("/api/location-check")
@login_required
def location_check():
    try:
        lat, lng = float(request.args["lat"]), float(request.args["lng"])
    except (KeyError, ValueError):
        return jsonify(valid=False, reason="Invalid coordinates."), 400
    valid = is_indonesian_land(lat, lng)
    return jsonify(valid=valid, reason="" if valid else "Choose a location on land in Indonesia.")


@app.route("/report/<int:rid>")
@login_required
def report(rid):
    rep = next(iter(fetch_reports("WHERE r.report_id=?", (rid,))), None)
    if not rep:
        abort(404)
    if not can_view(rep):
        abort(403)
    imgs = []
    for i in db().execute("SELECT * FROM images WHERE report_id=?", (rid,)).fetchall():
        dets = [dict(d, box=json.loads(d["bounding_box"]), name=ai.CLASSES.get(d["damage_class"], d["damage_class"]))
                for d in db().execute("""SELECT d.*, (SELECT severity FROM severity_assessments s WHERE s.detection_id=d.detection_id
                      ORDER BY assessment_id DESC LIMIT 1) AS severity FROM detections d WHERE image_id=?""", (i["image_id"],))]
        imgs.append(dict(i, dets=dets))
    dups = db().execute("""SELECT m.*, r.road_name FROM duplicate_matches m
        JOIN reports r ON r.report_id=CASE WHEN m.report_id=? THEN m.matched_report_id ELSE m.report_id END
        WHERE m.report_id=? OR m.matched_report_id=?""", (rid, rid, rid)).fetchall()
    pri = db().execute("SELECT * FROM priority_assessments WHERE report_id=? ORDER BY priority_id DESC", (rid,)).fetchall()
    maint = db().execute("SELECT * FROM maintenance_records WHERE report_id=? ORDER BY maintenance_id DESC", (rid,)).fetchall()
    return render_template("report.html", r=rep, images=imgs, dups=dups, pri=pri, maint=maint)


@app.route("/uploads/<path:name>")
@login_required
def upload(name):
    row = db().execute("SELECT r.user_id FROM images i JOIN reports r USING(report_id) WHERE i.image_path=?", (name,)).fetchone()
    if not row or not (g.user["role"] in STAFF or row["user_id"] == g.user["user_id"]):
        abort(404)
    return send_from_directory(app.config["UPLOAD_FOLDER"], name)


@app.route("/img/<path:name>")
def img_file(name):
    if not name or ".." in name:
        abort(404)
    return send_from_directory(os.path.join(BASE, "img"), name)


# ---------- staff actions ----------
@app.post("/report/<int:rid>/status")
@roles_required(*STAFF)
def set_status(rid):
    s = request.form.get("status")
    if s in STATUSES:
        db().execute("UPDATE reports SET status=? WHERE report_id=?", (s, rid))
        db().commit()
        flash(f"Status changed to {s}.", "ok")
    return redirect(url_for("report", rid=rid))


@app.post("/report/<int:rid>/priority")
@roles_required("administrator")
def override_priority(rid):
    lvl = request.form.get("priority")
    if lvl in ("High", "Medium", "Low"):
        db().execute("INSERT INTO priority_assessments(report_id,priority_level,assessment_method) VALUES(?,?,?)",
                     (rid, lvl, f"manual_override:{g.user['email']}"))
        db().commit()
        flash(f"Priority set to {lvl}. The previous assessment is kept for audit.", "ok")
    return redirect(url_for("report", rid=rid))


@app.post("/duplicates/<int:mid>/review")
@roles_required("administrator", "inspector")
def review_duplicate(mid):
    v = request.form.get("decision")
    m = db().execute("SELECT report_id FROM duplicate_matches WHERE match_id=?", (mid,)).fetchone()
    if m and v in ("confirmed", "dismissed"):
        db().execute("UPDATE duplicate_matches SET review_status=? WHERE match_id=?", (v, mid))
        db().commit()
        return redirect(url_for("report", rid=int(request.form.get("back", m["report_id"]))))
    abort(400)


@app.post("/report/<int:rid>/maintenance")
@roles_required("administrator", "maintenance_officer")
def add_maintenance(rid):
    a = request.form.get("action_description", "").strip()
    if a:
        db().execute("INSERT INTO maintenance_records(report_id,action_description,completion_date,status) VALUES(?,?,?,?)",
                     (rid, a, request.form.get("completion_date") or None, request.form.get("status", "Planned")))
        db().commit()
    return redirect(url_for("report", rid=rid))


@app.route("/admin")
@roles_required(*STAFF)
def admin():
    q, w, p = request.args, [], []
    if q.get("status") in STATUSES:
        w.append("r.status=?"); p.append(q["status"])
    if q.get("damage_class") in ai.CLASSES:
        w.append("EXISTS(SELECT 1 FROM detections d JOIN images i USING(image_id) WHERE i.report_id=r.report_id AND d.damage_class=?)")
        p.append(q["damage_class"])
    if q.get("road"):
        w.append("r.road_name LIKE ?"); p.append(f"%{q['road']}%")
    if q.get("from"):
        w.append("date(r.created_at)>=date(?)"); p.append(q["from"])
    if q.get("to"):
        w.append("date(r.created_at)<=date(?)"); p.append(q["to"])
    reps = fetch_reports("WHERE " + " AND ".join(w) if w else "", p)
    rank = {"High": 0, "Medium": 1, "Low": 2}
    if q.get("sort") == "priority":
        reps.sort(key=lambda r: rank.get(r["priority"], 3))
    pend = db().execute("SELECT COUNT(*) FROM duplicate_matches WHERE review_status='pending'").fetchone()[0]
    view = q.get("view") if q.get("view") in ("grid", "list") else "list"
    view_args = request.args.to_dict()
    view_args["view"] = "grid"
    grid_url = url_for("admin", **view_args)
    view_args["view"] = "list"
    list_url = url_for("admin", **view_args)
    return render_template("admin.html", reports=reps, q=q, pending_dups=pend,
                           view=view, grid_url=grid_url, list_url=list_url)


def stats():
    def rows(sql):
        return [dict(r) for r in db().execute(sql)]
    return {
        "total": db().execute("SELECT COUNT(*) FROM reports").fetchone()[0],
        "by_class": rows("SELECT damage_class AS k, COUNT(*) AS n FROM detections GROUP BY 1"),
        "by_status": rows("SELECT status AS k, COUNT(*) AS n FROM reports GROUP BY 1"),
        "by_severity": rows("""SELECT severity AS k, COUNT(*) AS n FROM severity_assessments GROUP BY 1"""),
        "by_priority": rows("""SELECT priority_level AS k, COUNT(*) AS n FROM priority_assessments p
              WHERE priority_id=(SELECT MAX(priority_id) FROM priority_assessments WHERE report_id=p.report_id) GROUP BY 1"""),
        "by_road": rows("SELECT road_name AS k, COUNT(*) AS n FROM reports GROUP BY 1 ORDER BY n DESC LIMIT 8"),
        "by_day": rows("SELECT date(created_at) AS k, COUNT(*) AS n FROM reports GROUP BY 1 ORDER BY 1 DESC LIMIT 30"),
    }


@app.route("/analytics")
@roles_required(*STAFF)
def analytics():
    return render_template("analytics.html")


@app.route("/api/analytics")
@roles_required(*STAFF)
def api_analytics():
    return jsonify(stats())


@app.route("/analytics/export.csv")
@roles_required(*STAFF)
def export_csv():
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["id", "road", "road_class", "lat", "lng", "status", "damage_classes", "detections", "max_severity", "priority", "created_at"])
    for r in fetch_reports():
        w.writerow([r["report_id"], r["road_name"], r["road_class"], r["latitude"], r["longitude"], r["status"],
                    r["classes"], r["n_det"], r["severity"], r["priority"], r["created_at"]])
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=inspection_summary.csv"})


@app.route("/users")
@roles_required("administrator")
def users():
    return render_template("users.html", users=db().execute("SELECT * FROM users ORDER BY user_id").fetchall())


@app.post("/users/<int:uid>/role")
@roles_required("administrator")
def set_role(uid):
    role = request.form.get("role")
    if role in ROLES and uid != g.user["user_id"]:
        db().execute("UPDATE users SET role=? WHERE user_id=?", (role, uid))
        db().commit()
    return redirect(url_for("users"))


@app.errorhandler(403)
def e403(_):
    return render_template("error.html", msg="You don't have access to this page."), 403


@app.errorhandler(404)
def e404(_):
    return render_template("error.html", msg="That page or report doesn't exist."), 404


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
