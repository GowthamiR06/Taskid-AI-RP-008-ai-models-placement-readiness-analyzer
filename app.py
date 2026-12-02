"""Flask web interface for the AI Placement Readiness Analyzer (bonus feature).

Run:  python app.py      then open  http://127.0.0.1:5000
"""
import base64

from flask import Flask, Response, jsonify, redirect, render_template, request, url_for

from placement_analyzer import PlacementReadinessAnalyzer, StudentNotFound, reports, visuals
from placement_analyzer.config import CHOICES, LABELS, RANGES

app = Flask(__name__)

analyzer = PlacementReadinessAnalyzer()
analyzer.load_data()
analyzer.train_model(tune=False)  # fast start-up; use main.py for the full grid search


def img(fig) -> str:
    """Matplotlib figure -> base64 data URI for embedding in HTML."""
    return "data:image/png;base64," + base64.b64encode(visuals.to_png_bytes(fig)).decode()


def render_result(result, error=None):
    return render_template(
        "result.html", r=result, labels=LABELS,
        radar=img(visuals.student_radar(result)), gaps_img=img(visuals.student_gap_bars(result)))


@app.route("/")
def index():
    batch = analyzer.batch_analysis()
    return render_template("index.html", batch=batch, metrics=analyzer.metrics,
                           leaderboard=analyzer.leaderboard(8).to_dict("records"),
                           ranges=RANGES, choices=CHOICES, labels=LABELS,
                           error=request.args.get("error"))


@app.route("/student", methods=["POST", "GET"])
def student_lookup():
    sid = (request.values.get("student_id") or "").strip().upper()
    return redirect(url_for("student", student_id=sid))


@app.route("/student/<student_id>")
def student(student_id):
    try:
        return render_result(analyzer.analyze_student(student_id))
    except StudentNotFound as e:
        return redirect(url_for("index", error=str(e)))


@app.route("/analyze", methods=["POST"])
def analyze_custom():
    try:
        profile = analyzer.parse_profile(request.form)
    except ValueError as e:
        return redirect(url_for("index", error=str(e)))
    return render_result(analyzer.analyze_profile(profile, "NEW-STUDENT"))


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", chart=img(visuals.dashboard(analyzer)),
                           batch=analyzer.batch_analysis(), metrics=analyzer.metrics,
                           labels=LABELS,
                           comparison=analyzer.model.compare_models(analyzer.data))


@app.route("/report/<student_id>.txt")
def report(student_id):
    try:
        text = reports.student_report(analyzer.analyze_student(student_id))
    except StudentNotFound:
        return Response("Student not found", status=404)
    return Response(text, mimetype="text/plain", headers={
        "Content-Disposition": f"attachment; filename=report_{student_id}.txt"})


@app.route("/export/batch.csv")
def export_csv():
    return Response(analyzer.data.to_csv(index=False), mimetype="text/csv", headers={
        "Content-Disposition": "attachment; filename=batch_results.csv"})


@app.route("/api/student/<student_id>")
def api_student(student_id):
    try:
        return jsonify(analyzer.analyze_student(student_id))
    except StudentNotFound as e:
        return jsonify({"error": str(e)}), 404


if __name__ == "__main__":
    app.run(debug=True)
