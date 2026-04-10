

import os, json, uuid, time
import numpy as np
from datetime import datetime
from collections import Counter
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from models.detector import AnomalyDetector
from models.explainer import AnomalyExplainer


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):  return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.bool_):    return bool(obj)
        if isinstance(obj, np.ndarray):  return obj.tolist()
        return super().default(obj)


app = Flask(__name__)
app.config['UPLOAD_FOLDER']      = 'static/uploads'
app.config['RESULTS_FOLDER']     = 'static/results'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024
app.config['SECRET_KEY']         = 'anomaly-narrator-2025'

ALLOWED_EXT  = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
HISTORY_FILE = 'static/results/history.json'

detector  = AnomalyDetector()
explainer = AnomalyExplainer()


def allowed(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            return json.load(f)
    return []

def save_history(entry):
    # Strip screenshots before saving to keep history.json small
    entry_slim = {k: v for k, v in entry.items() if k != 'incidents'}
    entry_slim['incident_count'] = entry.get('incident_count', 0)
    entry_slim['incident_classes'] = [
        i['anomaly_class'] for i in entry.get('incidents', [])
    ]
    h = load_history()
    h.insert(0, entry_slim)
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    with open(HISTORY_FILE, 'w') as f:
        json.dump(h[:100], f, indent=2, cls=NumpyEncoder)

def compute_stats(history):
    total     = len(history)
    anomalies = [h for h in history if h.get('is_anomaly')]
    classes   = Counter(h['anomaly_class'] for h in anomalies)
    datasets  = Counter(h.get('dataset', 'UCF-Crime') for h in history)
    severities= Counter(h.get('severity', 'none') for h in history)
    avg_conf  = round(
        sum(h.get('confidence', 0) for h in anomalies) / max(len(anomalies), 1) * 100, 1)
    return dict(
        total=total, anomalies=len(anomalies), normal=total - len(anomalies),
        top_class=classes.most_common(1)[0][0] if classes else 'N/A',
        class_dist=dict(classes.most_common(8)),
        dataset_dist=dict(datasets),
        severity_dist=dict(severities),
        avg_confidence=avg_conf,
    )

def _severity(conf, is_anomaly):
    if not is_anomaly:  return 'none'
    if conf >= 0.85:    return 'high'
    if conf >= 0.60:    return 'medium'
    return 'low'


# ── routes ──────────────────────────────────────────────────────
@app.route('/')
def index():
    history = load_history()
    stats   = compute_stats(history)
    return render_template('index.html', history=history[:6], stats=stats)

@app.route('/dashboard')
def dashboard():
    history = load_history()
    stats   = compute_stats(history)
    return render_template('dashboard.html', history=history, stats=stats)

@app.route('/history')
def history_page():
    return render_template('history.html', history=load_history())


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    file    = request.files['video']
    dataset = request.form.get('dataset', 'UCF-Crime')
    if not file.filename or not allowed(file.filename):
        return jsonify({'error': 'Unsupported file type. Use MP4, AVI, MOV, MKV or WebM.'}), 400

    job_id   = str(uuid.uuid4())[:8]
    filename = f"{job_id}_{secure_filename(file.filename)}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    file.save(filepath)

    t0  = time.time()
    det = detector.detect(filepath, dataset=dataset)

    # Generate explanation for each incident
    incidents = det.get('incidents', [])
    for inc in incidents:
        inc_det = {
            'is_anomaly':    True,
            'anomaly_class': inc['anomaly_class'],
            'confidence':    inc['confidence'],
            'duration_sec':  inc['end_sec'] - inc['start_sec'],
            'avg_motion':    det.get('avg_motion', 0),
            'description':   inc['description'],
        }
        exp = explainer.explain(inc_det, dataset=dataset)
        inc['narrative']      = exp['narrative']
        inc['action']         = exp['action']
        inc['severity_label'] = exp['severity_label']
        inc['model']          = exp['model']

    # Overall explanation
    exp_overall = explainer.explain(det, dataset=dataset)
    elapsed     = round(time.time() - t0, 2)

    display_class = det['anomaly_class'] if bool(det['is_anomaly']) else 'Normal'

    entry = {
        'job_id':          job_id,
        'filename':        file.filename,
        'filepath':        filepath,
        'dataset':         dataset,
        'timestamp':       datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'processing_time': elapsed,
        'is_anomaly':      bool(det['is_anomaly']),
        'anomaly_class':   display_class,
        'raw_top_class':   det['anomaly_class'],
        'confidence':      float(det['confidence']),
        'confidence_pct':  round(float(det['confidence']) * 100, 1),
        'duration_sec':    det['duration_sec'],
        'frame_count':     int(det['frame_count']),
        'class_scores':    {k: float(v) for k, v in det['class_scores'].items()},
        'motion_scores':   [float(x) for x in det['motion_scores']],
        'avg_motion':      float(det['avg_motion']),
        'severity':        _severity(float(det['confidence']), bool(det['is_anomaly'])),
        'explanation':     exp_overall,
        'model_used':      det.get('model_used', 'unknown'),
        'incidents':       incidents,
        'incident_count':  len(incidents),
    }

    save_history(entry)
    return jsonify(entry)


@app.route('/api/stats')
def api_stats():
    return jsonify(compute_stats(load_history()))

@app.route('/api/history')
def api_history():
    return jsonify(load_history())

@app.route('/static/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)
    app.run(debug=True, port=5000)
