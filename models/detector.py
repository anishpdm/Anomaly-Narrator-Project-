"""
AnomalyNarrator — Detector v9
Key fixes:
  - Short clips (< 60s): single window, lower thresholds, aggressive motion detection
  - Sustained motion detection: fights show constant high motion, not just spikes
  - Lower anomaly threshold for short clips (0.10 vs 0.15 for long)
  - Motion override triggers earlier on short clips (0.45 conf vs 0.60)
"""

import cv2
import numpy as np
import torch
import base64
import io
from PIL import Image

XCLIP_PROMPTS = {
    'UCF-Crime': [
        'normal traffic driving people walking nothing unusual happening',
        'person physically abusing beating hurting another person',
        'police officers handcuffing arresting a suspect on the ground',
        'fire flames building burning arson deliberately set on fire',
        'violent assault person being punched kicked attacked violently',
        'burglar breaking into house entering through window forced entry',
        'large explosion blast fire smoke debris flying through the air',
        'two or more people punching kicking brawling fighting in the street',
        'car crash vehicle collision road traffic accident cars smashing',
        'armed robbery person threatening victim stealing with force weapon',
        'gunshots gun being fired shooting incident people running screaming',
        'person hiding merchandise under clothing shoplifting in retail store',
        'person grabbing snatching stealing someone bag property pickpocket',
        'graffiti spraying on wall breaking windows property damage vandalism',
    ],
    'ShanghaiTech': [
        'people walking normally on university campus sidewalk',
        'person running chasing fighting throwing objects campus anomaly',
    ],
    'CUHK Avenue': [
        'pedestrians walking normally along avenue pathway',
        'person running throwing objects behaving abnormally on avenue',
    ],
}

DISPLAY_LABELS = {
    'UCF-Crime': [
        'Normal', 'Abuse', 'Arrest', 'Arson', 'Assault',
        'Burglary', 'Explosion', 'Fighting', 'Road Accident',
        'Robbery', 'Shooting', 'Shoplifting', 'Stealing', 'Vandalism',
    ],
    'ShanghaiTech': ['Normal', 'Anomaly'],
    'CUHK Avenue':  ['Normal', 'Anomaly'],
}

CLASS_INFO = {
    'Abuse':         ('Physical or verbal abuse toward a person',         'high'),
    'Arrest':        ('Law enforcement arresting an individual',           'medium'),
    'Arson':         ('Deliberate ignition of fire on property',          'high'),
    'Assault':       ('Physical attack on one or more individuals',       'high'),
    'Burglary':      ('Unauthorized entry with criminal intent',          'medium'),
    'Explosion':     ('Sudden violent detonation or blast event',         'high'),
    'Fighting':      ('Physical altercation between persons',             'high'),
    'Road Accident': ('Collision or crash involving vehicles',            'medium'),
    'Robbery':       ('Theft using force or intimidation',                'high'),
    'Shooting':      ('Discharge of firearm at person or property',       'high'),
    'Shoplifting':   ('Concealment or theft of retail merchandise',       'low'),
    'Stealing':      ('Unauthorized taking of property',                  'low'),
    'Vandalism':     ('Deliberate destruction of property',               'medium'),
    'Normal':        ('No anomalous activity detected',                   'none'),
    'Anomaly':       ('Unusual or suspicious activity detected in scene', 'medium'),
}

CLASS_SEVERITY = {
    'Shooting':'high','Explosion':'high','Assault':'high','Fighting':'high',
    'Robbery':'high','Arson':'high','Abuse':'high',
    'Burglary':'medium','Arrest':'medium','Road Accident':'medium',
    'Vandalism':'medium','Anomaly':'medium',
    'Shoplifting':'low','Stealing':'low','Normal':'none',
}

XCLIP_TEMPERATURE = 0.07
ANOMALY_THRESHOLD_LONG  = {'UCF-Crime': 0.15, 'ShanghaiTech': 0.40, 'CUHK Avenue': 0.40}
ANOMALY_THRESHOLD_SHORT = {'UCF-Crime': 0.10, 'ShanghaiTech': 0.30, 'CUHK Avenue': 0.30}
SHORT_CLIP_SEC = 60
WINDOW_SEC     = 20
WINDOW_OVERLAP = 0.4
MIN_GAP_SEC    = 10
MAX_INCIDENTS  = 10
THUMB_SIZE     = (640, 360)


class AnomalyDetector:
    N_FRAMES = 8

    def __init__(self):
        self.device    = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model     = None
        self.processor = None
        self.mode      = 'heuristic'
        print(f'[Detector] device={self.device}')
        self._load_model()

    def _load_model(self):
        try:
            from transformers import XCLIPProcessor, XCLIPModel
            print('[Detector] Loading X-CLIP...')
            self.processor = XCLIPProcessor.from_pretrained('microsoft/xclip-base-patch32')
            self.model     = XCLIPModel.from_pretrained('microsoft/xclip-base-patch32').to(self.device)
            self.model.eval()
            self.mode = 'xclip'
            print('[Detector] X-CLIP ready.')
            return
        except Exception as e:
            print(f'[Detector] X-CLIP failed: {e}')
        try:
            from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
            print('[Detector] Loading VideoMAE...')
            self.processor = VideoMAEImageProcessor.from_pretrained('MCG-NJU/videomae-base-finetuned-kinetics')
            self.model = VideoMAEForVideoClassification.from_pretrained('MCG-NJU/videomae-base-finetuned-kinetics').to(self.device)
            self.model.eval()
            self.mode = 'videomae'
            print('[Detector] VideoMAE ready.')
            return
        except Exception as e:
            print(f'[Detector] VideoMAE failed: {e}')
        print('[Detector] Using motion heuristic. pip install transformers to enable X-CLIP.')

    def _get_info(self, cap):
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS) or 25.0)

    def _read_frame(self, cap, idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, f = cap.read()
        return cv2.cvtColor(f, cv2.COLOR_BGR2RGB) if ok else None

    def _sample_uniform(self, cap, start, end, n):
        idxs = np.linspace(start, max(end - 1, start), n, dtype=int)
        return [f for i in idxs if (f := self._read_frame(cap, i)) is not None]

    def _sample_motion_weighted(self, cap, start, end, n):
        coarse = self._sample_uniform(cap, start, end, min(48, max(end - start, n)))
        if len(coarse) < 4:
            return coarse
        motion  = self._flow_scores(coarse)
        top_idx = sorted(np.argsort(motion)[-n:])
        return [coarse[i] for i in top_idx]

    def _flow_scores(self, frames):
        if len(frames) < 2:
            return [0.0] * len(frames)
        scores = [0.0]
        prev   = cv2.resize(cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY), (112, 112))
        for f in frames[1:]:
            cur  = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (112, 112))
            flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            scores.append(float(np.mean(np.hypot(flow[..., 0], flow[..., 1]))))
            prev = cur
        return scores

    def _dense_flow_timeline(self, cap, total, n=64):
        frames = self._sample_uniform(cap, 0, total, n + 1)
        return self._flow_scores(frames)

    def _capture_screenshot(self, cap, frame_idx):
        f = self._read_frame(cap, frame_idx)
        if f is None:
            return None
        img = Image.fromarray(f).resize(THUMB_SIZE, Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=80)
        return base64.b64encode(buf.getvalue()).decode('utf-8')

    def _motion_anomaly(self, arr, dataset, is_short=False):
        arr = np.array(arr, dtype=float)
        if len(arr) < 2:
            return False, 'Normal', 0.0
        mean_m = float(np.mean(arr))
        std_m  = float(np.std(arr))
        max_m  = float(np.max(arr))
        diffs  = np.abs(np.diff(arr))
        max_d  = float(np.max(diffs)) if len(diffs) else 0.0
        # Spike: frame much higher than mean (crash/explosion pattern)
        spike_thr = max(mean_m * 2.0, 2.5) if is_short else max(mean_m * 2.5, 3.0)
        spikes    = int(np.sum(arr > spike_thr))

        # Sustained: ABSOLUTE threshold — fight/assault = uniformly high motion
        # Must use absolute not relative, because fight mean IS high so relative misses it
        FIGHT_ABS    = 2.0   # above this = active fighting motion
        ASSAULT_ABS  = 1.5   # above this = active physical confrontation
        sust_fight   = int(np.sum(arr > FIGHT_ABS))
        sust_assault = int(np.sum(arr > ASSAULT_ABS))
        sust_frac    = sust_fight / max(len(arr), 1)

        # Sudden jump between frames (crash/explosion)
        jump_thr = mean_m * 1.8 + 1.0 if is_short else mean_m * 2.0 + 1.5
        jump     = max_d > jump_thr

        # Anomaly flag
        if is_short:
            is_a = (spikes >= 1) or jump or (sust_frac >= 0.35 and mean_m > 1.5) or (mean_m > 3.0)
        else:
            is_a = (spikes >= 1) or jump or (std_m > 1.8 and mean_m > 1.5) or (sust_frac >= 0.5 and mean_m > 2.0)

        if dataset == 'UCF-Crime':
            # is_a: more inclusive trigger
            is_a = (spikes >= 1) or jump or (mean_m > 3.0) or                    (std_m > 1.2 and mean_m > 1.2) or (mean_m >= 1.5)

            # Road Accident: spike in otherwise calm scene (crash pattern)
            if max_m > 10.0 or (spikes >= 1 and max_m > 7.0):
                cls  = 'Road Accident'
                conf = min(0.88, 0.55 + max_m * 0.02)
            elif jump and max_m > 5.0:
                # Sudden large jump = crash (not explosion which needs calm scene)
                cls  = 'Road Accident'
                conf = min(0.82, 0.48 + max_d * 0.04)
            # Fighting: high sustained mean + not a spike pattern
            elif mean_m > 4.5 and max_m > 5.0 and std_m < 2.0:
                # Very high uniform motion = sustained fight
                cls  = 'Fighting'
                conf = min(0.88, 0.52 + mean_m * 0.07)
            elif mean_m > 4.0 and max_m > 4.5:
                cls  = 'Fighting'
                conf = min(0.88, 0.52 + mean_m * 0.07)
            # Assault: moderate-high sustained motion
            elif mean_m > 2.8:
                cls  = 'Assault'
                conf = min(0.78, 0.44 + mean_m * 0.06)
            # Abuse: moderate motion
            elif mean_m > 2.0 and is_a:
                cls  = 'Abuse'
                conf = min(0.62, 0.38 + mean_m * 0.05)
            # Vandalism: low-moderate anomalous motion
            elif is_a and mean_m > 1.2:
                cls  = 'Vandalism'
                conf = min(0.55, 0.30 + std_m * 0.08)
            elif is_a:
                cls  = 'Vandalism'
                conf = 0.32
            else:
                cls  = 'Normal'
                conf = max(0.10, 1.0 - mean_m / 4.0)
        else:
            cls  = 'Anomaly' if is_a else 'Normal'
            conf = min(0.85, mean_m / 4.0 + sust_frac * 0.4) if is_a else 0.80
        print(f'[Detector] Motion: mean={mean_m:.2f} std={std_m:.2f} max={max_m:.2f} '
              f'spikes={spikes} sustained={sust_fight}/{len(arr)}({sust_frac:.2f}) '
              f'jump={jump} short={is_short} → {cls}({conf*100:.1f}%)')
        return is_a, cls, float(conf)

    def _xclip_infer(self, frames, dataset):
        # Filter None frames and ensure we have exactly N_FRAMES PIL images
        valid = [f for f in frames if f is not None]
        if len(valid) < 2:
            return None
        # X-CLIP requires exactly 8 frames — pad or trim
        while len(valid) < self.N_FRAMES:
            valid.append(valid[-1])   # repeat last frame to pad
        valid = valid[:self.N_FRAMES]
        pil_frames = [Image.fromarray(f) for f in valid]
        inputs = self.processor(text=XCLIP_PROMPTS[dataset], videos=pil_frames,
                                return_tensors='pt', padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits_per_video.squeeze(0) / XCLIP_TEMPERATURE
        return torch.softmax(logits, dim=-1).cpu().numpy()

    def _heuristic_infer(self, frames, motion_scores, dataset):
        labels = DISPLAY_LABELS[dataset]
        avg_m  = float(np.mean(motion_scores)) if motion_scores else 0.0
        max_m  = float(np.max(motion_scores))  if motion_scores else 0.0
        std_m  = float(np.std(motion_scores))  if motion_scores else 0.0
        edges  = [float(np.mean(cv2.Canny(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), 50, 150))) / 255.0
                  for f in frames]
        avg_e  = float(np.mean(edges)) if edges else 0.0
        if dataset == 'UCF-Crime':
            sc = np.zeros(len(labels))
            sc[labels.index('Normal')]       = max(0.01, 1.0 - avg_m / 3.0)
            sc[labels.index('Fighting')]     = min(0.9, avg_m / 2.0 * std_m + avg_m * 0.2)
            sc[labels.index('Road Accident')]= min(0.9, avg_m / 2.5 * avg_e * 2.5)
            sc[labels.index('Assault')]      = min(0.9, max_m / 5.0 + avg_m * 0.15)
            sc[labels.index('Explosion')]    = min(0.9, max_m / 4.0 * 0.4)
            sc[labels.index('Vandalism')]    = min(0.9, std_m * 0.8)
            sc[labels.index('Robbery')]      = min(0.9, avg_m * 0.4)
            sc[labels.index('Stealing')]     = min(0.9, avg_m * 0.3)
            sc[labels.index('Shoplifting')]  = min(0.9, (1.0 - avg_m / 4.0) * avg_e)
            sc[labels.index('Arson')]        = min(0.9, avg_e * std_m)
            sc[labels.index('Shooting')]     = min(0.9, max_m / 6.0 * 0.5)
            sc[labels.index('Abuse')]        = min(0.9, avg_m * 0.35)
            sc[labels.index('Arrest')]       = min(0.9, avg_m * 0.30)
            sc[labels.index('Burglary')]     = min(0.9, avg_m * 0.5 + avg_e * 0.3)
            sc = np.clip(sc, 0.01, 1.0)
        else:
            sc = np.array([max(0.1, 1.0 - avg_m / 3.0), min(0.9, avg_m / 2.5)])
        return sc / sc.sum()

    def _combine(self, xclip_p, mot_cls, mot_conf, mot_is_a, dataset):
        labels    = DISPLAY_LABELS[dataset]
        mot_probs = np.ones(len(labels)) * 0.01
        if mot_cls in labels:
            mot_probs[labels.index(mot_cls)] = mot_conf
        mot_probs /= mot_probs.sum()
        xclip_cls  = labels[int(np.argmax(xclip_p))]
        xclip_conf = float(np.max(xclip_p))
        if mot_is_a and mot_conf > 0.55:       w_m, w_x = 0.60, 0.40
        elif mot_is_a and xclip_cls != 'Normal': w_m, w_x = 0.50, 0.50
        elif xclip_cls == mot_cls and xclip_conf > 0.30: w_m, w_x = 0.20, 0.80
        else:                                   w_m, w_x = 0.40, 0.60
        combined = w_x * xclip_p + w_m * mot_probs
        return combined / combined.sum()

    @staticmethod
    def _fmt_time(seconds):
        s = int(seconds)
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        return f'{h:02d}:{m:02d}:{sec:02d}' if h else f'{m:02d}:{sec:02d}'

    def _analyse_window(self, cap, w_start, w_end, dataset, is_short):
        w_frames_flow = self._sample_uniform(cap, w_start, w_end, 17)
        w_motion      = self._flow_scores(w_frames_flow)
        mot_is_a, mot_cls, mot_conf = self._motion_anomaly(w_motion, dataset, is_short)
        try:
            if self.mode == 'xclip':
                best = self._sample_motion_weighted(cap, w_start, w_end, self.N_FRAMES)
                if not best:
                    xp = None
                else:
                    xp = self._xclip_infer(best, dataset)
                    # _xclip_infer returns None if frames invalid
            else:
                best = self._sample_uniform(cap, w_start, w_end, 16)
                xp = self._heuristic_infer(best, w_motion, dataset) if best else None
        except Exception as e:
            print(f'[Detector] Window error: {e}'); xp = None
        labels = DISPLAY_LABELS[dataset]
        if xp is not None:
            probs = self._combine(xp, mot_cls, mot_conf, mot_is_a, dataset)
        else:
            probs = np.ones(len(labels)) * 0.01
            if mot_cls in labels: probs[labels.index(mot_cls)] = mot_conf
            probs /= probs.sum()
        pred_idx   = int(np.argmax(probs))
        cls        = labels[pred_idx]
        conf       = float(probs[pred_idx])
        thresh     = ANOMALY_THRESHOLD_SHORT[dataset] if is_short else ANOMALY_THRESHOLD_LONG[dataset]
        is_anomaly = cls != 'Normal' and conf > thresh
        override_thr = 0.45 if is_short else 0.60
        if mot_is_a and mot_conf >= override_thr and not is_anomaly:
            print(f'[Detector] Motion override → {mot_cls}({mot_conf*100:.1f}%)')
            cls = mot_cls; conf = mot_conf; is_anomaly = True
            if mot_cls in labels:
                probs[labels.index('Normal')] *= 0.3
                probs[labels.index(mot_cls)]   = mot_conf
            probs /= probs.sum()
        peak_frame = w_start + int(np.argmax(w_motion)) if w_motion else w_start
        return cls, conf, probs, is_anomaly, peak_frame, w_motion

    def _merge(self, raw, min_gap_f):
        if not raw: return []
        srt    = sorted(raw, key=lambda x: x['start_frame'])
        merged = [srt[0]]
        for cur in srt[1:]:
            prev = merged[-1]
            if cur['start_frame'] - prev['end_frame'] < min_gap_f:
                if cur['conf'] > prev['conf']:
                    merged[-1] = {**cur, 'start_frame': prev['start_frame'],
                                  'end_frame': max(prev['end_frame'], cur['end_frame'])}
                else:
                    merged[-1]['end_frame'] = max(prev['end_frame'], cur['end_frame'])
            else:
                merged.append(cur)
        return merged

    def detect(self, path, dataset='UCF-Crime'):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened(): return self._null(dataset)
        total_frames, fps = self._get_info(cap)
        if total_frames == 0 or fps == 0: cap.release(); return self._null(dataset)
        duration  = round(total_frames / fps, 2)
        is_short  = duration < SHORT_CLIP_SEC
        print(f'[Detector] Video: {duration:.1f}s | fps={fps:.0f} | short={is_short} | dataset={dataset}')
        motion_timeline = self._dense_flow_timeline(cap, total_frames, 64)
        frames_per_w = int(WINDOW_SEC * fps)
        step         = max(1, int(frames_per_w * (1 - WINDOW_OVERLAP)))
        min_gap_f    = int(MIN_GAP_SEC * fps)
        if total_frames <= frames_per_w:
            windows = [(0, total_frames)]
        else:
            windows, s = [], 0
            while s < total_frames:
                e = min(s + frames_per_w, total_frames)
                windows.append((s, e))
                if e >= total_frames: break
                s += step
        print(f'[Detector] {len(windows)} window(s)')
        raw_incidents = []
        for w_start, w_end in windows:
            cls, conf, probs, is_anomaly, peak_frame, w_motion = \
                self._analyse_window(cap, w_start, w_end, dataset, is_short)
            if is_anomaly:
                raw_incidents.append({'start_frame': w_start, 'end_frame': w_end,
                    'peak_frame': peak_frame, 'cls': cls, 'conf': conf,
                    'probs': probs, 'w_motion': w_motion})
        cap.release()
        merged = self._merge(raw_incidents, min_gap_f)
        cap2   = cv2.VideoCapture(path)
        labels = DISPLAY_LABELS[dataset]
        incidents_out = []
        for inc in merged[:MAX_INCIDENTS]:
            shot   = self._capture_screenshot(cap2, inc['peak_frame'])
            probs  = inc['probs']
            top6   = np.argsort(probs)[::-1][:6]
            scores = {labels[i]: round(float(probs[i]) * 100, 2) for i in top6}
            desc, _= CLASS_INFO.get(inc['cls'], ('Activity detected', 'medium'))
            incidents_out.append({
                'incident_id':    len(incidents_out) + 1,
                'anomaly_class':  inc['cls'],
                'confidence':     float(inc['conf']),
                'confidence_pct': round(float(inc['conf']) * 100, 1),
                'start_sec':      round(inc['start_frame'] / fps, 1),
                'end_sec':        round(inc['end_frame']   / fps, 1),
                'peak_sec':       round(inc['peak_frame']  / fps, 1),
                'start_ts':       self._fmt_time(inc['start_frame'] / fps),
                'end_ts':         self._fmt_time(inc['end_frame']   / fps),
                'peak_ts':        self._fmt_time(inc['peak_frame']  / fps),
                'class_scores':   scores,
                'description':    desc,
                'severity':       CLASS_SEVERITY.get(inc['cls'], 'medium'),
                'screenshot_b64': shot,
            })
        cap2.release()
        is_anomaly = len(incidents_out) > 0
        top_inc    = incidents_out[0] if incidents_out else None
        top_cls    = top_inc['anomaly_class'] if top_inc else 'Normal'
        top_conf   = top_inc['confidence']    if top_inc else 0.0
        agg = np.zeros(len(labels))
        if incidents_out:
            for i in range(len(incidents_out)): agg = np.maximum(agg, merged[i]['probs'])
            agg /= max(agg.sum(), 1e-9)
        else:
            agg[0] = 1.0
        top6     = np.argsort(agg)[::-1][:6]
        c_scores = {labels[i]: round(float(agg[i]) * 100, 2) for i in top6}
        print(f'[Detector] Done → {len(incidents_out)} incident(s) | {top_cls}({top_conf*100:.1f}%)')
        return {
            'is_anomaly': is_anomaly, 'anomaly_class': top_cls, 'confidence': top_conf,
            'duration_sec': duration, 'frame_count': int(total_frames),
            'class_scores': c_scores, 'motion_scores': [round(float(m), 3) for m in motion_timeline],
            'avg_motion': round(float(np.mean(motion_timeline)), 3),
            'description': CLASS_INFO.get(top_cls, ('',))[0],
            'dataset': dataset, 'model_used': self.mode,
            'incidents': incidents_out, 'incident_count': len(incidents_out),
        }

    def _null(self, dataset):
        return {'is_anomaly': False, 'anomaly_class': 'Normal', 'confidence': 0.0,
                'duration_sec': 0.0, 'frame_count': 0, 'class_scores': {},
                'motion_scores': [], 'avg_motion': 0.0,
                'description': 'Could not open video.', 'dataset': dataset,
                'model_used': self.mode, 'incidents': [], 'incident_count': 0}
