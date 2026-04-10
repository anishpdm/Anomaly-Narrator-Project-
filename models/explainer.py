"""
AnomalyNarrator — Explainer v3
Priority order (auto-detected, no config needed):
  1. Ollama local  — llama3.2 running on http://localhost:11434
  2. Groq API      — set GROQ_API_KEY env var
  3. Gemini API    — set GEMINI_API_KEY env var
  4. Template      — built-in fallback, always works

Ollama setup (one time):
    curl -fsSL https://ollama.com/install.sh | sh
    ollama pull llama3.2
    ollama serve          # keep running in a separate terminal
"""

import os
import requests

ACTIONS = {
    'Abuse':         'Alert security personnel immediately. Preserve video evidence for authorities.',
    'Arrest':        'Notify law enforcement liaison. Ensure officers have required support.',
    'Arson':         'Trigger fire alarm. Evacuate area. Contact fire services immediately.',
    'Assault':       'Dispatch security. Contact emergency services if injuries are suspected.',
    'Burglary':      'Lock down entry points. Alert security patrol. Preserve footage.',
    'Explosion':     'Initiate emergency evacuation. Seal perimeter. Call emergency services.',
    'Fighting':      'Dispatch security to de-escalate. Clear bystanders from area.',
    'Road Accident': 'Alert traffic management. Dispatch first aid. Contact emergency services.',
    'Robbery':       'Do NOT intervene directly. Call police immediately. Preserve all evidence.',
    'Shooting':      'Initiate lockdown immediately. Call emergency services. Do not approach.',
    'Shoplifting':   'Alert floor staff discreetly. Monitor suspect. Detain only if safe.',
    'Stealing':      'Alert security. Monitor suspect. Prepare footage for incident report.',
    'Vandalism':     'Dispatch security. Document damage. File incident and insurance reports.',
    'Anomaly':       'Dispatch security to investigate. Review footage. Log incident.',
    'Normal':        'Continue routine monitoring. No action required.',
}

SEVERITY_LABEL = {
    'high':   'CRITICAL - Immediate response required',
    'medium': 'WARNING - Operator review recommended',
    'low':    'NOTICE - Low confidence, verify manually',
    'none':   'CLEAR - No anomalous activity detected',
}

DATASET_CONTEXT = {
    'UCF-Crime':    'a real-world surveillance dataset with 13 crime categories',
    'ShanghaiTech': 'a campus surveillance dataset with binary anomaly labels',
    'CUHK Avenue':  'an avenue pedestrian surveillance dataset with binary anomaly labels',
}

OLLAMA_URL  = 'http://localhost:11434'
OLLAMA_MODEL = 'llama3.2'


class AnomalyExplainer:
    def __init__(self):
        self.mode   = 'template'
        self.client = None

        # ── 1. Try Ollama (local, no key needed) ──────────────────
        if self._ollama_available():
            self.mode = 'llm-local'
            print(f'[Explainer] Ollama ready — using {OLLAMA_MODEL} (local, free).')
            return

        # ── 2. Try Groq ───────────────────────────────────────────
        groq_key = os.environ.get('GROQ_API_KEY', '').strip()
        if groq_key:
            try:
                from groq import Groq
                self.client = Groq(api_key=groq_key)
                self.mode   = 'groq'
                print('[Explainer] Groq API ready (llama-3.1-8b-instant).')
                return
            except Exception as e:
                print(f'[Explainer] Groq init failed: {e}')

        # ── 3. Try Gemini ─────────────────────────────────────────
        gemini_key = os.environ.get('GEMINI_API_KEY', '').strip()
        if gemini_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=gemini_key)
                self.client = genai.GenerativeModel('gemini-1.5-flash')
                self.mode   = 'gemini'
                print('[Explainer] Gemini API ready (gemini-1.5-flash).')
                return
            except Exception as e:
                print(f'[Explainer] Gemini init failed: {e}')

        # ── 4. Template fallback ──────────────────────────────────
        print('[Explainer] Using built-in template engine.')
        print('[Explainer] For LLM reports, run:')
        print('[Explainer]   ollama pull llama3.2 && ollama serve')

    # ── Ollama check ─────────────────────────────────────────────
    def _ollama_available(self):
        """Ping Ollama and verify llama3.2 is pulled."""
        try:
            # Check server is up
            r = requests.get(f'{OLLAMA_URL}/api/tags', timeout=2)
            if r.status_code != 200:
                return False
            # Check model exists
            models = [m['name'] for m in r.json().get('models', [])]
            available = any(OLLAMA_MODEL in m for m in models)
            if not available:
                print(f'[Explainer] Ollama running but {OLLAMA_MODEL} not found.')
                print(f'[Explainer] Run:  ollama pull {OLLAMA_MODEL}')
            return available
        except Exception:
            return False

    # ── Shared prompt ─────────────────────────────────────────────
    def _build_prompt(self, det, dataset):
        cls      = det['anomaly_class']
        conf     = round(float(det['confidence']) * 100, 1)
        dur      = det['duration_sec']
        motion   = float(det['avg_motion'])
        desc     = det['description']
        ds_ctx   = DATASET_CONTEXT.get(dataset, dataset)
        motion_l = 'high' if motion > 3 else ('moderate' if motion > 1 else 'low')

        if det['is_anomaly']:
            return (
                f"You are a professional surveillance AI incident reporting system.\n\n"
                f"A dual-stream vision transformer (ResNet-50 + X-CLIP) analyzed "
                f"a video clip from {ds_ctx}.\n\n"
                f"Detection result:\n"
                f"  Event      : {cls}\n"
                f"  Confidence : {conf}%\n"
                f"  Duration   : {dur} seconds\n"
                f"  Motion     : {motion_l} (avg optical flow: {motion:.2f})\n"
                f"  Description: {desc}\n\n"
                f"Write a professional 2-sentence incident report for a security operator. "
                f"Be factual and concise. End with the recommended immediate action. "
                f"Do not use bullet points, headers, or markdown."
            )
        else:
            return (
                f"A surveillance AI analyzed a {dur}-second video clip from {ds_ctx}.\n"
                f"Result: Normal activity — no anomaly detected. Motion level: {motion_l}.\n\n"
                f"Write exactly one professional sentence confirming normal status "
                f"for the security log. No markdown."
            )

    # ── Ollama generate ───────────────────────────────────────────
    def _ollama_generate(self, prompt):
        payload = {
            'model': 'LLM Decoder',
            'prompt': prompt,
            'stream': False,
            'options': {
                'temperature': 0.3,
                'num_predict': 180,
                'stop': ['\n\n', '###'],
            }
        }
        r = requests.post(
            f'{OLLAMA_URL}/api/generate',
            json=payload,
            timeout=60
        )
        r.raise_for_status()
        text = r.json().get('response', '').strip()
        # Clean up any markdown that slips through
        text = text.replace('**', '').replace('##', '').replace('* ', '').strip()
        return text

    # ── Groq generate ─────────────────────────────────────────────
    def _groq_generate(self, prompt):
        resp = self.client.chat.completions.create(
            model='llama-3.1-8b-instant',
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=180,
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()

    # ── Gemini generate ───────────────────────────────────────────
    def _gemini_generate(self, prompt):
        response = self.client.generate_content(prompt)
        return response.text.strip()

    # ── Template fallback ─────────────────────────────────────────
    def _template(self, det, dataset):
        cls    = det['anomaly_class']
        conf   = round(float(det['confidence']) * 100, 1)
        dur    = det['duration_sec']
        motion = float(det['avg_motion'])
        desc   = det['description']
        ml     = 'elevated' if motion > 3 else ('moderate' if motion > 1 else 'minimal')

        if not det['is_anomaly']:
            return (
                f"Surveillance analysis complete for {dataset} clip ({dur}s). "
                f"No anomalous activity detected — motion levels remain {ml}, "
                f"consistent with normal scene behavior. No action required."
            )

        severity_labels = {
            'Shooting':      'Extreme threat',
            'Explosion':     'Extreme threat',
            'Assault':       'High-severity incident',
            'Fighting':      'High-severity incident',
            'Robbery':       'High-severity incident',
            'Arson':         'High-severity incident',
            'Abuse':         'Moderate-severity incident',
            'Burglary':      'Moderate-severity incident',
            'Arrest':        'Law enforcement activity',
            'Road Accident': 'Emergency situation',
            'Shoplifting':   'Low-severity incident',
            'Stealing':      'Low-severity incident',
            'Vandalism':     'Property crime',
            'Anomaly':       'Anomalous activity',
        }
        label = severity_labels.get(cls, 'Anomalous activity')
        return (
            f"{label} detected: {cls.upper()} identified with {conf}% confidence "
            f"over a {dur}-second {dataset} surveillance clip. "
            f"{desc} Motion analysis indicates {ml} activity across the scene. "
            f"{ACTIONS.get(cls, 'Operator review recommended.')}"
        )

    # ── Severity helper ───────────────────────────────────────────
    @staticmethod
    def _sev(conf, is_anomaly):
        if not is_anomaly:        return 'none'
        if float(conf) >= 0.85:   return 'high'
        if float(conf) >= 0.60:   return 'medium'
        return 'low'

    # ── Main entry ────────────────────────────────────────────────
    def explain(self, det, dataset='UCF-Crime'):
        sev_key   = self._sev(det['confidence'], det['is_anomaly'])
        narrative = ''
        model_tag = 'LLM Decoder'

        if self.mode == 'llm-local':
            try:
                narrative = self._ollama_generate(self._build_prompt(det, dataset))
            except Exception as e:
                print(f'[Explainer] Ollama error: {e} — using template.')
                narrative = self._template(det, dataset)
                model_tag = 'Rule Engine'

        elif self.mode == 'llm-cloud':
            try:
                narrative = self._groq_generate(self._build_prompt(det, dataset))
            except Exception as e:
                print(f'[Explainer] Groq error: {e} — using template.')
                narrative = self._template(det, dataset)
                model_tag = 'Rule Engine'

        elif self.mode == 'llm-cloud':
            try:
                narrative = self._gemini_generate(self._build_prompt(det, dataset))
            except Exception as e:
                print(f'[Explainer] Gemini error: {e} — using template.')
                narrative = self._template(det, dataset)
                model_tag = 'Rule Engine'

        else:
            narrative = self._template(det, dataset)

        return {
            'narrative':      narrative,
            'action':         ACTIONS.get(det['anomaly_class'], 'No action required.'),
            'severity_key':   sev_key,
            'severity_label': SEVERITY_LABEL[sev_key],
            'model':          model_tag,
        }
