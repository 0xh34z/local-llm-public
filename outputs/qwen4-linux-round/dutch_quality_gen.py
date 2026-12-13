#!/usr/bin/env python3
"""Greedy Dutch generations from both quants for side-by-side review. Writes dutch-quality-gen.json."""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import llm  # noqa: E402

PROMPTS = [
    'Verbeter de spel- en grammaticafouten in deze tekst en leg elke correctie kort uit: '
    '"Ik wordt morgen gebelt door de gemeente. Hij vind dat ik te laat ben geweest met het aanvragen, '
    'maar ik heb alles op tijd verstuurt. Als ik het niet had gedaan zou ik het begrijpen."',
    'Schrijf een korte, formele e-mail aan de huurcommissie waarin je bezwaar maakt tegen een huurverhoging van 9%.',
    'Leg aan een middelbare scholier uit wat inflatie is, met een voorbeeld uit het dagelijks leven. Maximaal 150 woorden.',
    'Vertaal naar natuurlijk Nederlands (geen letterlijke vertaling): "We\'re running behind schedule, so let\'s '
    'cut to the chase and table the remaining items for next week."',
    'Wat betekenen deze Nederlandse uitdrukkingen? Geef bij elk een voorbeeldzin: "de kat uit de boom kijken", '
    '"met de deur in huis vallen", "iets door de vingers zien".',
    'Vat in drie zinnen samen waarom de Afsluitdijk belangrijk was voor Nederland.',
]
MODELS = ['Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf']
PORT = 9956


def post(body):
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


out = {}
for m in MODELS:
    proc = subprocess.Popen([sys.executable, str(ROOT / 'llm.py'), '--port', str(PORT), '--model', f'models/{m}',
                             '--context', '16384', '--log-path', str(ROOT / 'work' / 'dq.log')],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(180):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2)
            break
        except Exception:
            time.sleep(1)
    out[m] = []
    for p in PROMPTS:
        d = post({'messages': [{'role': 'user', 'content': p}], 'temperature': 0, 'max_tokens': 500,
                  'chat_template_kwargs': {'enable_thinking': False}})
        out[m].append(d['choices'][0]['message']['content'])
    subprocess.run([sys.executable, str(ROOT / 'llm.py'), '--port', str(PORT), '--stop'], capture_output=True)
    proc.wait(timeout=60)
(ROOT / 'outputs' / 'qwen4-linux-round' / 'dutch-quality-gen.json').write_text(
    json.dumps({'prompts': PROMPTS, 'outputs': out}, ensure_ascii=False, indent=1), encoding='utf-8')
print('saved')
