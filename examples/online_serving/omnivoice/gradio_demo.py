"""Gradio demo for OmniVoice with gapless streaming audio playback.

Uses a same-origin FastAPI proxy plus a browser AudioWorklet player to
stream raw PCM audio from `/v1/audio/speech` without the chunk gaps that
occur with Gradio's built-in streaming audio component.

The OmniVoice online serving path currently focuses on auto-voice TTS.
This demo mirrors the official OmniVoice Space more closely by exposing:
text input, official language hints, auto/clone/design modes, streaming
playback, and non-streaming audio format selection.

Usage:
    # Start the vLLM server first (see run_server.sh), then:
    python gradio_demo.py --api-base http://localhost:8091
"""

import argparse
import base64
import io
import json
import logging
import mimetypes
import os
import tempfile
import threading
import time
from urllib.parse import unquote, urlparse

try:
    import gradio as gr
except ImportError:
    raise ImportError("gradio is required to run this demo. Install it with: pip install 'vllm-omni[demo]'") from None
import httpx
import numpy as np
import soundfile as sf
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse

try:
    import torch
except ImportError:
    torch = None

try:
    import whisper
except ImportError:
    whisper = None

logger = logging.getLogger(__name__)

PCM_SAMPLE_RATE = 24000
DEFAULT_API_BASE = "http://localhost:8091"
WHISPER_MODEL_NAME = "turbo"
_WHISPER_MODEL = None
_WHISPER_MODEL_LOCK = threading.Lock()
_WHISPER_TRANSCRIBE_LOCK = threading.Lock()
DEBUG_CLONE = os.environ.get("OMNIVOICE_DEBUG_CLONE", "").lower() in {"1", "true", "yes", "on"}
_ALL_LANGUAGE_HINTS_TEXT = """
Abadi
Abkhazian
Abron
Abua
Adamawa Fulfulde
Adyghe
Afade
Afrikaans
Agwagwune
Aja (Benin)
Akebu
Alago
Albanian
Algerian Arabic
Algerian Saharan Arabic
Ambo-Pasco Quechua
Ambonese Malay
Amdo Tibetan
Amharic
Anaang
Angika
Antankarana Malagasy
Aragonese
Arbëreshë Albanian
Arequipa-La Unión Quechua
Armenian
Ashe
Ashéninka Perené
Askopan
Assamese
Asturian
Atayal
Awak
Ayacucho Quechua
Azerbaijani
Baatonum
Bacama
Bade
Bafia
Bafut
Bagirmi Fulfulde
Bago-Kusuntu
Baharna Arabic
Bakoko
Balanta-Ganja
Balti
Bamenyam
Bamun
Bangwinji
Banjar
Bankon
Baoulé
Bara Malagasy
Barok
Basa (Cameroon)
Basa (Nigeria)
Bashkir
Basque
Batak Mandailing
Batanga
Bateri
Bats
Bayot
Bebele
Belarusian
Bengali
Betawi
Bhili
Bhojpuri
Bilur
Bima
Bodo
Boghom
Bokyi
Bomu
Bondei
Borgu Fulfulde
Bosnian
Brahui
Braj
Breton
Buduma
Buginese
Bukharic
Bulgarian
Bulu (Cameroon)
Bundeli
Bunun
Bura-Pabir
Burak
Burmese
Burushaski
Cacaloxtepec Mixtec
Cajatambo North Lima Quechua
Cakfem-Mushere
Cameroon Pidgin
Campidanese Sardinian
Cantonese
Catalan
Cebuano
Cen
Central Kurdish
Central Nahuatl
Central Pame
Central Pashto
Central Puebla Nahuatl
Central Tarahumara
Central Yupik
Central-Eastern Niger Fulfulde
Chadian Arabic
Chichewa
Chichicapan Zapotec
Chiga
Chimalapa Zoque
Chimborazo Highland Quichua
Chinese
Chiquián Ancash Quechua
Chitwania Tharu
Chokwe
Chuvash
Cibak
Coastal Konjo
Copainalá Zoque
Cornish
Corongo Ancash Quechua
Croatian
Cross River Mbembe
Cuyamecalco Mixtec
Czech
Dadiya
Dagbani
Dameli
Danish
Dargwa
Dazaga
Deccan
Degema
Dera (Nigeria)
Dghwede
Dhatki
Dhivehi
Dhofari Arabic
Dijim-Bwilim
Dogri
Domaaki
Dotyali
Duala
Dutch
DũYa
Dyula
Eastern Balochi
Eastern Bolivian Guaraní
Eastern Egyptian Bedawi Arabic
Eastern Krahn
Eastern Mari
Eastern Yiddish
Ebrié
Eggon
Egyptian Arabic
Ejagham
Eleme
Eloyi
Embu
English
Erzya
Esan
Esperanto
Estonian
Eton (Cameroon)
Ewondo
Extremaduran
Fang (Equatorial Guinea)
Fanti
Farefare
Fe'fe'
Filipino
Filomena Mata-Coahuitlán Totonac
Finnish
Fipa
French
Fulah
Galician
Gambian Wolof
Ganda
Garhwali
Gawar-Bati
Gawri
Gbagyi
Gbari
Geji
Gen
Georgian
German
Geser-Gorom
Gheg Albanian
Ghomálá'
Gidar
Glavda
Goan Konkani
Goaria
Goemai
Gola
Greek
Guarani
Guduf-Gava
Guerrero Amuzgo
Gujarati
Gujari
Gulf Arabic
Gurgula
Gusii
Gusilay
Gweno
Güilá Zapotec
Hadothi
Hahon
Haitian
Hakha Chin
Hakö
Halia
Hausa
Hawaiian
Hazaragi
Hebrew
Hemba
Herero
Highland Konjo
Hijazi Arabic
Hindi
Huarijio
Huautla Mazatec
Huaxcaleca Nahuatl
Huba
Huitepec Mixtec
Hula
Hungarian
Hunjara-Kaina Ke
Hwana
Ibibio
Icelandic
Idakho-Isukha-Tiriki
Idoma
Igbo
Igo
Ikposo
Ikwere
Imbabura Highland Quichua
Indonesian
Indus Kohistani
Interlingua (International Auxiliary Language Association)
Inupiaq
Irish
Iron Ossetic
Isekiri
Isoko
Italian
Ito
Itzá
Ixtayutla Mixtec
Izon
Jambi Malay
Japanese
Jaqaru
Jauja Wanca Quechua
Jaunsari
Javanese
Jiba
Jju
Judeo-Moroccan Arabic
Juxtlahuaca Mixtec
Kabardian
Kabras
Kabuverdianu
Kabyle
Kachi Koli
Kairak
Kalabari
Kalasha
Kalenjin
Kalkoti
Kamba
Kamo
Kanauji
Kanembu
Kannada
Karekare
Kashmiri
Kathoriya Tharu
Kati
Kazakh
Keiyo
Khams Tibetan
Khana
Khetrani
Khmer
Khowar
Kinga
Kinnauri
Kinyarwanda
Kirghiz
Kirya-Konzəl
Kochila Tharu
Kohistani Shina
Kohumono
Kok Borok
Kol (Papua New Guinea)
Kom (Cameroon)
Koma
Konkani
Konzo
Korean
Korwa
Kota (India)
Koti
Kuanua
Kuanyama
Kui (India)
Kulung (Nigeria)
Kuot
Kushi
Kwambi
Kwasio
Lala-Roba
Lamang
Lao
Larike-Wakasihu
Lasi
Latgalian
Latvian
Levantine Arabic
Liana-Seti
Liberia Kpelle
Liberian English
Libyan Arabic
Ligurian
Lijili
Lingala
Lithuanian
Loarki
Logooli
Logudorese Sardinian
Loja Highland Quichua
Loloda
Longuda
Loxicha Zapotec
Luba-Lulua
Luo
Lushai
Luxembourgish
Maasina Fulfulde
Maba (Chad)
Macedo-Romanian
Macedonian
Mada (Cameroon)
Mafa
Maithili
Malay
Malayalam
Mali
Malinaltepec Me'phaa
Maltese
Mandara
Mandjak
Manggarai
Manipuri
Mansoanka
Manx
Maori
Marathi
Marghi Central
Marghi South
Maria (India)
Marwari (Pakistan)
Masana
Masikoro Malagasy
Matsés
Mazaltepec Zapotec
Mazatlán Mazatec
Mazatlán Mixe
Mbe
Mbo (Cameroon)
Mbum
Medumba
Mekeo
Meru
Mesopotamian Arabic
Mewari
Min Nan Chinese
Mingrelian
Mitlatongo Mixtec
Miya
Mokpwe
Moksha
Mom Jango
Mongolian
Moroccan Arabic
Motu
Mpiemo
Mpumpong
Mundang
Mungaka
Musey
Musgu
Musi
Naba
Najdi Arabic
Nalik
Nawdm
Ndonga
Neapolitan
Nepali
Ngamo
Ngas
Ngiemboon
Ngizim
Ngomba
Ngombale
Nigerian Fulfulde
Nigerian Pidgin
Nimadi
Nobiin
North Mesopotamian Arabic
North Moluccan Malay
Northern Betsimisaraka Malagasy
Northern Hindko
Northern Kurdish
Northern Pame
Northern Pashto
Northern Uzbek
Northwest Gbaya
Norwegian
Norwegian Bokmål
Norwegian Nynorsk
Notsi
Nyankpa
Nyungwe
Nzanyi
Nüpode Huitoto
Occitan
Od
Odia
Odual
Omani Arabic
Orizaba Nahuatl
Orma
Ormuri
Oromo
Pahari-Potwari
Paiwan
Panjabi
Papuan Malay
Parkari Koli
Pedi
Pero
Persian
Petats
Phalura
Piemontese
Piya-Kwonci
Plateau Malagasy
Polish
Poqomam
Portuguese
Pulaar
Pular
Puno Quechua
Pushto
Pökoot
Qaqet
Quiotepec Chinantec
Rana Tharu
Rangi
Rapoisi
Ratahan
Rayón Zoque
Romanian
Romansh
Rombo
Rotokas
Rukai
Russian
Sacapulteco
Saidi Arabic
Sakalava Malagasy
Sakizaya
Saleman
Samba Daka
Samba Leko
San Felipe Otlaltepec Popoloca
San Francisco Del Mar Huave
San Juan Atzingo Popoloca
San Martín Itunyoso Triqui
San Miguel El Grande Mixtec
Sansi
Sanskrit
Santa Ana de Tusi Pasco Quechua
Santa Catarina Albarradas Zapotec
Santali
Santiago del Estero Quichua
Saposa
Saraiki
Sardinian
Saya
Sediq
Serbian
Seri
Shina
Shona
Siar-Lak
Sibe
Sicilian
Sihuas Ancash Quechua
Sikkimese
Sinaugoro
Sindhi
Sindhi Bhil
Sinhala
Sinicahua Mixtec
Sipacapense
Siwai
Slovak
Slovenian
Solos
Somali
Soninke
South Giziga
South Ucayali Ashéninka
Southeastern Nochixtlán Mixtec
Southern Betsimisaraka Malagasy
Southern Pashto
Southern Pastaza Quechua
Soyaltepec Mazatec
Spanish
Standard Arabic
Standard Moroccan Tamazight
Sudanese Arabic
Sulka
Svan
Swahili
Swedish
Tae'
Tahaggart Tamahaq
Taita
Tajik
Tamil
Tandroy-Mahafaly Malagasy
Tangale
Tanosy Malagasy
Tarok
Tatar
Tedaga
Telugu
Tem
Teop
Tepeuxila Cuicatec
Tepinapa Chinantec
Tera
Terei
Termanu
Tesaka Malagasy
Tetelcingo Nahuatl
Teutila Cuicatec
Thai
Tibetan
Tidaá Mixtec
Tidore
Tigak
Tigre
Tigrinya
Tilquiapan Zapotec
Tinputz
Tlacoapa Me'phaa
Tlacoatzintepec Chinantec
Tlingit
Toki Pona
Tomoip
Tondano
Tonsea
Tooro
Torau
Torwali
Tsimihety Malagasy
Tsotso
Tswana
Tugen
Tuki
Tula
Tulu
Tunen
Tungag
Tunisian Arabic
Tupuri
Turkana
Turkish
Turkmen
Tututepec Mixtec
Twi
Ubaghara
Uighur
Ukrainian
Umbundu
Upper Sorbian
Urdu
Ushojo
Uzbek
Vai
Vietnamese
Votic
Võro
Waci Gbe
Wadiyara Koli
Waja
Wakhi
Wanga
Wapan
Warji
Welsh
Wemale
Western Frisian
Western Highland Purepecha
Western Juxtlahuaca Mixtec
Western Maninkakan
Western Mari
Western Niger Fulfulde
Western Panjabi
Wolof
Wuzlam
Xanaguía Zapotec
Xhosa
Yace
Yakut
Yalahatan
Yanahuanca Pasco Quechua
Yangben
Yaqui
Yauyos Quechua
Yekhee
Yiddish
Yidgha
Yoruba
Yutanduchi Mixtec
Zacatlán-Ahuacatlán-Tepetzintla Nahuatl
Zarma
Zaza
Zulu
Ömie
"""
ALL_LANGUAGE_HINTS = ["Auto", *[name for name in _ALL_LANGUAGE_HINTS_TEXT.splitlines() if name]]

VOICE_DESIGN_CATEGORIES = {
    "Gender / 性别": ["Male / 男", "Female / 女"],
    "Age / 年龄": [
        "Child / 儿童",
        "Teenager / 少年",
        "Young Adult / 青年",
        "Middle-aged / 中年",
        "Elderly / 老年",
    ],
    "Pitch / 音调": [
        "Very Low Pitch / 极低音调",
        "Low Pitch / 低音调",
        "Moderate Pitch / 中音调",
        "High Pitch / 高音调",
        "Very High Pitch / 极高音调",
    ],
    "Style / 风格": ["Whisper / 耳语"],
    "English Accent / 英文口音": [
        "American Accent / 美式口音",
        "Australian Accent / 澳大利亚口音",
        "British Accent / 英国口音",
        "Chinese Accent / 中国口音",
        "Canadian Accent / 加拿大口音",
        "Indian Accent / 印度口音",
        "Korean Accent / 韩国口音",
        "Portuguese Accent / 葡萄牙口音",
        "Russian Accent / 俄罗斯口音",
        "Japanese Accent / 日本口音",
    ],
    "Chinese Dialect / 中文方言": [
        "Henan Dialect / 河南话",
        "Shaanxi Dialect / 陕西话",
        "Sichuan Dialect / 四川话",
        "Guizhou Dialect / 贵州话",
        "Yunnan Dialect / 云南话",
        "Guilin Dialect / 桂林话",
        "Jinan Dialect / 济南话",
        "Shijiazhuang Dialect / 石家庄话",
        "Gansu Dialect / 甘肃话",
        "Ningxia Dialect / 宁夏话",
        "Qingdao Dialect / 青岛话",
        "Northeast Dialect / 东北话",
    ],
}

VOICE_DESIGN_INFO = {
    "English Accent / 英文口音": "Only effective for English speech.",
    "Chinese Dialect / 中文方言": "Only effective for Chinese speech.",
}

VOICE_MODES = [
    ("Auto Voice", "auto"),
    ("Voice Clone", "clone"),
    ("Voice Design", "design"),
]

VOICE_DESIGN_AUTO = "Auto"

# ── AudioWorklet processor (loaded in browser via Blob URL) ──────────
WORKLET_JS = r"""
class TTSPlaybackProcessor extends AudioWorkletProcessor {
    constructor() {
        super();
        this.queue = [];
        this.buf = null;
        this.pos = 0;
        this.playing = false;
        this.played = 0;
        this.port.onmessage = (e) => {
            if (e.data && e.data.type === 'clear') {
                this.queue = []; this.buf = null; this.pos = 0; this.played = 0;
                if (this.playing) { this.playing = false; this.port.postMessage({type:'stopped'}); }
                return;
            }
            this.queue.push(e.data);
        };
    }
    process(inputs, outputs) {
        const out = outputs[0][0];
        for (let i = 0; i < out.length; i++) {
            if (!this.buf || this.pos >= this.buf.length) {
                if (this.queue.length > 0) {
                    this.buf = this.queue.shift(); this.pos = 0;
                } else {
                    for (let j = i; j < out.length; j++) out[j] = 0;
                    if (this.playing) { this.playing = false; this.port.postMessage({type:'stopped', played:this.played}); }
                    return true;
                }
            }
            out[i] = this.buf[this.pos++] / 32768;
            this.played++;
        }
        if (!this.playing) { this.playing = true; this.port.postMessage({type:'started'}); }
        return true;
    }
}
registerProcessor('tts-playback-processor', TTSPlaybackProcessor);
"""

# ── Player HTML (container with metric cards) ────────────────────────
PLAYER_HTML = """
<div id="tts-player">
  <div style="display:flex; align-items:center; gap:10px;">
    <div id="tts-status-dot" style="width:10px;height:10px;border-radius:50%;background:#ccc;flex-shrink:0;"></div>
    <span id="tts-status" style="font-weight:600;font-size:1.05em;">Ready</span>
    <button id="tts-stop-btn" onclick="window.ttsStop()"
      style="display:none; margin-left:auto; padding:5px 16px; border-radius:6px; border:1px solid #EF5552;
             background:#fff; color:#EF5552; cursor:pointer; font-size:0.85em; transition:all 0.15s;">Stop</button>
  </div>
  <div id="tts-metrics" style="display:none; grid-template-columns:repeat(4,1fr); gap:10px; margin-top:12px;">
    <div style="background:#f8f9fa;border-radius:6px;padding:8px 10px;text-align:center;">
      <div style="font-size:0.7em;text-transform:uppercase;color:#888;letter-spacing:0.5px;margin-bottom:2px;">TTFP</div>
      <div id="tts-m-ttfp" style="font-size:1.2em;font-weight:700;color:#333;">—</div>
    </div>
    <div style="background:#f8f9fa;border-radius:6px;padding:8px 10px;text-align:center;">
      <div style="font-size:0.7em;text-transform:uppercase;color:#888;letter-spacing:0.5px;margin-bottom:2px;">RTF</div>
      <div id="tts-m-rtf" style="font-size:1.2em;font-weight:700;color:#333;">—</div>
    </div>
    <div style="background:#f8f9fa;border-radius:6px;padding:8px 10px;text-align:center;">
      <div style="font-size:0.7em;text-transform:uppercase;color:#888;letter-spacing:0.5px;margin-bottom:2px;">Audio</div>
      <div id="tts-m-dur" style="font-size:1.2em;font-weight:700;color:#333;">—</div>
    </div>
    <div style="background:#f8f9fa;border-radius:6px;padding:8px 10px;text-align:center;">
      <div style="font-size:0.7em;text-transform:uppercase;color:#888;letter-spacing:0.5px;margin-bottom:2px;">Speed</div>
      <div id="tts-m-speed" style="font-size:1.2em;font-weight:700;color:#333;">—</div>
    </div>
  </div>
  <div id="tts-rtf-bar-wrap" style="display:none; background:#e8ecf1; border-radius:4px; height:20px; overflow:hidden; position:relative; margin-top:10px;">
    <div id="tts-rtf-bar" style="height:100%; border-radius:4px; transition:width 0.3s ease, background 0.3s ease; width:0%;"></div>
    <span id="tts-rtf-label" style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);font-size:0.75em;font-weight:600;color:#444;"></span>
  </div>
  <div id="tts-elapsed" style="display:none; margin-top:6px; font-size:0.8em; color:#999; text-align:right;"></div>
</div>
"""


def _build_player_js(sample_rate: int) -> str:
    """Build the JavaScript that powers the AudioWorklet player."""
    return f"""
    <script>
    const SR = {sample_rate};
    const WC = {json.dumps(WORKLET_JS)};
    let ctx = null, node = null, abort = null, gen = false, st = {{}};

    async function init() {{
        if (ctx) return;
        ctx = new AudioContext({{ sampleRate: SR }});
        const b = new Blob([WC], {{ type: 'application/javascript' }});
        const u = URL.createObjectURL(b);
        await ctx.audioWorklet.addModule(u);
        URL.revokeObjectURL(u);
        node = new AudioWorkletNode(ctx, 'tts-playback-processor');
        node.connect(ctx.destination);
        node.port.onmessage = (e) => {{
            if (e.data.type === 'started') setStatus('Playing...', '#64dd17');
            else if (e.data.type === 'stopped' && !gen) {{
                setStatus('Done', '#64dd17'); showStats(true);
                const btn = document.getElementById('tts-stop-btn');
                if (btn) btn.style.display = 'none';
            }}
        }};
    }}

    function setStatus(text, color) {{
        const s = document.getElementById('tts-status');
        const d = document.getElementById('tts-status-dot');
        if (s) s.textContent = text;
        if (d) d.style.background = color || '#ccc';
    }}

    function showStats(fin) {{
        if (!st.t0) return;
        const elapsed = (fin && st.streamEnd ? (st.streamEnd - st.t0) : (performance.now() - st.t0)) / 1000;
        const dur = st.samples / SR;
        const mTtfp = document.getElementById('tts-m-ttfp');
        const mRtf = document.getElementById('tts-m-rtf');
        const mDur = document.getElementById('tts-m-dur');
        const mSpeed = document.getElementById('tts-m-speed');
        const bar = document.getElementById('tts-rtf-bar');
        const barLabel = document.getElementById('tts-rtf-label');
        const elapsedEl = document.getElementById('tts-elapsed');

        if (mTtfp && st.ttfp != null) mTtfp.textContent = st.ttfp.toFixed(0) + 'ms';
        if (mDur) mDur.textContent = dur.toFixed(1) + 's';

        if (dur > 0 && elapsed > 0) {{
            const rtf = elapsed / dur;
            const speed = 1 / rtf;
            if (mRtf) {{
                mRtf.textContent = rtf.toFixed(2) + 'x';
                mRtf.style.color = rtf < 1 ? '#64dd17' : rtf < 1.5 ? '#e8a317' : '#EF5552';
            }}
            if (mSpeed) {{
                mSpeed.textContent = speed.toFixed(1) + 'x';
                mSpeed.style.color = speed > 1 ? '#64dd17' : speed > 0.7 ? '#e8a317' : '#EF5552';
            }}
            if (bar) {{
                const pct = Math.min(speed / 3 * 100, 100);
                bar.style.width = pct + '%';
                bar.style.background = speed > 1 ? 'linear-gradient(90deg,#4A90D9,#64dd17)' : speed > 0.7 ? 'linear-gradient(90deg,#e8a317,#f0b866)' : 'linear-gradient(90deg,#EF5552,#f87171)';
            }}
            if (barLabel) barLabel.textContent = speed.toFixed(1) + 'x realtime';
        }}
        if (elapsedEl) {{
            elapsedEl.style.display = 'block';
            elapsedEl.textContent = fin ? 'Completed in ' + elapsed.toFixed(1) + 's  (' + st.chunks + ' chunks)' : elapsed.toFixed(1) + 's elapsed  (' + st.chunks + ' chunks)';
        }}
    }}

    window.ttsStop = function() {{
        if (abort) abort.abort();
        if (node) node.port.postMessage({{ type: 'clear' }});
        gen = false;
        setStatus('Stopped', '#999');
        const btn = document.getElementById('tts-stop-btn');
        if (btn) btn.style.display = 'none';
    }};

    window.ttsGenerate = async function(payload) {{
        try {{ await init(); if (ctx.state === 'suspended') await ctx.resume(); }}
        catch (e) {{ const s = document.getElementById('tts-status'); if (s) s.textContent = 'Audio init error: ' + e.message; return; }}

        if (abort) abort.abort();
        node.port.postMessage({{ type: 'clear' }});
        await new Promise(r => setTimeout(r, 50));
        node.port.postMessage({{ type: 'clear' }});

        gen = true;
        st = {{ t0: null, chunks: 0, samples: 0, ttfp: null }};
        setStatus('Connecting...', '#4A90D9');
        const bEl = document.getElementById('tts-stop-btn');
        if (bEl) bEl.style.display = 'inline-block';
        const mp = document.getElementById('tts-metrics');
        if (mp) {{ mp.style.display = 'grid'; ['tts-m-ttfp','tts-m-rtf','tts-m-dur','tts-m-speed'].forEach(id => {{ const e = document.getElementById(id); if(e) {{ e.textContent = '—'; e.style.color = '#333'; }} }}); }}
        const bw = document.getElementById('tts-rtf-bar-wrap');
        if (bw) bw.style.display = 'block';
        const bar = document.getElementById('tts-rtf-bar');
        if (bar) bar.style.width = '0%';
        const bl = document.getElementById('tts-rtf-label');
        if (bl) bl.textContent = '';
        const ee = document.getElementById('tts-elapsed');
        if (ee) {{ ee.style.display = 'none'; ee.textContent = ''; }}
        abort = new AbortController();

        try {{
            st.t0 = performance.now();
            const r = await fetch('/proxy/v1/audio/speech', {{
                method: 'POST',
                headers: {{ 'Content-Type': 'application/json' }},
                body: JSON.stringify(payload),
                signal: abort.signal,
            }});
            if (!r.ok) {{ const t = await r.text(); throw new Error('Server ' + r.status + ': ' + t.slice(0, 200)); }}
            setStatus('Streaming...', '#4A90D9');

            const reader = r.body.getReader();
            let left = new Uint8Array(0);
            while (true) {{
                const {{ done, value }} = await reader.read();
                if (done) break;
                let raw;
                if (left.length > 0) {{
                    raw = new Uint8Array(left.length + value.length);
                    raw.set(left); raw.set(value, left.length);
                }} else {{ raw = value; }}
                const usable = raw.length - (raw.length % 2);
                left = usable < raw.length ? raw.slice(usable) : new Uint8Array(0);
                if (usable > 0) {{
                    const ab = new ArrayBuffer(usable);
                    new Uint8Array(ab).set(raw.subarray(0, usable));
                    const pcm = new Int16Array(ab);
                    node.port.postMessage(pcm);
                    st.chunks++;
                    st.samples += pcm.length;
                    if (st.ttfp == null) st.ttfp = performance.now() - st.t0;
                    showStats(false);
                }}
            }}
        }} catch (e) {{
            if (e.name !== 'AbortError') {{
                setStatus('Error: ' + e.message, '#EF5552');
                console.error('TTS error:', e);
            }}
        }} finally {{
            st.streamEnd = performance.now();
            showStats(true);
            gen = false;
            if (st.samples > 0) setStatus('Finishing playback...', '#64dd17');
            else {{
                setStatus('No audio received', '#999');
                if (bEl) bEl.style.display = 'none';
            }}
        }}
    }};
    </script>
"""


def encode_audio_path_to_data_url(audio_path: str) -> str:
    """Encode an uploaded audio file to a base64 data URL without touching samples."""
    if not os.path.exists(audio_path):
        raise gr.Error(f"Reference audio file does not exist: {audio_path}")

    mime_type, _ = mimetypes.guess_type(audio_path)
    if not mime_type or not mime_type.startswith("audio/"):
        mime_type = "audio/wav"

    with open(audio_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime_type};base64,{audio_b64}"


def _materialize_ref_audio_uri(ref_audio_uri: str) -> tuple[str, bool]:
    ref_audio_uri = ref_audio_uri.strip()
    parsed = urlparse(ref_audio_uri)

    if parsed.scheme in ("http", "https"):
        suffix = os.path.splitext(parsed.path)[1] or ".audio"
        with tempfile.NamedTemporaryFile(prefix="omnivoice_ref_url_", suffix=suffix, delete=False) as tmp:
            temp_path = tmp.name
        try:
            with httpx.Client(timeout=120.0, follow_redirects=True) as client:
                response = client.get(ref_audio_uri)
                response.raise_for_status()
            with open(temp_path, "wb") as f:
                f.write(response.content)
        except Exception as exc:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            raise gr.Error(f"Failed to fetch reference audio for transcription: {exc}") from exc
        return temp_path, True

    if parsed.scheme == "file":
        local_path = unquote(parsed.path)
        if not os.path.exists(local_path):
            raise gr.Error(f"Reference audio file does not exist: {local_path}")
        return local_path, False

    if ref_audio_uri.startswith("data:"):
        header, _, encoded = ref_audio_uri.partition(",")
        if not encoded:
            raise gr.Error("Reference audio data URL is missing encoded content.")
        mime_type = header[5:].split(";", 1)[0] if header.startswith("data:") else ""
        extension = {
            "audio/wav": ".wav",
            "audio/x-wav": ".wav",
            "audio/flac": ".flac",
            "audio/mpeg": ".mp3",
            "audio/mp3": ".mp3",
            "audio/ogg": ".ogg",
            "audio/opus": ".opus",
        }.get(mime_type, ".audio")
        with tempfile.NamedTemporaryFile(prefix="omnivoice_ref_data_", suffix=extension, delete=False) as tmp:
            temp_path = tmp.name
        try:
            with open(temp_path, "wb") as f:
                f.write(base64.b64decode(encoded))
        except Exception as exc:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            raise gr.Error(f"Failed to decode reference audio data URL: {exc}") from exc
        return temp_path, True

    raise gr.Error("Reference Audio URL must be http(s), file://, or data: when auto-transcribing.")


def resolve_clone_reference_text(
    language_hint: str,
    ref_audio: str | None,
    ref_audio_url: str,
    ref_text: str,
) -> str:
    clean_ref_text = ref_text.strip() if ref_text and ref_text.strip() else ""
    if clean_ref_text:
        return clean_ref_text

    if ref_audio is not None:
        return _transcribe_audio_path(ref_audio, language_hint)

    ref_audio_url_stripped = ref_audio_url.strip() if ref_audio_url else ""
    if not ref_audio_url_stripped:
        raise gr.Error("Voice Clone requires reference audio. Upload a file or provide a URL.")

    temp_path = None
    cleanup = False
    try:
        temp_path, cleanup = _materialize_ref_audio_uri(ref_audio_url_stripped)
        return _transcribe_audio_path(temp_path, language_hint)
    finally:
        if cleanup and temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def _get_whisper_model():
    """Lazily load the local Whisper Turbo model used for clone auto-transcription."""
    if whisper is None:
        raise gr.Error(
            "Whisper is not installed. Install the demo dependencies with `pip install 'vllm-omni[demo]'`."
        )

    global _WHISPER_MODEL
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL

    with _WHISPER_MODEL_LOCK:
        if _WHISPER_MODEL is None:
            device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
            logger.info("Loading Whisper %s on %s for OmniVoice auto-transcription", WHISPER_MODEL_NAME, device)
            _WHISPER_MODEL = whisper.load_model(WHISPER_MODEL_NAME, device=device)
    return _WHISPER_MODEL


def _whisper_language_from_hint(language_hint: str | None) -> str | None:
    """Map a UI language hint to a Whisper language code when possible."""
    if whisper is None or not language_hint:
        return None

    cleaned = language_hint.strip().lower()
    if not cleaned or cleaned == "auto":
        return None

    languages = getattr(getattr(whisper, "tokenizer", None), "LANGUAGES", None)
    if not isinstance(languages, dict):
        return None

    if cleaned in languages:
        return cleaned

    for code, name in languages.items():
        if cleaned == str(name).lower():
            return code
    return None


def _transcribe_audio_path(audio_path: str, language_hint: str) -> str:
    """Run Whisper Turbo transcription for a local audio path."""
    model = _get_whisper_model()
    whisper_language = _whisper_language_from_hint(language_hint)
    fp16 = bool(torch is not None and torch.cuda.is_available())
    kwargs = {
        "task": "transcribe",
        "fp16": fp16,
        "verbose": False,
    }
    if whisper_language is not None:
        kwargs["language"] = whisper_language

    with _WHISPER_TRANSCRIBE_LOCK:
        result = model.transcribe(audio_path, **kwargs)

    transcript = str(result.get("text", "")).strip()
    if not transcript:
        raise gr.Error("Whisper Turbo could not transcribe the reference audio. Please enter the transcript manually.")
    return transcript


def build_design_instructions(attribute_values: list[str], freeform: str) -> str | None:
    """Build OmniVoice voice-design instructions from attribute dropdowns + freeform text."""
    parts: list[str] = []

    for value in attribute_values:
        if not value or value == VOICE_DESIGN_AUTO:
            continue
        if " / " in value:
            en, zh = value.split(" / ", 1)
            if "Dialect" in en:
                parts.append(zh.strip())
            else:
                parts.append(en.strip())
        else:
            parts.append(value.strip())

    if freeform and freeform.strip():
        parts.append(freeform.strip())

    if not parts:
        return None

    return ", ".join(parts)


def build_payload(
    text: str,
    mode: str,
    language_hint: str,
    ref_audio: str | None = None,
    ref_audio_url: str = "",
    ref_text: str = "",
    instructions: str = "",
    response_format: str = "pcm",
    speed: float = 1.0,
    stream: bool = True,
) -> dict:
    """Build the /v1/audio/speech request payload."""
    if not text or not text.strip():
        raise gr.Error("Please enter text to synthesize.")

    payload: dict = {
        "input": text.strip(),
        "response_format": "pcm" if stream else response_format,
        "stream": stream,
    }
    if not stream:
        payload["speed"] = speed

    if language_hint and language_hint.strip() and language_hint.strip().lower() != "auto":
        payload["language"] = language_hint.strip()

    if mode == "auto":
        payload["voice"] = "default"
    elif mode == "design":
        if not instructions or not instructions.strip():
            raise gr.Error("Voice Design requires at least one speaker attribute or a free-form instruction.")
        payload["task_type"] = "VoiceDesign"
        payload["instructions"] = instructions.strip()
    elif mode == "clone":
        ref_audio_url_stripped = ref_audio_url.strip() if ref_audio_url else ""
        if ref_audio is not None:
            payload["ref_audio"] = encode_audio_path_to_data_url(ref_audio)
        elif ref_audio_url_stripped:
            payload["ref_audio"] = ref_audio_url_stripped
        else:
            raise gr.Error("Voice Clone requires reference audio. Upload a file or provide a URL.")
        clean_ref_text = ref_text.strip() if ref_text and ref_text.strip() else ""
        if not clean_ref_text:
            raise gr.Error("Voice Clone requires reference text. Leave it empty only if local Whisper can transcribe it.")
        payload["task_type"] = "Base"
        payload["ref_text"] = clean_ref_text
        if DEBUG_CLONE:
            logger.info(
                "OmniVoice clone payload built: stream=%s has_inline_ref_audio=%s has_ref_audio_url=%s ref_text_len=%d language=%s",
                stream,
                ref_audio is not None,
                bool(ref_audio_url_stripped),
                len(payload["ref_text"]),
                payload.get("language"),
            )
    else:
        raise gr.Error(f"Unsupported mode: {mode}")

    return payload


def generate_speech(
    api_base: str,
    text: str,
    mode: str,
    language_hint: str,
    ref_audio: str | None,
    ref_audio_url: str,
    ref_text: str,
    instructions: str,
    response_format: str,
    speed: float,
):
    """Non-streaming: call /v1/audio/speech and return complete audio."""
    resolved_ref_text = ref_text.strip() if ref_text else ""
    if mode == "clone":
        resolved_ref_text = resolve_clone_reference_text(language_hint, ref_audio, ref_audio_url, ref_text)

    payload = build_payload(
        text=text,
        mode=mode,
        language_hint=language_hint,
        ref_audio=ref_audio,
        ref_audio_url=ref_audio_url,
        ref_text=resolved_ref_text,
        instructions=instructions,
        response_format=response_format,
        speed=speed,
        stream=False,
    )
    try:
        with httpx.Client(timeout=300.0) as client:
            resp = client.post(
                f"{api_base}/v1/audio/speech",
                json=payload,
                headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
            )
    except httpx.TimeoutException:
        raise gr.Error("Request timed out. The server may be busy.")
    except httpx.ConnectError:
        raise gr.Error(f"Cannot connect to server at {api_base}.")

    if resp.status_code != 200:
        raise gr.Error(f"Server error ({resp.status_code}): {resp.text}")

    content_type = resp.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            raise gr.Error(f"Server error: {resp.json()}")
        except ValueError:
            pass

    try:
        if response_format == "pcm":
            audio_np = np.frombuffer(resp.content, dtype=np.int16).astype(np.float32) / 32767.0
            return (PCM_SAMPLE_RATE, audio_np)
        audio_np, sample_rate = sf.read(io.BytesIO(resp.content))
        if audio_np.ndim > 1:
            audio_np = audio_np[:, 0]
        return (sample_rate, audio_np.astype(np.float32))
    except Exception as exc:
        raise gr.Error(f"Failed to decode audio: {exc}")


def create_app(api_base: str):
    """Create the FastAPI app with streaming proxy + Gradio UI."""
    fastapi_app = FastAPI()
    _pending_payloads: dict[str, dict] = {}

    @fastapi_app.post("/proxy/v1/audio/speech")
    async def proxy_speech(request: Request):
        body = await request.json()
        req_id = body.get("_req_id")
        if req_id and req_id in _pending_payloads:
            body = _pending_payloads.pop(req_id)
        if isinstance(body, dict) and isinstance(body.get("ref_audio"), str) and body["ref_audio"].startswith("data:"):
            log_body = dict(body)
            log_body["ref_audio"] = f"<data-url {len(body['ref_audio'])} chars>"
            logger.info("Proxy request: %s", log_body)
        else:
            logger.info("Proxy request: %s", body)

        client = httpx.AsyncClient(timeout=300)
        try:
            resp = await client.send(
                client.build_request(
                    "POST",
                    f"{api_base}/v1/audio/speech",
                    json=body,
                    headers={"Authorization": "Bearer EMPTY", "Content-Type": "application/json"},
                ),
                stream=True,
            )
        except Exception as exc:
            logger.exception("Proxy connection error")
            await client.aclose()
            return Response(content=str(exc), status_code=502)

        if resp.status_code != 200:
            content = await resp.aread()
            logger.error("Proxy upstream error %d: %s", resp.status_code, content[:200])
            await resp.aclose()
            await client.aclose()
            return Response(content=content, status_code=resp.status_code)

        async def relay():
            total = 0
            try:
                async for chunk in resp.aiter_bytes():
                    total += len(chunk)
                    yield chunk
            except Exception:
                logger.exception("Proxy relay error after %d bytes", total)
            finally:
                logger.info("Proxy relay done: %d bytes", total)
                await resp.aclose()
                await client.aclose()

        return StreamingResponse(relay(), media_type="application/octet-stream")

    css = """
    #generate-btn button { width: 100%; }
    #streaming-player {
        border: 1px solid var(--border-color-primary) !important;
        border-radius: var(--block-radius) !important;
        padding: var(--block-padding) !important;
    }
    """

    theme = gr.themes.Default(
        primary_hue=gr.themes.Color(
            c50="#f0f5ff",
            c100="#dce6f9",
            c200="#b8cef3",
            c300="#8eb2eb",
            c400="#6496e0",
            c500="#4A90D9",
            c600="#3a7bc8",
            c700="#2d66b0",
            c800="#1f4f8f",
            c900="#163a6e",
            c950="#0e2650",
        ),
    )

    with gr.Blocks(title="OmniVoice Demo") as demo:
        gr.HTML(f"""
        <div style="display:flex; align-items:center; gap:16px; margin-bottom:8px;">
          <img src="https://raw.githubusercontent.com/vllm-project/vllm-omni/main/docs/source/logos/vllm-omni-logo.png"
               alt="vLLM-Omni" style="height:42px;">
          <div>
            <h1 style="margin:0; font-size:1.5em;">OmniVoice Streaming Demo</h1>
            <span style="font-size:0.85em; color:#666;">
              Served by <a href="https://github.com/vllm-project/vllm-omni" target="_blank"
              style="color:#4A90D9; text-decoration:none; font-weight:600;">vLLM-Omni</a>
              &nbsp;&middot;&nbsp; <code style="background:#eef2f7; padding:2px 6px; border-radius:4px; font-size:0.9em;">{api_base}</code>
            </span>
          </div>
        </div>
        """)

        with gr.Row():
            with gr.Column(scale=3):
                text_input = gr.Textbox(
                    label="Text to Synthesize",
                    placeholder="Enter text here, e.g., Hello, how are you?",
                    lines=5,
                )

                with gr.Row():
                    mode = gr.Radio(
                        choices=VOICE_MODES,
                        value="auto",
                        label="Mode",
                        info="Aligned with the official OmniVoice Space modes.",
                        scale=1,
                    )
                    language_hint = gr.Dropdown(
                        choices=ALL_LANGUAGE_HINTS,
                        value="Auto",
                        label="Language",
                        info=(
                            "OmniVoice supports 600+ languages in the official Space. "
                            "Pick a common language or type any official language name / ISO-639-3 code."
                        ),
                        allow_custom_value=True,
                        scale=2,
                    )

                with gr.Column(visible=False) as ref_group:
                    ref_audio = gr.Audio(
                        label="Reference Audio",
                        type="filepath",
                        sources=["upload", "microphone"],
                    )
                    ref_audio_url = gr.Textbox(
                        label="Reference Audio URL",
                        placeholder="https://example.com/reference.wav",
                        lines=1,
                    )
                    ref_text = gr.Textbox(
                        label="Reference Text",
                        placeholder="Leave empty to auto-transcribe with local Whisper Turbo.",
                        lines=2,
                        info=(
                            "Optional in the Gradio app. If left empty, the app will transcribe the reference "
                            "audio locally with Whisper Turbo before sending raw reference audio to vLLM-Omni."
                        ),
                    )

                design_groups: list[gr.Dropdown] = []
                with gr.Column(visible=False) as design_group:
                    gr.Markdown(
                        "Select voice attributes similar to the official OmniVoice Space, "
                        "or add free-form instructions."
                    )
                    for category, choices in VOICE_DESIGN_CATEGORIES.items():
                        design_groups.append(
                            gr.Dropdown(
                                label=category,
                                choices=[VOICE_DESIGN_AUTO] + choices,
                                value=VOICE_DESIGN_AUTO,
                                info=VOICE_DESIGN_INFO.get(category),
                            )
                        )
                    design_freeform = gr.Textbox(
                        label="Additional Design Instructions",
                        placeholder="Optional free-form description of the target voice.",
                        lines=2,
                    )

                with gr.Row():
                    response_format = gr.Dropdown(
                        choices=["wav", "mp3", "flac", "pcm", "aac", "opus"],
                        value="pcm",
                        label="Audio Format",
                        interactive=False,
                        scale=1,
                    )
                    speed = gr.Slider(
                        minimum=0.25,
                        maximum=4.0,
                        value=1.0,
                        step=0.05,
                        label="Speed",
                        interactive=False,
                        info="Available for non-streaming mode only.",
                        scale=1,
                    )
                    stream_checkbox = gr.Checkbox(
                        label="Stream (gapless)",
                        value=True,
                        info="AudioWorklet streaming playback",
                        scale=1,
                    )

                with gr.Row():
                    generate_btn = gr.Button(
                        "Generate Speech",
                        variant="primary",
                        size="lg",
                        elem_id="generate-btn",
                        scale=3,
                    )
                    reset_btn = gr.Button(
                        "Reset",
                        variant="secondary",
                        size="lg",
                        scale=1,
                    )

            with gr.Column(scale=2):
                player_html = gr.HTML(
                    value=PLAYER_HTML,
                    visible=True,
                    label="streaming player",
                    elem_id="streaming-player",
                )
                audio_output = gr.Audio(
                    label="generated audio",
                    interactive=False,
                    autoplay=True,
                    visible=False,
                )
                gr.Examples(
                    examples=[
                        [
                            "Hello, this is OmniVoice speaking through the vLLM online speech API.",
                            "auto",
                            "English",
                        ],
                        [
                            "Bonjour, ceci est une demonstration du streaming audio avec OmniVoice.",
                            "auto",
                            "French",
                        ],
                        [
                            "你好，这是一个支持流式播放的 OmniVoice 演示。",
                            "auto",
                            "Chinese",
                        ],
                        [
                            "مرحبا، هذا عرض توضيحي لتوليد الكلام الفوري باستخدام OmniVoice.",
                            "auto",
                            "Arabic",
                        ],
                    ],
                    inputs=[text_input, mode, language_hint],
                    label="examples",
                )
                gr.Markdown(
                    "### Notes\n"
                    "- The official OmniVoice Space exposes 600+ language names plus Auto Voice, Voice Clone, and Voice Design modes.\n"
                    "- This demo forwards those mode-specific request fields to `/v1/audio/speech`.\n"
                    "- In Voice Clone mode, the Gradio app sends raw reference audio and `ref_text`; vLLM-Omni performs the OmniVoice reference-audio encoding server-side.\n"
                    "- Leaving `Reference Text` empty triggers local Whisper Turbo auto-transcription before the clone request is sent.\n"
                    "- Streaming mode uses raw 24kHz PCM for low-latency playback.\n"
                    "- Disable streaming to request file formats like WAV, MP3, or FLAC."
                )

        hidden_payload = gr.Textbox(visible=False, elem_id="tts-payload")

        def on_mode_change(selected_mode: str):
            return (
                gr.update(visible=selected_mode == "clone"),
                gr.update(visible=selected_mode == "design"),
            )

        mode.change(
            fn=on_mode_change,
            inputs=[mode],
            outputs=[ref_group, design_group],
        )

        def on_stream_change(stream: bool):
            if stream:
                return (
                    gr.update(value="pcm", interactive=False),
                    gr.update(interactive=False),
                    gr.update(visible=True),
                    gr.update(visible=False),
                )
            return (
                gr.update(value="wav", interactive=True),
                gr.update(interactive=True),
                gr.update(visible=False),
                gr.update(visible=True),
            )

        stream_checkbox.change(
            fn=on_stream_change,
            inputs=[stream_checkbox],
            outputs=[response_format, speed, player_html, audio_output],
        )

        def on_reset():
            return (
                "",
                "auto",
                "Auto",
                None,
                "",
                "",
                *([VOICE_DESIGN_AUTO] * len(design_groups)),
                "",
                gr.update(visible=False),
                gr.update(visible=False),
                None,
                "",
                PLAYER_HTML,
            )

        reset_btn.click(
            fn=on_reset,
            outputs=[
                text_input,
                mode,
                language_hint,
                ref_audio,
                ref_audio_url,
                ref_text,
                *design_groups,
                design_freeform,
                ref_group,
                design_group,
                audio_output,
                hidden_payload,
                player_html,
            ],
            js="() => { if (window.ttsStop) window.ttsStop(); }",
        )

        all_inputs = [
            text_input,
            mode,
            language_hint,
            ref_audio,
            ref_audio_url,
            ref_text,
            *design_groups,
            design_freeform,
            response_format,
            speed,
        ]

        def on_generate(stream_enabled, *args):
            text = args[0]
            mode_value = args[1]
            language_value = args[2]
            ref_audio_value = args[3]
            ref_audio_url_value = args[4]
            ref_text_value = args[5]
            design_values = list(args[6 : 6 + len(design_groups)])
            design_freeform_value = args[6 + len(design_groups)]
            response_format_value = args[7 + len(design_groups)]
            speed_value = args[8 + len(design_groups)]

            instructions_value = build_design_instructions(design_values, design_freeform_value)
            resolved_ref_text = ref_text_value.strip() if ref_text_value else ""
            if mode_value == "clone":
                resolved_ref_text = resolve_clone_reference_text(
                    language_hint=language_value,
                    ref_audio=ref_audio_value,
                    ref_audio_url=ref_audio_url_value,
                    ref_text=ref_text_value,
                )

            if stream_enabled:
                if mode_value == "clone" and ref_audio_value is not None:
                    req_id = f"req-{int(time.time() * 1000)}"
                    full_payload = build_payload(
                        text=text,
                        mode=mode_value,
                        language_hint=language_value,
                        ref_audio=ref_audio_value,
                        ref_audio_url=ref_audio_url_value,
                        ref_text=resolved_ref_text,
                        instructions=instructions_value or "",
                        response_format=response_format_value,
                        speed=speed_value,
                        stream=True,
                    )
                    _pending_payloads[req_id] = full_payload
                    browser_payload = {"_req_id": req_id, "_nonce": int(time.time() * 1000)}
                    return json.dumps(browser_payload), gr.update(), resolved_ref_text

                payload = build_payload(
                    text=text,
                    mode=mode_value,
                    language_hint=language_value,
                    ref_audio=None,
                    ref_audio_url=ref_audio_url_value,
                    ref_text=resolved_ref_text,
                    instructions=instructions_value or "",
                    response_format=response_format_value,
                    speed=speed_value,
                    stream=True,
                )
                payload["_nonce"] = int(time.time() * 1000)
                return json.dumps(payload), gr.update(), resolved_ref_text

            audio = generate_speech(
                api_base,
                text,
                mode_value,
                language_value,
                ref_audio_value,
                ref_audio_url_value,
                resolved_ref_text,
                instructions_value or "",
                response_format_value,
                speed_value,
            )
            return "", audio, resolved_ref_text

        generate_btn.click(
            fn=on_generate,
            inputs=[stream_checkbox] + all_inputs,
            outputs=[hidden_payload, audio_output, ref_text],
        ).then(
            fn=lambda p: p,
            inputs=[hidden_payload],
            outputs=[hidden_payload],
            js="(p) => { if (p && p.trim()) { const d = JSON.parse(p); delete d._nonce; window.ttsGenerate(d); } return p; }",
        )

        demo.queue()

    return gr.mount_gradio_app(
        fastapi_app,
        demo,
        path="/",
        css=css,
        theme=theme,
        head=_build_player_js(PCM_SAMPLE_RATE),
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Gradio demo for OmniVoice with gapless AudioWorklet streaming.",
    )
    parser.add_argument(
        "--api-base",
        default=DEFAULT_API_BASE,
        help=f"Base URL for the vLLM API server (default: {DEFAULT_API_BASE}).",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host/IP for the Gradio server (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port for the Gradio server (default: 7860).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    print(f"Connecting to vLLM server at: {args.api_base}")

    app = create_app(args.api_base)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
