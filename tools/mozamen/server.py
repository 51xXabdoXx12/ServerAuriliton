"""خادم مزامن: يستقبل الصوت + النص المصحح ويرجع مقاطع بتوقيتات دقيقة (SRT).

التشغيل:
    pip install faster-whisper
    python3 server.py            # ثم افتح http://127.0.0.1:8765
متغيرات اختيارية:
    WHISPER_MODEL=large-v3       (الافتراضي large-v3؛ حمّله تلقائياً أول مرة)
    WHISPER_DEVICE=auto          (auto / cpu / cuda)
    MOZAMEN_PORT=8765
"""
import base64
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))

# كل الملفات المحمّلة (النموذج والكاش) تبقى داخل مجلد البرنامج وليس في C:
# يجب أن يكون هذا قبل استيراد faster_whisper / huggingface_hub
os.environ.setdefault("HF_HOME", os.path.join(HERE, "models", "hf_cache"))

from align import correct_and_align, group_cues, split_text_lines, to_srt, tokens_to_lines

PORT = int(os.environ.get("MOZAMEN_PORT", "8765"))
# إذا وُجد مجلد النموذج المحلي داخل البرنامج نستخدمه مباشرة، وإلا ينزّل large-v3 تلقائياً
LOCAL_MODEL_DIR = os.path.join(HERE, "models", "faster-whisper-large-v3")
MODEL_NAME = os.environ.get(
    "WHISPER_MODEL",
    LOCAL_MODEL_DIR if os.path.isdir(LOCAL_MODEL_DIR) else "large-v3",
)
DEVICE = os.environ.get("WHISPER_DEVICE", "auto")

_model = None
_model_lock = threading.Lock()


def get_model():
    global _model
    with _model_lock:
        if _model is None:
            from faster_whisper import WhisperModel  # يحتاج: pip install faster-whisper
            compute = "float16" if DEVICE == "cuda" else "int8"
            _model = WhisperModel(MODEL_NAME, device=DEVICE, compute_type=compute)
    return _model


def transcribe_words(audio_path, language):
    model = get_model()
    lang = None if language in (None, "", "auto") else language
    segments, _info = model.transcribe(
        audio_path, language=lang, word_timestamps=True, vad_filter=True
    )
    words = []
    for seg in segments:
        for w in (seg.words or []):
            words.append((w.word.strip(), float(w.start), float(w.end)))
    return words


def run_alignment(payload):
    audio_b64 = payload.get("audio_b64", "")
    text = payload.get("text", "")
    mode = payload.get("mode", "line")
    max_words = int(payload.get("max_words", 6) or 6)
    language = payload.get("language", "ar")

    if not audio_b64:
        raise ValueError("لم يتم إرسال ملف صوتي")
    lines = split_text_lines(text)
    if not lines:
        raise ValueError("النص فارغ")

    raw = base64.b64decode(audio_b64.split(",", 1)[-1])
    suffix = payload.get("ext", ".mp3")
    if not suffix.startswith("."):
        suffix = "." + suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        path = tmp.name
    try:
        asr_words = transcribe_words(path, language)
    finally:
        os.unlink(path)

    tokens, corrections = correct_and_align(lines, asr_words)
    out_lines, word_times = tokens_to_lines(tokens)
    cues = group_cues(out_lines, word_times, mode, max_words)
    return {
        "cues": cues,
        "srt": to_srt(cues),
        "corrected_text": "\n".join(" ".join(line) for line in out_lines),
        "corrections": corrections,
        "asr_word_count": len(asr_words),
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        else:
            self._send(404, "غير موجود", "text/plain; charset=utf-8")

    def do_POST(self):
        if self.path != "/api/align":
            return self._send(404, "غير موجود", "text/plain; charset=utf-8")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            result = run_alignment(payload)
            self._send(200, json.dumps(result, ensure_ascii=False), "application/json; charset=utf-8")
        except ImportError:
            self._send(500, json.dumps({"error": "مكتبة faster-whisper غير مثبتة. شغّل: pip install faster-whisper"},
                                       ensure_ascii=False), "application/json; charset=utf-8")
        except Exception as e:  # إرجاع الخطأ للواجهة بدل إسقاط الخادم
            self._send(400, json.dumps({"error": str(e)}, ensure_ascii=False),
                       "application/json; charset=utf-8")

    def log_message(self, fmt, *args):
        return


if __name__ == "__main__":
    print(f"مزامن يعمل على http://0.0.0.0:{PORT}")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
