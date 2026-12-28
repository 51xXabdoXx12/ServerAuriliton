"""منطق المزامنة والتصحيح: يربط النص بتوقيتات الكلمات القادمة من Whisper، ويصحح الأخطاء حسب الصوت.

- correct_and_align: يقارن النص بما سمعه التعرف التلقائي، ويعطي كل كلمة وقتها ونسخة مصححة.
- group_cues: يقسم الكلمات إلى مقاطع (كل سطر مقطع، أو عدد ثابت من الكلمات).
- to_srt: يحول المقاطع إلى صيغة SRT.

قواعد التصحيح:
- كلمة في النص تختلف عن الصوت (استبدال): تُستبدل بما سمعه التعرف.
- كلمة سمعها التعرف وغير موجودة في النص (نقص): تُضاف.
- كلمة في النص لا يقابلها أي شيء في الصوت (زيادة): تبقى كما هي وتُعلَّم كمشكوك فيها.
"""
import difflib
import re
from dataclasses import dataclass

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_word(word: str) -> str:
    """تبسيط الكلمة العربية للمقارنة: إزالة التشكيل والتطويل والترقيم وتوحيد الألف والهاء والياء."""
    w = _DIACRITICS.sub("", word)
    w = w.replace("\u0640", "")  # التطويل
    w = re.sub("[إأآٱ]", "ا", w)
    w = w.replace("ة", "ه").replace("ى", "ي")
    w = _PUNCT.sub("", w)
    return w.lower().strip()


def split_text_lines(text: str):
    """يرجع قائمة أسطر، كل سطر قائمة كلمات (تجاهل الأسطر الفارغة)."""
    lines = []
    for raw in text.splitlines():
        words = raw.split()
        if words:
            lines.append(words)
    return lines


@dataclass
class Token:
    word: str
    line: int
    start: float = None
    end: float = None
    original: str = ""      # الكلمة الأصلية من النص (فارغة إذا أُضيفت)
    changed: bool = False   # هل تم تصحيحها أو إضافتها


def correct_and_align(lines, asr_words):
    """lines: أسطر النص (قوائم كلمات). asr_words: قائمة (word, start, end) من التعرف.
    يرجع (tokens, corrections): tokens كلمات مصححة مع أوقاتها، corrections قائمة التعديلات."""
    user_flat = [(w, li) for li, line in enumerate(lines) for w in line]
    if not user_flat:
        return [], []
    if not asr_words:
        return ([Token(w, li, None, None, w, False) for w, li in user_flat],
                [])

    u_norm = [normalize_word(w) for w, _ in user_flat]
    a_norm = [normalize_word(w[0]) for w in asr_words]
    matcher = difflib.SequenceMatcher(a=u_norm, b=a_norm, autojunk=False)

    tokens, corrections = [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                w, li = user_flat[i1 + k]
                _, s, e = asr_words[j1 + k]
                tokens.append(Token(w, li, s, e, w, False))

        elif tag == "replace":
            # الصوت هو المرجع: نستبدل الكلمات المختلفة بما سمعه التعرف
            paired = min(i2 - i1, j2 - j1)
            for k in range(j2 - j1):
                asr_w, s, e = asr_words[j1 + k]
                if k < paired:
                    orig, li = user_flat[i1 + k]
                else:
                    orig, li = "", user_flat[min(i1 + k, i2 - 1)][1]
                tokens.append(Token(asr_w, li, s, e, orig, True))
            # كلمات النص الزائدة بدون مقابل صوتي: تبقى كما هي وتُعلَّم
            for i in range(i1 + paired, i2):
                w, li = user_flat[i]
                tokens.append(Token(w, li, None, None, w, True))
            corrections.append({
                "from": " ".join(w for w, _ in user_flat[i1:i2]),
                "to": " ".join(asr_words[j][0] for j in range(j1, j2)),
            })

        elif tag == "insert":
            # كلمات سمعها التعرف ولم تكن في النص
            line = user_flat[i1 - 1][1] if i1 > 0 else user_flat[0][1]
            for j in range(j1, j2):
                asr_w, s, e = asr_words[j]
                tokens.append(Token(asr_w, line, s, e, "", True))
            corrections.append({"from": "", "to": " ".join(asr_words[j][0] for j in range(j1, j2))})

        elif tag == "delete":
            # كلمات في النص لا يقابلها صوت: نبقيها بدون توقيت ونعلّمها
            for i in range(i1, i2):
                w, li = user_flat[i]
                tokens.append(Token(w, li, None, None, w, True))
            corrections.append({"from": " ".join(w for w, _ in user_flat[i1:i2]), "to": "",
                                "note": "لا يقابلها صوت، تم الإبقاء عليها"})

    _fill_missing_times(tokens, asr_words)
    return tokens, corrections


def _fill_missing_times(tokens, asr_words):
    known = [i for i, t in enumerate(tokens) if t.start is not None]
    if not known:
        total = asr_words[-1][2] if asr_words else 0.0
        step = total / max(len(tokens), 1)
        for k, t in enumerate(tokens):
            t.start, t.end = k * step, (k + 1) * step
        return

    first, last = known[0], known[-1]
    for i in range(0, first):
        tokens[i].start = tokens[i].end = tokens[first].start
    for i in range(last + 1, len(tokens)):
        tokens[i].start = tokens[i].end = tokens[last].end
    for a, b in zip(known, known[1:]):
        gap = b - a
        if gap <= 1:
            continue
        s0, e0 = tokens[a].end, tokens[b].start
        for k in range(1, gap):
            t = s0 + (e0 - s0) * k / gap
            tokens[a + k].start = tokens[a + k].end = t


def tokens_to_lines(tokens):
    """يحول Token إلى (lines, word_times) مرتبة حسب أسطر النص الأصلية."""
    if not tokens:
        return [], []
    max_line = max(t.line for t in tokens)
    lines = [[] for _ in range(max_line + 1)]
    times = [[] for _ in range(max_line + 1)]
    for t in tokens:
        lines[t.line].append(t.word)
        times[t.line].append((t.start, t.end))
    keep = [i for i in range(len(lines)) if lines[i]]
    lines = [lines[i] for i in keep]
    times = [times[i] for i in keep]
    flat_times = [tm for line in times for tm in line]
    return lines, flat_times


def group_cues(lines, word_times, mode="line", max_words=6):
    """lines: قائمة أسطر (كل سطر قائمة كلمات). word_times: أوقات الكلمات بالترتيب.
    mode='line': كل سطر مقطع مستقل. mode='words': كل max_words كلمة مقطع."""
    cues = []
    idx = 0
    for words in lines:
        count = len(words)
        chunks = [(0, count)]
        if mode == "words" and max_words > 0:
            chunks = [(s, min(s + max_words, count)) for s in range(0, count, max_words)]
        for cs, ce in chunks:
            seg = words[cs:ce]
            tm = word_times[idx + cs: idx + ce]
            start = tm[0][0]
            end = tm[-1][1]
            cues.append({"start": round(start, 3), "end": round(max(end, start + 0.2), 3),
                         "text": " ".join(seg)})
        idx += count

    # منع التداخل بين المقاطع
    for prev, cur in zip(cues, cues[1:]):
        if cur["start"] < prev["end"]:
            cur["start"] = prev["end"]
            if cur["end"] < cur["start"] + 0.2:
                cur["end"] = round(cur["start"] + 0.2, 3)
    return cues


def fmt_srt_time(sec: float) -> str:
    if sec < 0:
        sec = 0.0
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(cues) -> str:
    blocks = []
    for i, c in enumerate(cues, 1):
        blocks.append(f"{i}\n{fmt_srt_time(c['start'])} --> {fmt_srt_time(c['end'])}\n{c['text']}\n")
    return "\n".join(blocks)
