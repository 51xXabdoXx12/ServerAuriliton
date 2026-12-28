"""منطق المزامنة: يربط نص المستخدم (المصحّح) بتوقيتات الكلمات القادمة من Whisper.

- align_words: يطابق كلمات النص مع كلمات التعرف ويعطي لكل كلمة من النص وقت بداية ونهاية.
- group_cues: يقسم الكلمات إلى مقاطع (كل سطر مقطع، أو عدد ثابت من الكلمات).
- to_srt: يحول المقاطع إلى صيغة SRT.
"""
import difflib
import re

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


def align_words(user_words, asr_words):
    """user_words: قائمة نصوص. asr_words: قائمة (word, start, end).
    يرجع قائمة (start, end) بطول user_words."""
    n = len(user_words)
    if n == 0:
        return []
    if not asr_words:
        return [(0.0, 0.0)] * n

    u_norm = [normalize_word(w) for w in user_words]
    a_norm = [normalize_word(w[0]) for w in asr_words]
    times = [None] * n

    matcher = difflib.SequenceMatcher(a=u_norm, b=a_norm, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                _, s, e = asr_words[j1 + k]
                times[i1 + k] = (s, e)
        elif tag == "replace" and j2 > j1:
            # توزيع كلمات النص المستبدلة خطياً على مدى كلمات التعرف المقابلة
            span_start = asr_words[j1][1]
            span_end = asr_words[j2 - 1][2]
            count = i2 - i1
            step = (span_end - span_start) / count
            for k in range(count):
                times[i1 + k] = (span_start + k * step, span_start + (k + 1) * step)
        # tag == "insert" / "delete": تُملأ لاحقاً بالاستيفاء

    # استيفاء الكلمات غير المعروفة بين أقرب كلمتين معروفتين
    known = [i for i in range(n) if times[i] is not None]
    if not known:
        total = asr_words[-1][2]
        step = total / n
        return [(k * step, (k + 1) * step) for k in range(n)]

    first, last = known[0], known[-1]
    for i in range(0, first):
        times[i] = (times[first][0], times[first][0])
    for i in range(last + 1, n):
        times[i] = (times[last][1], times[last][1])
    for a, b in zip(known, known[1:]):
        gap = b - a
        if gap <= 1:
            continue
        s0, e0 = times[a][1], times[b][0]
        for k in range(1, gap):
            t = s0 + (e0 - s0) * k / gap
            times[a + k] = (t, t)
    return times


def group_cues(lines, word_times, mode="line", max_words=6):
    """lines: قائمة أسطر (كل سطر قائمة كلمات). word_times: نتيجة align_words.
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
