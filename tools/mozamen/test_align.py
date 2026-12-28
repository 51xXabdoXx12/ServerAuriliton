"""اختبار بسيط لمنطق المزامنة: python3 test_align.py"""
from align import align_words, group_cues, split_text_lines, to_srt, fmt_srt_time

# كلمات تعرف تلقائي (فيها خطأ: "الرحيم" مكان "الرحيم" مع اختلاف، وفجوة صمت)
asr = [("بسم", 0.0, 0.5), ("الله", 0.5, 1.0), ("الرحمن", 1.0, 1.6),
       ("الرحيم", 1.6, 2.2), ("السلام", 3.0, 3.5), ("عليكم", 3.5, 4.0)]

# النص المصحّح من المستخدم (فيه تشكيل وكلمة زائدة)
text = "بِسمِ اللهِ الرحمنِ الرحيمِ\nالسلام عليكم ورحمة الله"

lines = split_text_lines(text)
flat = [w for line in lines for w in line]
wt = align_words(flat, asr)

assert len(wt) == len(flat)
assert all(e >= s for s, e in wt), wt
assert abs(wt[0][0] - 0.0) < 1e-6          # "بِسمِ" تطابق "بسم"
assert abs(wt[4][0] - 3.0) < 1e-6          # "السلام" تطابق بعد الصمت
assert wt[5][0] >= wt[4][1] - 1e-6         # "ورحمة" بين كلمتين معروفتين

cues = group_cues(lines, wt, "line")
assert len(cues) == 2
for a, b in zip(cues, cues[1:]):
    assert b["start"] >= a["end"]

words_cues = group_cues(lines, wt, "words", 2)
assert len(words_cues) == 4

assert fmt_srt_time(3725.5) == "01:02:05,500"
print(to_srt(cues))
print("OK")
