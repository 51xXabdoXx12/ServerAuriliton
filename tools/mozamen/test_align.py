"""اختبار منطق المزامنة والتصحيح بدون نموذج: python3 test_align.py"""
from align import (correct_and_align, group_cues, split_text_lines,
                   tokens_to_lines, to_srt, fmt_srt_time)

# ما سمعه التعرف التلقائي (الصوت هو المرجع)
asr = [("بسم", 0.0, 0.5), ("الله", 0.5, 1.0), ("الرحمن", 1.0, 1.6),
       ("الرحيم", 1.6, 2.2), ("السلام", 3.0, 3.5), ("عليكم", 3.5, 4.0),
       ("ورحمة", 4.0, 4.6), ("الله", 4.6, 5.0)]

# نص فيه أخطاء: "الرحمان" بدل "الرحمن"، وكلمة "عليكم" ناقصة، و"وبركاته" زائدة
text = "بسم الله الرحمان الرحيم\nالسلام ورحمة الله وبركاته"
lines = split_text_lines(text)

tokens, corrections = correct_and_align(lines, asr)
out_lines, times = tokens_to_lines(tokens)
corrected = [" ".join(l) for l in out_lines]

# التصحيح: "الرحمان" استُبدلت بـ "الرحمن" حسب الصوت
assert corrected[0] == "بسم الله الرحمن الرحيم", corrected
# النقص: "عليكم" أُضيفت من الصوت
assert "عليكم" in corrected[1], corrected
# الزيادة: "وبركاته" بقيت لأنها لا يقابلها صوت
assert corrected[1].endswith("وبركاته"), corrected
# كل كلمة لها وقت، وكل وقت نهايته بعد بدايته
assert len(times) == sum(len(l) for l in out_lines)
assert all(e >= s for s, e in times), times
# كلمة "الرحمن" المصححة تأخذ توقيت الصوت
idx = corrected[0].split().index("الرحمن")
assert abs(times[idx][0] - 1.0) < 1e-6

# سجل التعديلات
froms = [c["from"] for c in corrections]
assert "الرحمان" in froms, corrections
assert any(c["to"] == "عليكم" for c in corrections), corrections

# تقسيم المقاطع وتصدير SRT
cues = group_cues(out_lines, times, "line")
assert len(cues) == 2
for a, b in zip(cues, cues[1:]):
    assert b["start"] >= a["end"]
assert len(group_cues(out_lines, times, "words", 2)) >= 3

assert fmt_srt_time(3725.5) == "01:02:05,500"
print(to_srt(cues))
print("corrected:", corrected)
print("OK")
