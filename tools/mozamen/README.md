# مزامن: مزامنة النص العربي مع الصوت

أداة لإنشاء ملف SRT من صوت + نص مصحح. تحدد توقيت كل كلمة من النص المصحح بالاعتماد على تعرف Whisper، ثم تعطيك جدولاً قابلاً للتعديل وتحميل الملف.

## التشغيل
```bash
pip install faster-whisper
cd tools/mozamen
python3 server.py
```
ثم افتح http://127.0.0.1:8765

أول تشغيل ينزّل النموذج تلقائياً (large-v3 حوالي 3.1GB). لتغيير النموذج:
```bash
WHISPER_MODEL=large-v3-turbo python3 server.py
```

## الملفات
- `align.py`: منطق المطابقة وتقسيم المقاطع وتصدير SRT.
- `server.py`: خادم محلي يستقبل الصوت والنص ويرجع المقاطع.
- `index.html`: الواجهة (عربية RTL).
- `test_align.py`: اختبار منطق المطابقة بدون حاجة لنموذج: `python3 test_align.py`.
