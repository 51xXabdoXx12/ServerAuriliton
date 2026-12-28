#include <QApplication>
#include <QMainWindow>
#include <QWidget>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QPushButton>
#include <QComboBox>
#include <QLineEdit>
#include <QLabel>
#include <QProgressBar>
#include <QPlainTextEdit>
#include <QCheckBox>
#include <QFileDialog>
#include <QMessageBox>
#include <QProcess>
#include <QThread>
#include <QFile>
#include <QFileInfo>
#include <QDir>
#include <QCoreApplication>
#include <QVector>
#include <QSet>
#include <QMetaType>
#include <QJsonObject>
#include <QJsonArray>
#include <QJsonDocument>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <vector>
#include "whisper.h"

// ============================================================
// إعدادات قابلة للتعديل
// ============================================================
static const int DEFAULT_PARTS = 2;
static const char *VAD_MODEL_NAME = "ggml-silero-v6.2.0.bin";
static const float ENTROPY_THOLD = 2.0f;
static const int MAX_TOKENS_PER_SENTENCE = 40;
static const double SILENCE_MIN_SEC = 1.3;
static const int MAX_REPEAT = 2;
static const int SAMPLE_RATE = 16000;
// تطبيع الصوت يُطبَّق مرة واحدة على الفيديو كله
static const char *AUDIO_FILTER = "highpass=f=100,loudnorm=I=-16:TP=-1.5:LRA=11";

// ============================================================
// نوع بيانات لكل عنصر في النص: كلام أو صمت
// ============================================================
struct Item {
    double start = 0.0;
    double end = 0.0;
    QString text;
    bool silence = false;
};
using ItemList = QVector<Item>;
Q_DECLARE_METATYPE(ItemList)

// تنسيق الوقت بالشكل HH:MM:SS.mmm (يُستخدم في JSON)
static QString fmtTime(double seconds) {
    if (seconds < 0) seconds = 0;
    int ms = qRound(seconds * 1000.0);
    int h = ms / 3600000;
    int m = (ms / 60000) % 60;
    int s = (ms / 1000) % 60;
    int r = ms % 1000;
    return QString("%1:%2:%3.%4")
        .arg(h, 2, 10, QChar('0'))
        .arg(m, 2, 10, QChar('0'))
        .arg(s, 2, 10, QChar('0'))
        .arg(r, 3, 10, QChar('0'));
}


// عدد الخيوط لكل Worker بحيث يكون مجموعها ضمن النسبة المختارة من المعالج
static int threadsPerWorker(int percent, int workers) {
    const int cores = qMax(1, QThread::idealThreadCount());
    const int budget = qMax(1, cores * percent / 100);
    return qMax(1, budget / qMax(1, workers));
}

// يجد موقع بيانات الصوت (chunk "data") داخل ملف WAV
static bool findWavData(const QString &path, qint64 &offset, qint64 &size) {
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) return false;
    char hdr[12];
    if (f.read(hdr, 12) != 12) return false;
    if (strncmp(hdr, "RIFF", 4) != 0 || strncmp(hdr + 8, "WAVE", 4) != 0) return false;
    while (!f.atEnd()) {
        unsigned char ch[8];
        if (f.read(reinterpret_cast<char *>(ch), 8) != 8) return false;
        const qint64 sz = static_cast<qint64>(ch[4]) | (static_cast<qint64>(ch[5]) << 8) |
                          (static_cast<qint64>(ch[6]) << 16) | (static_cast<qint64>(ch[7]) << 24);
        if (strncmp(reinterpret_cast<const char *>(ch), "data", 4) == 0) {
            offset = f.pos();
            size = sz;
            return true;
        }
        if (!f.seek(f.pos() + sz + (sz & 1))) return false;
    }
    return false;
}

// يحذف العبارات المتكررة داخل الجملة نفسها
static QString collapseWordRepeats(const QString &text, int maxCopies) {
    const QStringList words = text.split(' ', Qt::SkipEmptyParts);
    QStringList out;
    for (const QString &word : words) {
        out << word;
        for (int n = 1; n <= 6; ++n) {
            const int total = n * (maxCopies + 1);
            if (out.size() < total) continue;
            const int start = out.size() - total;
            bool periodic = true;
            for (int k = 0; k < total && periodic; ++k)
                if (out[start + k] != out[start + (k % n)]) periodic = false;
            if (periodic) {
                out.erase(out.end() - n, out.end());
                break;
            }
        }
    }
    return out.join(' ');
}

// يزيل التكرار على مستويين: داخل الجملة، وبين الجمل المتشابهة جداً
static ItemList removeRepetitions(const ItemList &in, int maxRepeat) {
    ItemList out;
    QVector<QStringList> recent;
    QString last;
    int sameCount = 0;

    for (Item it : in) {
        if (it.silence) { out.append(it); continue; }

        it.text = collapseWordRepeats(it.text, maxRepeat);
        if (it.text.isEmpty()) continue;

        if (it.text == last) {
            if (++sameCount > maxRepeat) continue;
        } else {
            last = it.text;
            sameCount = 1;
        }

        const QStringList words = it.text.split(' ', Qt::SkipEmptyParts);
        if (words.size() >= 4) {
            QSet<QString> seen;
            for (const QStringList &r : recent)
                for (const QString &w : r) seen.insert(w);
            int hits = 0;
            for (const QString &w : words)
                if (seen.contains(w)) ++hits;
            if (hits * 10 >= words.size() * 7) continue;
        }

        recent.append(words);
        if (recent.size() > 3) recent.removeFirst();
        out.append(it);
    }
    return out;
}

// يدمج أجزاء الكلام، ثم يحذف التكرار، ثم يضيف سطور الصمت بين الجمل
static ItemList buildTimeline(const QVector<ItemList> &parts) {
    ItemList speech;
    for (const auto &p : parts)
        for (const Item &it : p)
            if (!it.silence) speech.append(it);

    std::stable_sort(speech.begin(), speech.end(),
                     [](const Item &a, const Item &b) { return a.start < b.start; });
    speech = removeRepetitions(speech, MAX_REPEAT);

    ItemList out;
    for (int k = 0; k < speech.size(); ++k) {
        out.append(speech[k]);
        if (k + 1 < speech.size()) {
            double gap = speech[k + 1].start - speech[k].end;
            if (gap >= SILENCE_MIN_SEC) {
                Item s;
                s.start = speech[k].end;
                s.end = speech[k + 1].start;
                s.silence = true;
                out.append(s);
            }
        }
    }
    return out;
}

// نص مرتب بدون توقيت: الفقرات تنقطع فقط عند فجوة صمت طويلة
// الجمل لا تنقطع بعلامات الترقيم، والمقاطع تفصلها مسافة
static QString toMergedText(const ItemList &items) {
    QStringList paragraphs;
    QString current;
    bool breakNext = false;

    for (const Item &it : items) {
        if (it.silence) {
            breakNext = true;
            continue;
        }
        const QString t = it.text.trimmed();
        if (t.isEmpty()) continue;

        if (breakNext && !current.isEmpty()) {
            paragraphs << current.trimmed();
            current.clear();
        }
        breakNext = false;

        if (!current.isEmpty()) current += QChar(' ');
        current += t;
    }
    if (!current.trimmed().isEmpty())
        paragraphs << current.trimmed();

    return paragraphs.join(QStringLiteral("\n\n"));
}

// كتابة JSON: start و end و text و type (speech أو silence)
static bool writeJson(const QString &path, const ItemList &items, bool diarize) {
    QJsonArray arr;
    for (const Item &it : items) {
        QJsonObject o;
        o.insert(QStringLiteral("start"), it.start);
        o.insert(QStringLiteral("end"), it.end);
        o.insert(QStringLiteral("text"), it.text);
        o.insert(QStringLiteral("type"), it.silence ? QStringLiteral("silence") : QStringLiteral("speech"));
        if (diarize)
            o.insert(QStringLiteral("speaker"), QJsonValue(QJsonValue::Null));
        arr.append(o);
    }
    QFile f(path);
    if (!f.open(QIODevice::WriteOnly)) return false;
    f.write(QJsonDocument(arr).toJson(QJsonDocument::Indented));
    return true;
}
// يقيّم هل النص مكرر بشكل مرضي: إذا كانت الكلمات الفريدة قليلة جداً مقارنةً بالعدد الكلي
static bool isLooping(const QString &text) {
    const QStringList words = text.split(' ', Qt::SkipEmptyParts);
    if (words.size() < 12) return false;
    QSet<QString> unique(words.begin(), words.end());
    return unique.size() * 100 < words.size() * 35;  // أقل من 35% كلمات فريدة
}

// يحسب نسبة الجمل المكررة في النتيجة
static bool resultLooksLooped(const ItemList &speech) {
    if (speech.isEmpty()) return false;
    int bad = 0;
    for (const Item &it : speech)
        if (isLooping(it.text)) ++bad;
    return bad * 100 >= speech.size() * 20;  // 20% أو أكثر من الجمل مكررة
}
// ============================================================
// Worker: يقرأ جزءاً من ملف الصوت الموحد ويحوّله في خيط مستقل
// ============================================================
class Worker : public QThread {
    Q_OBJECT
public:
    QString audioPath;
    QString modelName;
    QString lang;
    QString prompt;
    qint64 dataOffset = 0;     // بداية بيانات الصوت داخل ملف WAV (بالبايت)
    qint64 dataBytes = 0;      // حجم بيانات الصوت كاملة (بالبايت)
    qint64 startSample = 0;    // أول عينة لهذا الجزء
    qint64 sampleCount = 0;    // عدد العينات (0 = حتى النهاية)
    double offsetSec = 0.0;    // بداية الجزء بالثواني (لتصحيح التوقيت)
    int partIndex = 0;
    int threads = 1;
    int lastPct = -100;
    float entropyThold = ENTROPY_THOLD;  // يتغير عند إعادة المحاولة
    int maxAttempts = 3;
    std::atomic<bool> stopRequested{false};

signals:
    void progress(int partIndex, int percent);
    void status(int partIndex, const QString &text);
    void finishedOk(int partIndex, ItemList items);
    void failed(int partIndex, const QString &message);

protected:
    void run() override {
        if (stopRequested) { emit finishedOk(partIndex, {}); return; }

        // 1) قراءة شريحة هذا الجزء من ملف الصوت الموحد
        QFile f(audioPath);
        if (!f.open(QIODevice::ReadOnly)) {
            emit failed(partIndex, QStringLiteral("تعذر فتح ملف الصوت المؤقت"));
            return;
        }
        const qint64 bytesFromStart = dataBytes - startSample * 4;
        const qint64 wanted = sampleCount > 0 ? sampleCount * 4 : bytesFromStart;
        f.seek(dataOffset + startSample * 4);
        QByteArray raw = f.read(wanted);
        f.close();

        std::vector<float> pcm(raw.size() / sizeof(float));
        std::memcpy(pcm.data(), raw.constData(), pcm.size() * sizeof(float));
        raw.clear();

        if (stopRequested || pcm.empty()) { emit finishedOk(partIndex, {}); return; }

        // 2) تحميل نموذج التحويل
        QString modelPath = QCoreApplication::applicationDirPath() + "/models/ggml-" + modelName + ".bin";
        if (!QFile::exists(modelPath)) {
            emit failed(partIndex, QStringLiteral("ملف النموذج غير موجود:\n") + modelPath);
            return;
        }

        whisper_context_params cp = whisper_context_default_params();
        cp.use_gpu = true;
        QByteArray modelBytes = modelPath.toUtf8();
        whisper_context *ctx = whisper_init_from_file_with_params(modelBytes.constData(), cp);
        if (!ctx) {
            cp.use_gpu = false;
            ctx = whisper_init_from_file_with_params(modelBytes.constData(), cp);
        }
        if (!ctx) {
            emit failed(partIndex, QStringLiteral("تعذر تحميل النموذج"));
            return;
        }

        emit status(partIndex, cp.use_gpu ? QStringLiteral("جاري التحويل على كرت الشاشة (CUDA)...")
                                          : QStringLiteral("جاري التحويل على المعالج (CPU)..."));

        // 3) إعدادات التعرف، مع إعادة المحاولة عند ظهور التكرار
        QByteArray langBytes = lang.toUtf8();
        QByteArray promptBytes = prompt.toUtf8();

        const QString vadPath = QCoreApplication::applicationDirPath() + "/models/" + VAD_MODEL_NAME;
        const bool useVad = QFile::exists(vadPath);
        QByteArray vadBytes = vadPath.toUtf8();

        ItemList speech;
        for (int attempt = 1; attempt <= maxAttempts; ++attempt) {
            if (stopRequested) break;
            speech.clear();

            // في المحاولات التالية نشدّد الإعدادات: حرارة أعلى وحساسية أكبر للتكرار
            const float ent = entropyThold - 0.3f * (attempt - 1);
            const bool greedy = attempt > 1;  // المحاولة الثانية وما بعدها بحث جشع (أسرع وأقل تكراراً)

            emit status(partIndex, QStringLiteral("محاولة %1 من %2...").arg(attempt).arg(maxAttempts));

            whisper_full_params wp = whisper_full_default_params(
                greedy ? WHISPER_SAMPLING_GREEDY : WHISPER_SAMPLING_BEAM_SEARCH);
            wp.language = langBytes.constData();
            wp.translate = false;
            wp.n_threads = threads;
            wp.token_timestamps = true;
            wp.print_progress = false;
            wp.print_realtime = false;
            wp.print_timestamps = false;
            wp.print_special = false;
            wp.initial_prompt = promptBytes.isEmpty() ? nullptr : promptBytes.constData();
            wp.no_context = true;
            wp.no_speech_thold = 0.6f;
            wp.entropy_thold = ent;
            wp.temperature = attempt > 1 ? 0.2f : 0.0f;   // حرارة بسيطة تكسر حلقة النموذج
            wp.offset_ms = 0;
            wp.duration_ms = 0;

            wp.vad = useVad;
            wp.vad_model_path = useVad ? vadBytes.constData() : nullptr;
            wp.vad_params = whisper_vad_default_params();
            wp.vad_params.threshold = 0.5f;
            wp.vad_params.min_silence_duration_ms = 500;
            wp.vad_params.speech_pad_ms = 200;

            wp.abort_callback = [](void *ud) -> bool {
                return static_cast<Worker *>(ud)->stopRequested.load();
            };
            wp.abort_callback_user_data = this;

            lastPct = -100;
            wp.progress_callback = [](whisper_context *, whisper_state *, int p, void *ud) {
                Worker *w = static_cast<Worker *>(ud);
                if (p == 100 || p - w->lastPct >= 5) {
                    w->lastPct = p;
                    emit w->progress(w->partIndex, p);
                }
            };
            wp.progress_callback_user_data = this;

            const int rc = whisper_full(ctx, wp, pcm.data(), static_cast<int>(pcm.size()));
            if (rc != 0 && !stopRequested) {
                whisper_free(ctx);
                emit failed(partIndex, QStringLiteral("فشل التعرف على الكلام"));
                return;
            }

            // 4) تجميع التوكنات في جمل
            speech = collectSentences(ctx);

            // إذا كانت النتيجة سليمة أو تم الإيقاف، نتوقف عن المحاولة
            if (stopRequested || !resultLooksLooped(speech)) break;
            if (attempt < maxAttempts)
                emit status(partIndex, QStringLiteral("تكرار مكتشف، إعادة المحاولة..."));
        }

        whisper_free(ctx);
        emit finishedOk(partIndex, speech);
    }

private:
    // يحوّل توكنات whisper الحالية إلى جمل مع توقيتها
    ItemList collectSentences(whisper_context *ctx) {
        const int eot = whisper_token_eot(ctx);
        const QString ends = QStringLiteral(".!?\u061F\u2026");

        ItemList speech;
        QString cur;
        double curStart = -1.0;
        double curEnd = 0.0;
        int curTokens = 0;

        int nSeg = whisper_full_n_segments(ctx);
        for (int i = 0; i < nSeg; ++i) {
            int nTok = whisper_full_n_tokens(ctx, i);
            for (int j = 0; j < nTok; ++j) {
                whisper_token_data td = whisper_full_get_token_data(ctx, i, j);
                if (td.id >= eot) continue;

                QString piece = QString::fromUtf8(whisper_full_get_token_text(ctx, i, j));
                if (piece.trimmed().isEmpty() && cur.isEmpty()) continue;

                if (curStart < 0) curStart = td.t0 / 100.0;
                curEnd = td.t1 / 100.0;
                cur += piece;
                ++curTokens;

                bool isEnd = false;
                for (QChar c : piece)
                    if (ends.contains(c)) { isEnd = true; break; }

                if (isEnd || curTokens >= MAX_TOKENS_PER_SENTENCE) {
                    if (!cur.trimmed().isEmpty())
                        speech.append(Item{curStart + offsetSec, curEnd + offsetSec, cur.trimmed(), false});
                    cur.clear();
                    curStart = -1.0;
                    curTokens = 0;
                }
            }
        }
        if (!cur.trimmed().isEmpty())
            speech.append(Item{curStart + offsetSec, curEnd + offsetSec, cur.trimmed(), false});
        return speech;
    }
};

// ============================================================
// نافذة التطبيق
// ============================================================
class MainWindow : public QMainWindow {
public:
    MainWindow() {
        setWindowTitle(QStringLiteral("تحويل الفيديو إلى نص مع التوقيت"));

        auto *central = new QWidget(this);
        auto *root = new QVBoxLayout(central);

        // صف الإعدادات
        auto *row = new QHBoxLayout;
        modelBox = new QComboBox;
        // النموذج الأثقل فقط: large-v3 (يحتاج ملف models/ggml-large-v3.bin بجانب البرنامج)
        modelBox->addItems({"large-v3"});
        modelBox->setCurrentText("large-v3");
        langBox = new QComboBox;
        langBox->addItems({"ar", "en", "auto"});
        partsBox = new QComboBox;
        partsBox->addItems({"1", "2", "3", "4"});
        partsBox->setCurrentText(QString::number(DEFAULT_PARTS));
        cpuBox = new QComboBox;
        cpuBox->addItem(QStringLiteral("25%"), 25);
        cpuBox->addItem(QStringLiteral("50%"), 50);
        cpuBox->addItem(QStringLiteral("75%"), 75);
        cpuBox->setCurrentIndex(1);
        chkDiarize = new QCheckBox(QStringLiteral("تمييز المتحدثين (خيار منفصل)"));
        row->addWidget(new QLabel(QStringLiteral("النموذج:")));
        row->addWidget(modelBox);
        row->addWidget(new QLabel(QStringLiteral("اللغة:")));
        row->addWidget(langBox);
        row->addWidget(new QLabel(QStringLiteral("عدد الأجزاء:")));
        row->addWidget(partsBox);
        row->addWidget(new QLabel(QStringLiteral("حد المعالج:")));
        row->addWidget(cpuBox);
        row->addWidget(chkDiarize);
        root->addLayout(row);

        promptEdit = new QLineEdit;
        promptEdit->setPlaceholderText(QStringLiteral("نص تمهيدي اختياري: مصطلحات أو أسماء تتكرر في الفيديو"));
        root->addWidget(promptEdit);

        // صف اختيار الملف والتحكم
        auto *ctrl = new QHBoxLayout;
        btnPick = new QPushButton(QStringLiteral("اختيار فيديو"));
        lblFile = new QLabel(QStringLiteral("لم يتم اختيار ملف"));
        btnStart = new QPushButton(QStringLiteral("ابدأ التحويل"));
        btnStart->setEnabled(false);
        btnStop = new QPushButton(QStringLiteral("إيقاف"));
        btnStop->setEnabled(false);
        ctrl->addWidget(btnPick);
        ctrl->addWidget(lblFile, 1);
        ctrl->addWidget(btnStart);
        ctrl->addWidget(btnStop);
        root->addLayout(ctrl);

        partsLayout = new QVBoxLayout;
        root->addLayout(partsLayout);

        bar = new QProgressBar;
        bar->setRange(0, 100);
        root->addWidget(bar);

        lblStatus = new QLabel;
        root->addWidget(lblStatus);

        out = new QPlainTextEdit;
        out->setLayoutDirection(Qt::RightToLeft);
        root->addWidget(out, 1);

        auto *saveRow = new QHBoxLayout;
        btnSaveTxt = new QPushButton(QStringLiteral("حفظ TXT"));
        btnSaveJson = new QPushButton(QStringLiteral("حفظ JSON"));
        btnSaveTxt->setEnabled(false);
        btnSaveJson->setEnabled(false);
        saveRow->addWidget(btnSaveTxt);
        saveRow->addWidget(btnSaveJson);
        root->addLayout(saveRow);

        setCentralWidget(central);

        connect(btnPick, &QPushButton::clicked, this, [this] {
            QString p = QFileDialog::getOpenFileName(
                this, QStringLiteral("اختر ملف الفيديو"), QString(),
                QStringLiteral("ملفات الفيديو والصوت (*.mp4 *.mkv *.avi *.mov *.webm *.mp3 *.wav *.m4a);;كل الملفات (*.*)"));
            if (!p.isEmpty()) {
                videoPath = p;
                lblFile->setText(QFileInfo(p).fileName());
                btnStart->setEnabled(true);
            }
        });

        connect(btnStart, &QPushButton::clicked, this, [this] { start(); });

        connect(btnStop, &QPushButton::clicked, this, [this] {
            stopping = true;
            for (Worker *w : workers) w->stopRequested = true;
            btnStop->setEnabled(false);
            lblStatus->setText(QStringLiteral("جاري الإيقاف، سيُحفظ ما تم تحويله..."));
        });

        connect(btnSaveTxt, &QPushButton::clicked, this, [this] {
            QString p = QFileDialog::getSaveFileName(
                this, QStringLiteral("حفظ النتائج"), QStringLiteral("transcript.txt"),
                QStringLiteral("ملف نصي (*.txt)"));
            if (p.isEmpty()) return;
            QFile f(p);
            if (f.open(QIODevice::WriteOnly)) {
                f.write(toMergedText(finalItems).toUtf8());
                QMessageBox::information(this, QStringLiteral("تم"), QStringLiteral("تم حفظ النتائج بنجاح"));
            }
        });

        connect(btnSaveJson, &QPushButton::clicked, this, [this] {
            QString p = QFileDialog::getSaveFileName(
                this, QStringLiteral("حفظ JSON"), QStringLiteral("transcript.json"),
                QStringLiteral("ملف JSON (*.json)"));
            if (p.isEmpty()) return;
            if (writeJson(p, finalItems, chkDiarize->isChecked()))
                QMessageBox::information(this, QStringLiteral("تم"), QStringLiteral("تم حفظ JSON بنجاح"));
            else
                QMessageBox::critical(this, QStringLiteral("خطأ"), QStringLiteral("تعذر كتابة الملف"));
        });
    }

private:
    void setBusy(bool busy) {
        btnStart->setEnabled(!busy && !videoPath.isEmpty());
        btnPick->setEnabled(!busy);
        btnStop->setEnabled(busy);
        modelBox->setEnabled(!busy);
        langBox->setEnabled(!busy);
        partsBox->setEnabled(!busy);
        cpuBox->setEnabled(!busy);
        chkDiarize->setEnabled(!busy);
        promptEdit->setEnabled(!busy);
        const bool hasResult = !busy && !finalItems.isEmpty();
        btnSaveTxt->setEnabled(hasResult);
        btnSaveJson->setEnabled(hasResult);
    }

    void clearPartBars() {
        for (QProgressBar *pb : partBars) delete pb;
        partBars.clear();
    }

    void updateOverall() {
        if (partBars.isEmpty()) return;
        int sum = 0;
        for (QProgressBar *pb : partBars) sum += pb->value();
        bar->setValue(sum / partBars.size());
    }

    // الخطوة 1: استخراج الصوت كاملاً مرة واحدة (بالتطبيع) إلى ملف WAV مؤقت
    void start() {
        if (videoPath.isEmpty()) return;

        if (chkDiarize->isChecked()) {
            QMessageBox::information(this, QStringLiteral("تمييز المتحدثين"),
                QStringLiteral("تمييز المتحدثين يحتاج أداة منفصلة (مثل pyannote بلغة Python) "
                               "ولم يُربط بعد بهذا البرنامج. سيُضاف الحقل speaker بقيمة null فقط."));
        }

        clearPartBars();
        out->clear();
        finalItems.clear();
        bar->setValue(0);
        stopping = false;
        partsDone = 0;
        workers.clear();
        setBusy(true);

        audioPath = QDir(QCoreApplication::applicationDirPath()).filePath("tmp_audio.wav");
        lblStatus->setText(QStringLiteral("جاري استخراج الصوت من الفيديو (مرة واحدة)..."));

        auto *ff = new QProcess(this);
        QStringList args = {"-v", "error", "-y", "-i", videoPath, "-vn",
                            "-af", AUDIO_FILTER, "-ac", "1", "-ar", QString::number(SAMPLE_RATE),
                            "-f", "wav", "-acodec", "pcm_f32le", audioPath};

        connect(ff, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
                [this, ff](int code, QProcess::ExitStatus st) {
            const QString err = QString::fromLocal8Bit(ff->readAllStandardError());
            ff->deleteLater();
            if (st != QProcess::NormalExit || code != 0) {
                QMessageBox::critical(this, QStringLiteral("خطأ"),
                    QStringLiteral("فشل استخراج الصوت:\n") + err);
                setBusy(false);
                return;
            }
            if (!findWavData(audioPath, dataOffset, dataBytes) || dataBytes < 4) {
                QMessageBox::critical(this, QStringLiteral("خطأ"),
                    QStringLiteral("ملف الصوت المؤقت غير صالح"));
                setBusy(false);
                return;
            }
            onAudioReady();
        });

        ff->start("ffmpeg", args);
        if (!ff->waitForStarted(5000)) {
            QMessageBox::critical(this, QStringLiteral("خطأ"),
                QStringLiteral("تعذر تشغيل FFmpeg، تأكد من إضافته إلى PATH"));
            ff->deleteLater();
            setBusy(false);
        }
    }

    // الخطوة 2: تقسيم الصوت وتشغيل الأجزاء بالتوازي
    void onAudioReady() {
        const int parts = partsBox->currentText().toInt();
        const int percent = cpuBox->currentData().toInt();
        totalParts = parts;
        partResults.assign(parts, {});

        if (stopping) { finalize(); return; }

        const qint64 totalSamples = dataBytes / 4;
        const qint64 partSamples = totalSamples / parts;

        for (int i = 0; i < parts; ++i) {
            auto *pb = new QProgressBar;
            pb->setRange(0, 100);
            pb->setFormat(QStringLiteral("الجزء %1: %p%").arg(i + 1));
            partsLayout->addWidget(pb);
            partBars.append(pb);
        }

        for (int i = 0; i < parts; ++i) {
            auto *w = new Worker;
            w->audioPath = audioPath;
            w->modelName = modelBox->currentText();
            w->lang = langBox->currentText();
            w->prompt = promptEdit->text();
            w->dataOffset = dataOffset;
            w->dataBytes = dataBytes;
            w->startSample = i * partSamples;
            w->sampleCount = (i == parts - 1) ? 0 : partSamples;
            w->offsetSec = static_cast<double>(w->startSample) / SAMPLE_RATE;
            w->partIndex = i;
            w->threads = threadsPerWorker(percent, parts);
            workers.append(w);

            connect(w, &Worker::progress, this, [this](int idx, int p) {
                partBars[idx]->setValue(p);
                updateOverall();
            }, Qt::QueuedConnection);

            connect(w, &Worker::status, this, [this](int idx, const QString &t) {
                lblStatus->setText(QStringLiteral("الجزء %1: %2").arg(idx + 1).arg(t));
            }, Qt::QueuedConnection);

            connect(w, &Worker::finishedOk, this, [this](int idx, ItemList items) {
                partResults[idx] = items;
                partBars[idx]->setValue(100);
                onPartDone();
            }, Qt::QueuedConnection);

            connect(w, &Worker::failed, this, [this](int idx, const QString &msg) {
                QMessageBox::critical(this, QStringLiteral("خطأ"),
                    QStringLiteral("الجزء %1: %2").arg(idx + 1).arg(msg));
                onPartDone();
            }, Qt::QueuedConnection);

            w->start();
        }
    }

    // يُستدعى عند انتهاء كل جزء (ناجح أو فاشل أو متوقف)
    void onPartDone() {
        ++partsDone;
        autosave();

        if (partsDone < totalParts) {
            updateOverall();
            lblStatus->setText(QStringLiteral("اكتمل %1 من %2 جزءاً (تم الحفظ التلقائي)")
                                   .arg(partsDone).arg(totalParts));
            return;
        }
        finalize();
    }

    void finalize() {
        for (Worker *w : workers) {
            w->wait();
            delete w;
        }
        workers.clear();
        QFile::remove(audioPath);

        finalItems = buildTimeline(partResults);
        out->setPlainText(toMergedText(finalItems));
        bar->setValue(100);

        int sentences = 0;
        for (const Item &it : finalItems)
            if (!it.silence) ++sentences;

        if (stopping)
            lblStatus->setText(QStringLiteral("تم الإيقاف، النتيجة الجزئية: %1 جملة").arg(sentences));
        else
            lblStatus->setText(QStringLiteral("اكتمل التحويل: %1 جملة").arg(sentences));

        setBusy(false);
    }

    // حفظ تلقائي بعد كل جزء في مجلد autosave بجانب البرنامج
    void autosave() {
        const QString dir = QCoreApplication::applicationDirPath() + "/autosave";
        QDir().mkpath(dir);
        writeJson(dir + "/autosave.json", buildTimeline(partResults), chkDiarize->isChecked());
    }

    QString videoPath;
    QString audioPath;
    qint64 dataOffset = 0;
    qint64 dataBytes = 0;
    ItemList finalItems;
    QVector<ItemList> partResults;
    QVector<Worker *> workers;
    QVector<QProgressBar *> partBars;
    QVBoxLayout *partsLayout = nullptr;
    int partsDone = 0;
    int totalParts = 1;
    bool stopping = false;

    QComboBox *modelBox = nullptr;
    QComboBox *langBox = nullptr;
    QComboBox *partsBox = nullptr;
    QComboBox *cpuBox = nullptr;
    QCheckBox *chkDiarize = nullptr;
    QLineEdit *promptEdit = nullptr;
    QPushButton *btnPick = nullptr;
    QPushButton *btnStart = nullptr;
    QPushButton *btnStop = nullptr;
    QPushButton *btnSaveTxt = nullptr;
    QPushButton *btnSaveJson = nullptr;
    QLabel *lblFile = nullptr;
    QLabel *lblStatus = nullptr;
    QProgressBar *bar = nullptr;
    QPlainTextEdit *out = nullptr;
};

int main(int argc, char *argv[]) {
    qRegisterMetaType<ItemList>("ItemList");
    QApplication app(argc, argv);
    MainWindow w;
    w.resize(900, 700);
    w.show();
    return app.exec();
}

#include "main.moc"
