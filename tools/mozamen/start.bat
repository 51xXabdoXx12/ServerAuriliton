@echo off
chcp 65001 >nul
REM تشغيل مزامن على Windows: ينشئ بيئة Python داخل مجلد البرنامج ويثبت المكتبات ثم يشغل الخادم
REM كل شي (البيئة، الكاش، النموذج) يبقى داخل مجلد tools\mozamen وما ينحفظ على C

cd /d "%~dp0"
set "PIP_CACHE_DIR=%~dp0cache\pip"
set "HF_HOME=%~dp0models\hf_cache"

if not exist "venv\Scripts\python.exe" (
    echo إنشاء بيئة Python...
    python -m venv venv || goto :error
)

call venv\Scripts\activate.bat
echo تثبيت المكتبات...
python -m pip install -r requirements.txt || goto :error

echo تشغيل مزامن على http://127.0.0.1:8765
python server.py
goto :eof

:error
echo حدث خطأ أثناء التثبيت أو التشغيل.
pause
