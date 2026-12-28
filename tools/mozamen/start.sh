#!/usr/bin/env bash
# تشغيل مزامن على Linux / macOS: ينشئ بيئة Python داخل مجلد البرنامج ويثبت المكتبات ثم يشغل الخادم
set -e
cd "$(dirname "$0")"
export PIP_CACHE_DIR="$PWD/cache/pip"
export HF_HOME="$PWD/models/hf_cache"

if [ ! -x venv/bin/python ]; then
    echo "إنشاء بيئة Python..."
    python3 -m venv venv
fi

. venv/bin/activate
echo "تثبيت المكتبات..."
python -m pip install -r requirements.txt
echo "تشغيل مزامن على http://127.0.0.1:8765"
python server.py
