@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3.11 -m venv .venv
if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv
if not exist .venv\Scripts\python.exe goto fail
.venv\Scripts\python.exe setup_data.py || goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
if exist bert_roles\model.safetensors (
    .venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu || goto fail
    .venv\Scripts\python.exe -m pip install -r requirements-pretrained.txt || goto fail
)
echo Open http://127.0.0.1:8000 after server startup
.venv\Scripts\python.exe app.py
:fail
pause
