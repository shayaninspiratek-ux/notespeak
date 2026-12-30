@echo off
rem Double-click this file on Windows to start NoteSpeak.
cd /d "%~dp0"
python -m pip install -q -r requirements.txt
python app.py
pause
