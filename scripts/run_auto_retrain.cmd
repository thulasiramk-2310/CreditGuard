@echo off
rem Entry point for the scheduled automated retraining job (see schedule_retrain.ps1).
cd /d "%~dp0.."
if not exist logs mkdir logs
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" -m src.pipelines.auto_retrain %* >> logs\auto_retrain_stdout.log 2>&1
