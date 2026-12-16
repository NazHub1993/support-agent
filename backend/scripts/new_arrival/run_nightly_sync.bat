@echo off
rem Nightly incremental sync of the data folder into Pinecone.
rem Run sync_data.py by hand ONCE first (it creates ingest_state.json); this only does incremental runs.

cd /d D:\CRAG_Customer_Support\project\backend
if not exist logs mkdir logs

set PYTHONUTF8=1
echo ===== %date% %time% ===== >> logs\sync_data.log
..\.venv\Scripts\python.exe scripts\new_arrival\sync_data.py >> logs\sync_data.log 2>&1
echo exit code %errorlevel% >> logs\sync_data.log
exit /b %errorlevel%
