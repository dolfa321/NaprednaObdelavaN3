@echo off
REM Smoke test runner — small, fast training run for quick verification
REM Adjust the values below if you want even shorter or smaller runs.
set BATCH_SIZE=8
set LR=0.0005
set MAX_EPOCHS=10

echo Running smoke test with BATCH_SIZE=%BATCH_SIZE% LR=%LR% MAX_EPOCHS=%MAX_EPOCHS%
python "%~dp0\train_unet.py"
if %ERRORLEVEL% neq 0 pause

