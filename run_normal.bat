@echo off
REM Normal training runner — larger run for real training. Tune values as needed.
set BATCH_SIZE=32
set LR=0.0001
set MAX_EPOCHS=1000

echo Running normal training with BATCH_SIZE=%BATCH_SIZE% LR=%LR% MAX_EPOCHS=%MAX_EPOCHS%
python "%~dp0\train_unet.py"
if %ERRORLEVEL% neq 0 pause

