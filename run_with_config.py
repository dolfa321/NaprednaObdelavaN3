"""Run train_unet.py using a JSON config file.

Usage (Windows cmd.exe):
  python run_with_config.py config_smoke.json
  python run_with_config.py config_normal.json

The script reads the JSON, sets environment variables BATCH_SIZE, LR, MAX_EPOCHS, then runs train_unet.py in the same venv.
"""
import sys
import json
import os
from pathlib import Path
import subprocess

if len(sys.argv) < 2:
    print('Usage: python run_with_config.py <config.json>')
    sys.exit(1)

config_path = Path(sys.argv[1])
if not config_path.exists():
    print('Config not found:', config_path)
    sys.exit(1)

with open(config_path, 'r') as f:
    cfg = json.load(f)

# Set env vars for the current process and child
env = os.environ.copy()
if 'BATCH_SIZE' in cfg:
    env['BATCH_SIZE'] = str(cfg['BATCH_SIZE'])
if 'LR' in cfg:
    env['LR'] = str(cfg['LR'])
if 'MAX_EPOCHS' in cfg:
    env['MAX_EPOCHS'] = str(cfg['MAX_EPOCHS'])

print('Running with config:', config_path)
print('BATCH_SIZE=', env.get('BATCH_SIZE'), 'LR=', env.get('LR'), 'MAX_EPOCHS=', env.get('MAX_EPOCHS'))

# Run train_unet.py with the same Python interpreter
script = Path(__file__).parent / 'train_unet.py'
if not script.exists():
    print('train_unet.py not found in project root')
    sys.exit(1)

cmd = [sys.executable, str(script)]
proc = subprocess.Popen(cmd, env=env)
proc.wait()
print('Process exited with code', proc.returncode)

