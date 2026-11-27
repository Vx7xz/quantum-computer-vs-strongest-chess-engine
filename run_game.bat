@echo off
cd /d "%~dp0"
echo === Quantum vs Stockfish ===
echo.
echo [1/4] Installing Python packages...
python -m pip install -q qiskit qiskit-ibm-runtime chess
if errorlevel 1 (echo Python/pip not found. Install Python first. & pause & exit /b)

echo [2/4] Checking Stockfish...
dir /s /b stockfish*.exe >nul 2>&1
if errorlevel 1 (
  echo Downloading Stockfish 19 for Windows, about 78 MB...
  curl -L -o stockfish.zip https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-windows-x86-64-universal.zip
  tar -xf stockfish.zip
  del stockfish.zip
)

echo [3/4] Checking IBM Quantum key...
python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; S()" >nul 2>&1
if errorlevel 1 (
  echo.
  echo Paste your IBM Quantum API key, then press Enter.
  echo Get it from https://quantum.cloud.ibm.com  - top right - API key - Create
  set /p IBMKEY=Key: 
  python -c "import os; from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(channel='ibm_quantum_platform', token=os.environ['IBMKEY'].strip(), set_as_default=True, overwrite=True); S(); print('Key saved and working.')"
  if errorlevel 1 (echo Key did not work. Check it and run again. & pause & exit /b)
)

echo [4/4] Playing on a real IBM quantum computer. Each quantum move waits in IBM's queue.
echo.
python -u quantum_vs_stockfish.py --backend ibm --elo 1350
echo.
echo Done. Files: game_log.txt, game_moves.json, quantum_vs_stockfish.pgn
pause
