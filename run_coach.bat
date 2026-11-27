@echo off
cd /d "%~dp0"
echo Quantum Coach: the quantum computer finds bishop-check squares by itself
echo.
python -u quantum_coach.py --backend ibm --king e8 > coach_log.txt 2>&1
type coach_log.txt
echo.
pause
