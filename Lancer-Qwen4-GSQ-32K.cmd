@echo off
setlocal
set "PYTHONUTF8=1"
set "MODEL=%USERPROFILE%\Documents\Strata-Qwen4"
if not "%~1"=="" set "MODEL=%~1"
echo Qwen4 GSQ IQ2_S - requetes independantes. Tapez /quit pour quitter.
"%MODEL%\env\Scripts\python.exe" "%~dp0terminal\qwen4_rx6700xt.py" "%MODEL%" --gsq --context 32768 --interactive
if errorlevel 1 pause
