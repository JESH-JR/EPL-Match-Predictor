@echo off
cd /d "%~dp0"
title EPL Match Predictor
echo ==== EPL Match Predictor ====
set "ACT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\Anaconda3" "C:\anaconda3") do (
  if exist "%%~P\Scripts\activate.bat" if not defined ACT set "ACT=%%~P\Scripts\activate.bat"
)
if defined ACT (
  echo Using Anaconda: %ACT%
  call "%ACT%"
) else (
  echo Anaconda not found - using default Python
)
python --version
python -c "import sklearn, streamlit, joblib" 2>nul || (
  echo Installing required libraries, please wait...
  python -m pip install -r requirements.txt
)
echo Starting app... your browser will open at http://localhost:8501
echo Close this window to stop the app.
start "" cmd /c "timeout /t 8 >nul & start http://localhost:8501"
python -m streamlit run app\streamlit_app.py --server.headless true
pause
