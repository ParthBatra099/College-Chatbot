@echo off
echo ========================================
echo   JIIT Chatbot with Ollama
echo ========================================
echo.

REM Check if Ollama is running
curl -s http://localhost:11434/api/tags > nul
if errorlevel 1 (
    echo Starting Ollama...
    start "" "C:\Program Files\Ollama\ollama.exe"
    timeout /t 5
)

REM Activate virtual environment
if exist venv\Scripts\activate (
    call venv\Scripts\activate
)

REM Run chatbot
python src/chatbot.py

pause