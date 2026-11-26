$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting QUANTUM EDGE services..." -ForegroundColor Cyan

# 1. Start Python FastAPI Backend
$BackendCmd = "cd '$Root\backend'; .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $BackendCmd -WindowStyle Normal

# 2. Start WhatsApp Baileys Bridge
$BridgeCmd = "cd '$Root\whatsapp-bridge'; node src/index.js"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $BridgeCmd -WindowStyle Normal

# 3. Start Next.js Frontend
$FrontendCmd = "cd '$Root\frontend'; npm run dev"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $FrontendCmd -WindowStyle Normal

Write-Host "All 3 services launched:" -ForegroundColor Green
Write-Host "  Backend API : http://127.0.0.1:8000"
Write-Host "  WA Bridge   : http://127.0.0.1:3001"
Write-Host "  Frontend UI : http://localhost:3000"
