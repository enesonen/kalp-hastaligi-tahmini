@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Demo aciliyor, tarayici birazdan acilacak. Kapatmak icin bu pencereyi kapat.
python -m streamlit run demo.py
pause
