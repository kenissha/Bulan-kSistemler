@echo off
chcp 65001 >nul
if not exist .venv (echo Once kurulum.bat calistirin. & pause & exit /b 1)
call .venv\Scripts\activate.bat
jupyter notebook notebooks\cbfcn_sigorta_dolandiricilik.ipynb
