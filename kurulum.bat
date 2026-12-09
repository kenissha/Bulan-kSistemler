@echo off
chcp 65001 >nul
echo === Bulanik Sistemler - CBFCN odevi: kurulum ===
where python >nul 2>nul || (echo [HATA] Python bulunamadi. https://www.python.org adresinden Python 3.10+ kurun ve "Add to PATH" secin. & pause & exit /b 1)
python --version
if not exist .venv (
  echo Sanal ortam olusturuluyor: .venv
  python -m venv .venv || (echo [HATA] venv olusturulamadi & pause & exit /b 1)
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || (echo [HATA] paket kurulumu basarisiz & pause & exit /b 1)
python -m ipykernel install --user --name cbfcn-odev --display-name "Python (CBFCN odev)"
echo.
echo === Kurulum tamam ===
echo Notebook acmak icin : notebook_ac.bat
echo Deneyleri yeniden calistirmak icin: .venv\Scripts\activate  ve  python src\experiment.py
pause
