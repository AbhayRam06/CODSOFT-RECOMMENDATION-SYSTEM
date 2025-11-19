# Recommendation System — Run Instructions

This workspace contains a demo recommendation system and a Streamlit app.

Location summary
- Notebook: `main.ipynb` (project root)
- Dataset files and Streamlit app: `dataset/Streamlit_app.py` and the MovieLens data files (e.g., `movies.dat`, `ratings.dat`)

Quick start (PowerShell, Windows)

1) Use the project's virtual environment Python (recommended, no activation required):

```powershell
& "E:/RECOMMENDATION SYSTEM/venv/Scripts/python.exe" -m streamlit run "E:/RECOMMENDATION SYSTEM/dataset/Streamlit_app.py"
```

2) Or activate the venv then run (from project root):

```powershell
& "E:/RECOMMENDATION SYSTEM/venv/Scripts/Activate.ps1"
streamlit run .\dataset\Streamlit_app.py
```

Install dependencies (if you haven't already):

```powershell
& "E:/RECOMMENDATION SYSTEM/venv/Scripts/python.exe" -m pip install -r "E:/RECOMMENDATION SYSTEM/requirements.txt"
& "E:/RECOMMENDATION SYSTEM/venv/Scripts/python.exe" -m pip install streamlit
```

Stopping Streamlit
- Press Ctrl+C in the terminal where Streamlit is running, or kill the process that owns port 8501.

Notes
- If your dataset uses MovieLens `.dat` files (classic format), the app detects and reads them automatically.
- If you move `Streamlit_app.py` to the project root, you can run `streamlit run Streamlit_app.py` from the root after activating the venv.
