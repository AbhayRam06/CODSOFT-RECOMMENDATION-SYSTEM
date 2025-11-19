# Convenience PowerShell script to run the Streamlit app using the project's venv Python

$venvPython = "E:/RECOMMENDATION SYSTEM/venv/Scripts/python.exe"
$scriptPath = "E:/RECOMMENDATION SYSTEM/dataset/Streamlit_app.py"

if (-Not (Test-Path $venvPython)) {
    Write-Error "Venv python not found at $venvPython. Activate your venv or adjust the path."
    exit 1
}

& $venvPython -m streamlit run $scriptPath
