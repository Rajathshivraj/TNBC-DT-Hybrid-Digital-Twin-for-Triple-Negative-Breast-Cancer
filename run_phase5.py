"""
Phase 5: Clinical Dashboard
===========================
Run: streamlit run dashboard/app.py

Or: python -m streamlit run dashboard/app.py
"""
if __name__ == "__main__":
    import subprocess
    import sys
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", "dashboard/app.py"] + sys.argv[1:]))
