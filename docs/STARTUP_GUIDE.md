# TNBC-DT — Startup guide (environment setup)

This project uses **Python 3.10+** (3.10 or **3.11** recommended). Dependencies are listed in **`requirements.txt`** at the repository root.

Choose **one** environment strategy:

| Option | Best when… |
|--------|------------|
| **[A. venv](#a-python-venv-recommended-for-most-users)** | You want a lightweight, built-in virtualenv with `pip` only (no Anaconda). |
| **[B. Conda / Mamba](#b-conda-or-mamba)** | You already use Anaconda/Miniconda/Mambaforge or need conda-forge binaries. |

All commands below assume your **current working directory** is the project root:

```text
TNBC-DT/
├── config/
├── data/
├── requirements.txt
├── run_phase1.py
└── ...
```

---

## A. Python `venv` (recommended for most users)

### A.1 Create the environment

**Windows (PowerShell):**

```powershell
cd path\to\TNBC-DT
python -m venv .venv
```

**macOS / Linux:**

```bash
cd /path/to/TNBC-DT
python3 -m venv .venv
```

If `python` / `python3` is not found, install Python from [python.org](https://www.python.org/downloads/) or your OS package manager, then retry.

### A.2 Activate

**Windows — PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

If execution policy blocks activation:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\.venv\Scripts\Activate.ps1
```

**Windows — Command Prompt (`cmd.exe`):**

```cmd
.venv\Scripts\activate.bat
```

**macOS / Linux (bash/zsh):**

```bash
source .venv/bin/activate
```

Your shell prompt should show `(.venv)` when active.

### A.3 Upgrade pip and install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### A.4 Deactivate (when finished)

```bash
deactivate
```

---

## B. Conda or Mamba

### B.1 Conda (Anaconda / Miniconda)

Create an environment with a fixed Python version, then install from `requirements.txt` with **pip** inside that env (keeps versions aligned with the project file):

```bash
cd /path/to/TNBC-DT

conda create -n tnbc_dt python=3.11 -y
conda activate tnbc_dt

python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Notes:**

- Using **`pip install -r requirements.txt`** inside the conda env is fine and matches how the project was specified.
- Avoid mixing `conda install` for the same packages unless you know how to resolve conflicts.

### B.2 Mamba (faster solver; optional)

If you use [Mamba](https://mamba.readthedocs.io/):

```bash
mamba create -n tnbc_dt python=3.11 -y
mamba activate tnbc_dt

python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Verify the installation

With the environment **activated**:

```bash
python -c "import pandas, sklearn, xgboost, streamlit; print('OK')"
```

You should see `OK` with no errors.

---

## Run the pipeline (after data are in place)

From the project root, with env activated:

```bash
python run_phase1.py
python run_phase2.py
python run_phase3.py
python run_phase4.py
```

**Dashboard:**

```bash
streamlit run dashboard/app.py
```

See **`TNBC_DT_COMPLETE_GUIDE.md`** and **`docs/TNBC_DT_MANUSCRIPT_CONTEXT.md`** for phase details.

---

## Troubleshooting

| Issue | What to try |
|-------|-------------|
| **`pip` not found** | Use `python -m pip` instead of `pip`. |
| **`numpy` / build errors** | Use Python **3.10 or 3.11**; upgrade pip; on Windows, install [Visual C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) if a package needs compilation. |
| **`xgboost` / `shap` errors** | Project pins **`xgboost<3`** for SHAP compatibility; keep `requirements.txt` as-is. |
| **Wrong Python** | Run `where python` (Windows) or `which python` (Unix) after activate — should point inside `.venv` or `conda env`. |

---

## Quick reference card

| Step | venv | conda |
|------|------|--------|
| Create | `python -m venv .venv` | `conda create -n tnbc_dt python=3.11 -y` |
| Activate (Win PS) | `.\.venv\Scripts\Activate.ps1` | `conda activate tnbc_dt` |
| Activate (Unix) | `source .venv/bin/activate` | `conda activate tnbc_dt` |
| Install | `pip install -r requirements.txt` | same, after activate |
