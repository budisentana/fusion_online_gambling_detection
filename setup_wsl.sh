#!/usr/bin/env bash
# Run once inside WSL. Creates a Python 3.12 virtual environment in your WSL home folder
# (not on C:, to avoid slow disk and permission problems) and installs the packages.
# Python 3.12 is used because very new Python versions (3.14) may lack wheels for some packages.
set -e
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv venv --seed --python 3.12 "$HOME/gambling-venv"
source "$HOME/gambling-venv/bin/activate"
python --version
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install gensim scikit-learn scipy pandas PySastrawi
python run_experiment.py --check
echo "Setup finished. Next: source ~/gambling-venv/bin/activate && python run_experiment.py --quick"
