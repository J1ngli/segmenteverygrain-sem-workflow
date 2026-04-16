#!/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"

find_conda_sh() {
  if command -v conda >/dev/null 2>&1; then
    conda info --base 2>/dev/null | awk '{print $1"/etc/profile.d/conda.sh"}'
    return 0
  fi

  local candidates=(
    "$HOME/miniforge3/etc/profile.d/conda.sh"
    "$HOME/mambaforge/etc/profile.d/conda.sh"
    "$HOME/miniconda3/etc/profile.d/conda.sh"
    "$HOME/anaconda3/etc/profile.d/conda.sh"
  )

  local candidate
  for candidate in "${candidates[@]}"; do
    if [ -f "$candidate" ]; then
      echo "$candidate"
      return 0
    fi
  done

  return 1
}

CONDA_SH="$(find_conda_sh || true)"
if [ -z "${CONDA_SH:-}" ] || [ ! -f "$CONDA_SH" ]; then
  echo "Could not find conda. Install Miniforge/Conda first."
  read -r -p "Press Enter to close..."
  exit 1
fi

cd "$REPO_DIR"
source "$CONDA_SH"
conda activate segmenteverygrain

echo "Launching JupyterLab from:"
echo "$REPO_DIR"
jupyter lab
