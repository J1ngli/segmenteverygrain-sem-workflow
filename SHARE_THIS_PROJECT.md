**What To Share**
Share this whole folder with other people:

`/Users/jingli/Documents/Codex/MAE Research Folder/segmenteverygrain-src/segmenteverygrain-main`

They can receive it either by:

- zipping the folder and sending the zip
- copying it to an external drive
- putting it in a GitHub repo manually

**Plug-And-Play On Another Mac**
1. Install Miniforge or another Conda distribution.
2. Open Terminal in the project folder.
3. Create the environment:

```bash
conda env create -f environment_macos.yml
```

4. Activate it:

```bash
conda activate segmenteverygrain
```

5. Install the local package:

```bash
pip install -e .
```

6. Put the SAM checkpoint in `models/` if it is not already there:

- `sam_vit_h_4b8939.pth`

The batch script will also try to download it automatically.

**Open The Notebook**

Double-click:

- `launch_jupyter.command`

Or run:

```bash
cd "/path/to/segmenteverygrain-main"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate segmenteverygrain
jupyter lab
```

Then open:

- `Segment_every_grain.ipynb`
- `Train_Unet_model.ipynb`

**Run All Images**

Double-click:

- `run_batch_segmentation.command`

Or run:

```bash
cd "/path/to/segmenteverygrain-main"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate segmenteverygrain
python batch_segment_all.py --zip-results
```

Results will be saved into:

- `batch_outputs/run_YYYYMMDD_HHMMSS/`
- `batch_outputs/run_YYYYMMDD_HHMMSS.zip`

**If You Want GitHub**
This folder is not currently a git repo on this machine, so GitHub push is not set up here. To publish it yourself:

```bash
cd "/path/to/segmenteverygrain-main"
git init
git add .
git commit -m "Prepare shareable segmenteverygrain workflow"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPO.git
git push -u origin main
```

If you want, replace the `https://...` remote with your own GitHub repo URL after you create it on GitHub.
