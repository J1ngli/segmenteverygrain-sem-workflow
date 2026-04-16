# Segmentation Run Guide

## Launch the notebook

```bash
cd "/Users/jingli/Documents/Codex/MAE Research Folder/segmenteverygrain-src/segmenteverygrain-main"
source /Users/jingli/miniforge3/etc/profile.d/conda.sh
conda activate segmenteverygrain
jupyter lab
```

Then open `Segment_every_grain.ipynb`.

## Default paths already set in the notebook

- U-Net model: `./models/seg_model_finetuned.keras`
- Example SEM image: `./sem_unlabeled/prac7_etched/prac7_etched_070.tif`
- Output prefix: `./outputs/prac7_etched_070`

## Run from Terminal without clicking cells

```bash
cd "/Users/jingli/Documents/Codex/MAE Research Folder/segmenteverygrain-src/segmenteverygrain-main"
source /Users/jingli/miniforge3/etc/profile.d/conda.sh
conda activate segmenteverygrain
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Segment_every_grain.ipynb
```

## Output files

After the notebook runs, look in `./outputs/` for files like:

- `prac7_etched_070_grains.jpg`
- `prac7_etched_070_mask.png`
- `prac7_etched_070_mask2.jpg`
- `prac7_etched_070_grains.geojson`
- `prac7_etched_070_summary.csv`
- `prac7_etched_070_summary.jpg`
