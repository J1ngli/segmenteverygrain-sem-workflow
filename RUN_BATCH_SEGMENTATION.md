Run all unlabeled SEM images plus the `*_image.*` files in `training_images`:

```bash
cd "/Users/jingli/Documents/Codex/MAE Research Folder/segmenteverygrain-src/segmenteverygrain-main"
source /Users/jingli/miniforge3/etc/profile.d/conda.sh
conda activate segmenteverygrain
python batch_segment_all.py --zip-results
```

Quick smoke test on just one image:

```bash
cd "/Users/jingli/Documents/Codex/MAE Research Folder/segmenteverygrain-src/segmenteverygrain-main"
source /Users/jingli/miniforge3/etc/profile.d/conda.sh
conda activate segmenteverygrain
python batch_segment_all.py --max-images 1 --zip-results
```

What gets created:

- A timestamped folder inside `batch_outputs/`
- A matching `.zip` file if `--zip-results` is used
- One subfolder per input image with:
  - `*_prediction.png`
  - `*_grains.jpg`
  - `*_labels.png`
  - `*_grains.geojson`
  - `*_summary.csv`
  - `*_summary.jpg`
  - `*_mask.png`
  - `*_mask2.jpg`
  - a copy of the original input image
- `manifest.csv` listing success/error for every image

Default inputs:

- `/Users/jingli/Documents/Codex/MAE Research Folder/segmenteverygrain-src/segmenteverygrain-main/sem_unlabeled`
- `/Users/jingli/Documents/Codex/MAE Research Folder/segmenteverygrain-src/segmenteverygrain-main/training_images`

The script uses:

- model: `./models/seg_model_finetuned.keras`
- SAM checkpoint: `./models/sam_vit_h_4b8939.pth`
