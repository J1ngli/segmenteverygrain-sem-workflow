# Fine-Tuning Guide

## Where to put your files

Put your annotated image/mask pairs here:

`/Users/jingli/Documents/Codex/MAE Research Folder/segmenteverygrain-src/segmenteverygrain-main/training_images`

Use names like:

- `sample1_image.png`
- `sample1_mask.png`

The mask must be grayscale with:

- `0` = background
- `1` = grain interior
- `2` = grain boundary

## One-time environment setup

From Terminal:

```bash
cd "/Users/jingli/Documents/Codex/MAE Research Folder/segmenteverygrain-src/segmenteverygrain-main"
source /Users/jingli/miniforge3/etc/profile.d/conda.sh
conda env create -f environment_macos.yml
```

## Launch JupyterLab

```bash
cd "/Users/jingli/Documents/Codex/MAE Research Folder/segmenteverygrain-src/segmenteverygrain-main"
source /Users/jingli/miniforge3/etc/profile.d/conda.sh
conda activate segmenteverygrain
jupyter lab
```

Then open `Train_Unet_model.ipynb`.

## Recommended notebook edits

Use this in the training notebook instead of the default training cells so you fine-tune from the existing pretrained model and use blur-aware augmentation:

```python
from keras.optimizers import Adam
from keras.saving import load_model

model = load_model(
    "models/seg_model.keras",
    custom_objects={"weighted_crossentropy": seg.weighted_crossentropy},
)
model.compile(optimizer=Adam(), loss=seg.weighted_crossentropy, metrics=["accuracy"])
```

```python
input_dir = "./training_images/"
patch_dir = "./patches/"
image_dir, mask_dir = seg.patchify_training_data(input_dir, patch_dir)
```

```python
train_dataset, val_dataset, test_dataset = seg.create_train_val_test_data(
    image_dir,
    mask_dir,
    augmentation=True,
    split_by_source=True,
    blur_probability=0.5,
    blur_kernel_size=11,
    blur_sigma_min=0.8,
    blur_sigma_max=3.0,
    noise_probability=0.3,
    jpeg_probability=0.2,
)
```

```python
model = seg.create_and_train_model(
    train_dataset,
    val_dataset,
    test_dataset,
    model_file="models/seg_model.keras",
    epochs=50,
)
```

```python
model.save("models/seg_model_finetuned.keras")
```

## Notes for a 4-5 image dataset

- Re-run `patchify_training_data()` after adding or changing masks.
- Source-level splitting matters a lot with only a few annotated images.
- With 4-5 annotated images, start with `epochs=30` to `50` and inspect results before going longer.
- If the images are very blurry, keep the blur augmentation on.
