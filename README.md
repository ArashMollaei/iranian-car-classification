# Iranian Car Model Classification — Built From Scratch

## What is this?
My third end-to-end ML project (computer vision), built using only PyTorch
documentation. No copied notebooks, no templates. Every decision below is mine.

## The problem
Predict car model from a photo. 13 classes of common cars in Iran's market
(Pride, Peykan, Samand, Peugeot series, etc.). ~9,700 images scraped from
Iranian car listing sites.

**Challenge:** Several models share the same body (Peugeot 405 and Samand are
built on the same platform; Mazda-2000 and Nissan-Zamiad are visually similar
pickups).

## Dataset
- **Source:** Kaggle community dataset (scraped from Iranian car sites)
- **Size:** 9,737 images, 13 classes
- **Split:** train=6,809 / val=1,454 / test=1,474 (provided by author)
- **Balance:** Well-balanced (585–1,005 per class)
- **Quality:** 0 corrupted files

## Preprocessing decisions

| Decision | Why |
|---|---|
| Use provided split | Honest evaluation; test set stays untouched |
| Resize to 64×64 | Fixed input size; 220×165 too heavy for CPU training |
| RGB (not grayscale) | Color helps distinguish details (lights, trim) |
| Augmentation (train only) | Horizontal flip + rotation to prevent memorization |
| Batch 64, shuffle train | SGD needs randomness; eval must be deterministic |

## Models compared

| Model | Test Accuracy | Notes |
|-------|---------------|-------|
| MLP (from scratch) | ~27% | Severe overfitting; no inductive bias for images |
| **CNN (from scratch)** | **71.5%** | Conv layers capture local patterns; dropout prevents overfit |

## Why CNN beats MLP?

MLP flattens the image into a vector — pixel position matters, no concept of
"local features". CNN uses small filters that slide across the image, detecting
edges, shapes, and parts regardless of position. This is exactly what's needed
to distinguish visually similar cars (e.g., Peugeot 405 vs Samand).

## Training details

- **Optimizer:** Adam with weight decay (1e-4)
- **Early stopping:** patience=3 on val accuracy
- **Best weights saved:** highest val accuracy, not last epoch
- **Training time:** ~20 minutes on CPU (20 epochs)

## What I learned

1. **Inductive bias matters:** MLP on images = 27%, CNN = 70%. Same data,
    different architecture assumptions. CNN encodes "local features + translation
    invariance" which is exactly what image recognition needs.

2. **Overfitting is real:** Without augmentation, MLP memorized training data
    (81% train, 21% val). Augmentation forces the model to learn shapes, not pixels.

3. **Early stopping prevents overfitting:** Train until val accuracy stops improving,
    then load best weights. Saves compute and prevents degradation.

4. **Confusion matrix reveals dataset difficulty:** Visually similar pairs (Peugeot
    405 ↔ Samand, Mazda-2000 ↔ Nissan-Zamiad) are the hardest — the model fails
    "intelligently", not randomly.

## Honest limitations

- **No transfer learning:** A pretrained ResNet would likely hit 90%+, but the goal
    here was to understand CNN fundamentals, not maximize accuracy
- **Dataset is scraped:** potential label noise, inconsistent angles/lighting
- **Small input size:** 64×64 limits detail capture; larger (128×128 or 224×224)
    would help
- **No test-time augmentation:** could squeeze out 1-2% more

## Future work

- Transfer learning (ResNet18 fine-tuned)
- Larger input (128×128 or 224×224)
- More aggressive augmentation (color jitter, cutout)
- Ensemble of CNN + MLP for different feature types

## Run it

1. Install dependencies:
    ```bash
    pip install torch torchvision 
    pip install -r requirements.txt
2. Download dataset:
    import kagglehub
    path = kagglehub.dataset_download("usefashrfi/iran-used-cars-dataset")
3. Run the notebook:
    Open notebooks/eda.ipynb
    Run all cells (EDA → Training → Evaluation)
