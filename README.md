# Bone Age From Hand X-Rays

A CNN that looks at a child's hand X-ray, together with their sex, and predicts bone age in months. Doctors compare bone age with real age to spot growth disorders.

**Result: a mean absolute error of 6.2 months on 1,262 held-out X-rays.** Always guessing the average age gives 33.6 months.

This is a learning project, not a medical device.

## Results

| Mean absolute error (months) | Validation (1,261) | Test (1,262) |
|---|---|---|
| **Model** | **6.35** | **6.16** |
| Girls | 6.44 | 6.40 |
| Boys | 6.28 | 5.96 |
| Baseline: always predict the training average | 33.73 | 33.56 |

On the test set, half of the predictions are within 4.7 months and 90% are within 13.1 months.

| Bone age (months) | Test X-rays | Error (months) |
|---|---|---|
| 0-48 | 60 | 6.4 |
| 48-96 | 261 | 6.5 |
| 96-144 | 458 | 7.1 |
| 144-192 | 447 | 4.9 |
| 192-240 | 36 | 7.0 |

![Predicted against reference bone age on the test set](results/predictions_full_test.png)

The winner of the original RSNA challenge reached 4.2 months. That was on the official test set, whose ages are not in the Kaggle copy, so the two numbers are not directly comparable.

## Data

[RSNA Pediatric Bone Age](https://www.kaggle.com/datasets/kmader/rsna-bone-age): 12,611 labelled X-rays. The images are not included in this repo.

Boys and girls mature at different rates, and their bone ages are distributed differently here:

![Bone age distribution for girls and boys](results/age_distribution.png)

## Method

1. **Split:** 80/10/10 into training, validation and test, balanced by age and sex.
2. **Preprocess:** pad each X-ray to a square so the hand keeps its proportions, then resize to 512x512.
3. **Target:** normalise bone age with the mean and standard deviation of the training split only.
4. **Model:** an ImageNet-pretrained ResNet-50. Its image features are joined with the child's sex before the final layers.
5. **Training:** 15 epochs, L1 loss, AdamW with a one-cycle schedule, mixed precision. Augmentation is small rotations, shifts, zooms and brightness or contrast changes.
6. **Evaluation:** the epoch with the best validation error is kept. The test set was scored once, after training.

## Limitations

- The dataset has no patient ID, so if a child was X-rayed more than once, their images could be in both training and test.
- Low-contrast X-rays are a weak spot: six of the ten worst validation misses are very faint images. Contrast normalisation is the first thing to try next.
- There are few X-rays at the youngest and oldest ages, so those error figures are less certain.
- The largest test error is 47 months. The average hides some large misses.
- One training run with one random seed, tested only on data from the same source.

## Run it

Needs Python 3.12 and an NVIDIA GPU with 4 GB of memory.

```
pip install -r requirements.txt
# download the dataset from Kaggle and unzip it into data/raw/
python src/explore.py                                  # age plots and data checks
python src/data.py                                     # split and resize the images
python src/train.py --name trial --subset 1000 --epochs 5   # quick check
python src/train.py --name full                        # about 9 hours on a laptop RTX 3050
python src/evaluate.py --name full --split test
python -m pytest tests
```

If training is interrupted, run the same command again to resume from the last finished epoch.

## Files

- `src/`: data preparation, model, training and evaluation
- `tests/`: checks for padding, splits, normalisation, the sex input and the metrics
- `results/`: metrics, training history and plots
