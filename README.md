# Real vs. Fake Faces
CC511 · Introduction to Artificial Intelligence · AASTMT

**Team members**

- Ahmed Ibrahim Eldesoky
- Ahmed Tarek Mansour
- Ahmed Mohamed Elkelany

Can ImageNet features distinguish real portraits from StyleGAN2 faces? This [notebook](CC511_Real_vs_Fake_Faces.ipynb) compares MobileNetV2 and EfficientNetB0 on [Fake vs Real Faces (Hard)](https://www.kaggle.com/datasets/hamzaboulahia/hardfakevsrealfaces).

## Reported results

The project report records the following scores on 258 held-out images. Fake is the positive class at a threshold of 0.5. The [metrics](reported_metrics.csv) were transcribed from the report. All four rows match the test scores in Kaggle Version 1 (run 383729702, 16 December 2026). The notebook includes all 16 executed code cells and 10 plots. See sections 8–10 for fold scores, training curves, confusion matrices and misclassified examples.

| Model | Accuracy | Precision | Recall | F1 | Errors |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 | 98.45% | 98.57% | 98.57% | 98.57% | 4 |
| MobileNetV2 ensemble | 98.84% | 98.58% | 99.29% | 98.93% | 3 |
| EfficientNetB0 | 98.84% | 99.28% | 98.57% | 98.92% | 3 |
| EfficientNetB0 ensemble | 98.84% | 98.58% | 99.29% | 98.93% | 3 |

The accuracy gap represents one image. The two ensembles missed one fake each and flagged two real portraits each. These results cover one generator and one dataset. Performance on unseen generators remains untested.

## Reproduce on Kaggle

1. Import the notebook into a fresh Kaggle session. Attach only the linked dataset with sibling real and fake folders under /kaggle/input.
2. Enable GPU acceleration and internet access for ImageNet weights. The Python dependencies are listed in requirements.txt. Exact package versions from the original run are unavailable.
3. Keep QUICK = False for the full experiment and run all cells in order. QUICK = True reduces the sweep, seeds and folds for a smoke test.
4. Save the executed notebook with outputs. The last cell packages the results directory as results_bundle.zip. Inspect test_metrics.csv, confusion_matrices.png, training curves, fold scores and both .keras models.

## Experiment design

- Decode RGB images, remove exact pixel duplicates and resize to 224 × 224. Each model handles its own input scaling.
- Stratify by label using seed 42. Reserve 20% for testing and split the remainder 80/20 for training and validation.
- Compare three seeds and vary augmentation, batch size, learning rate, epoch budget and early stopping. Select settings by validation loss.
- Average predictions from five stratified folds for each ensemble. Fold scores can be optimistic because validation data influences tuning and early stopping.
- For each single model, try fine-tuning the final 30 backbone layers at 0.00001. Restore the frozen-backbone weights if validation loss fails to improve.
