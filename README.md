# Blindspot

[![CI](https://github.com/hyxdo/blindspot/actions/workflows/ci.yml/badge.svg)](https://github.com/hyxdo/blindspot/actions/workflows/ci.yml)

Image classifiers can be right about a photo and wrong about the same photo taken a little darker, a little blurrier, or framed a little differently. Blindspot finds those conditions, saves them so they can be reproduced exactly, and tests whether fine-tuning fixes them.

![Blindspot showing a small gamma change flipping a pretrained model's prediction](docs/app.jpg)

Built with Python, PyTorch, NumPy, OpenCV, and Streamlit.

## Try it

Python 3.10 or newer.

```bash
git clone https://github.com/hyxdo/blindspot.git
cd blindspot
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[app]"
blindspot app
```

Click **Use the sample photo**, then **Find breaking points**. The first run downloads the pretrained weights from torchvision.

## Use Blindspot in a Python project

For the library and CLI, install without the optional Streamlit app.

```bash
python -m pip install git+https://github.com/hyxdo/blindspot.git
```

Try the bundled photo first. The example prints the settings that change the predicted class. The first run downloads ResNet-18 weights.

```python
from blindspot import SAMPLE_IMAGE
from blindspot.cases import read_image
from blindspot.model import Classifier
from blindspot.perturb import sweep_grid
from blindspot.sweep import sweep

classifier = Classifier.pretrained("resnet18")
image = read_image(SAMPLE_IMAGE)
result = sweep(image, classifier, grid=sweep_grid(["exposure", "blur"]))

for row in result.failures:
    print(row.perturbation.describe(), result.clean[0].label, "->", row.top[0].label)
```

To save these failures, pass the predictions from the sweep. Saving encodes the photo once. Replaying runs the model again to check that the results still match.

```python
from blindspot.cases import CaseStore

store = CaseStore("regression_cases")
cases = store.save_predictions(
    image, classifier, result.clean,
    ((row.perturbation, row.top) for row in result.failures),
)
assert all(store.replay(case, classifier).reproduced for case in cases)
```

Use the same image, classifier and optional `true_label` as the original sweep. For a custom model, use `store.replay(case, classifier)` in your own test suite. The CLI loads torchvision architectures.

To test your own PyTorch model, supply its class names in logit order and the same preprocessing you use for evaluation. Load the classifier once and reuse it across images.

```python
classifier = Classifier(
    model, preprocess, labels=["cat", "dog"], identity={"arch": "pets-v1"}, batch_size=8
)
```

Pass an RGB `uint8` NumPy image shaped `(height, width, 3)`. The transform receives a `uint8` tensor shaped `(3, height, width)` and should return a model-ready tensor. Pass `true_label` to `sweep` to check against a known class. For a regression test, assert that `result.clean[0].label` matches that class and `result.failures` is empty. Sweeps and breakpoint searches generate variants on demand. Lower `batch_size` if preprocessed inputs strain device memory.

## Finding what breaks a model

**Breaking points** answer the question a fixed grid can't: how small a change is enough? Blindspot moves each setting away from normal in both directions, stops at the first failure, then bisects to the smallest change that causes it. Results are ranked from most to least fragile.

![Breaking points for the sample photo, ranked by fragility](docs/breakpoints.jpg)

```bash
blindspot breakpoints photo.jpg --label "golf ball" --save
```

Give the true class with `--label` if you know it. Without one, Blindspot counts any change from the clean prediction as a failure.

**Sweeps** run an image through a standard grid of 34 settings:

```bash
blindspot sweep photo.jpg --label "golf ball" --save
```

## Test a labeled dataset

Create a CSV file with an `image` column and an ImageNet `label` column:

```csv
image,label
photos/cat.jpg,Egyptian cat
photos/ball.jpg,golf ball
```

Paths are relative to the CSV. In the browser app, choose **Dataset evaluation**, enter the local CSV path and click **Evaluate dataset**. It shows accuracy and new failures by family, a filterable prediction table, and CSV/JSON downloads. The interface supports up to 1,000 images; larger collections can use the command line.

Or run:

```bash
blindspot dataset labels.csv --out results/dataset.json
```

The report includes clean and perturbed accuracy, performance by family and setting, and the new failure rate among initially correct images. Initially misclassified images remain in the overall accuracy denominator. Each prediction is recorded with its image, true label and perturbation values; no training is performed. A checkpoint can be evaluated with `--checkpoint`. The model must use the ImageNet label vocabulary.

## Reproducing failures

```bash
blindspot cases
blindspot replay
```

`replay` regenerates each saved image and runs the recorded model again. It checks the recorded model identity, clean and perturbed top-1 predictions, and saved probabilities (within 0.01). It exits with status 1 if any check fails, so it also works as a regression check.

| A saved case contains | |
|---|---|
| Source image | Lossless PNG, verified against a hash of its pixels |
| Settings | Every perturbation value |
| Model | Architecture, weights, and a checksum of any fine-tuned checkpoint |
| Predictions | Top-5 classes and confidences, clean and perturbed |
| Environment | Python, NumPy, OpenCV, PyTorch, and torchvision versions |

Perturbations use no randomness, so the settings and source image fully determine the perturbed pixels. Blur and shift are measured as fractions of the image size, so a setting means the same thing at any resolution.

## Does fine-tuning fix it?

The obvious idea is to train a model on its own mistakes. This experiment compares that with training on random samples, giving both the same number of examples and scoring everything on held-out images.

| ResNet-18 accuracy | clean | lighting | framing | blur (never trained on) | all perturbed |
|---|---|---|---|---|---|
| Pretrained baseline | 98.7% | 92.2% | 90.8% | 58.8% | 85.7% |
| Fine-tuned on random samples | 96.9% | 90.6% | 90.7% | 61.4% | 85.5% |
| Fine-tuned on mistakes only | 90.4% | 80.8% | 82.0% | 48.1% | 75.5% |

**Training only on mistakes made the model worse.** Compared with the baseline it lost 8.2 points of clean accuracy (95% interval 4.4 to 12.4) and 10.1 points across perturbed images (6.5 to 14.0), including on blur, which it never trained on.

**Random sampling neither helped nor hurt overall.** Its change across perturbed images was -0.2 points (-1.4 to +1.0). The +2.7 points on blur is suggestive, but its interval (-0.4 to +5.5) includes zero.

One likely explanation, not tested here, is that a model's mistakes are a narrow and unusual slice of the data. Training only on them may pull the model away from everything it was already getting right.

### How the experiment works

1. Apply random perturbations to [Imagenette](https://github.com/fastai/imagenette) training images, leaving the blur family out entirely.
2. Find which of those examples the pretrained model gets wrong.
3. Fine-tune the last ResNet block and the head on the same number of examples per strategy, repeated over 3 seeds. BatchNorm statistics stay frozen.
4. Score the baseline and every fine-tuned model on validation images, clean and under all 34 perturbations.

This run used 1,600 perturbed training examples, of which the baseline got 130 wrong, so each model trained on 130 examples. It was scored on 150 held-out images. The full numbers, including all pairwise intervals, are in [docs/experiment](docs/experiment/report.md).

The layers before the trained block give the same output for every model, so those outputs are computed once and reused. This run took about 22 minutes on a laptop CPU.

```bash
blindspot experiment --pool-images 800 --per-image 2 --eval-images 150 \
    --budget 300 --holdout-family blur --out results/experiment
```

### What these results don't show

- This is one model on one ten-class dataset, with a small training budget. The size of the effect could differ elsewhere.
- The intervals capture uncertainty from which held-out images were used. They don't capture uncertainty from the choice of training pool.
- Imagenette comes from ImageNet, so the pretrained model may have seen some of these images. Baseline accuracy may run high; the comparison between models is the useful part.
- Only blur was held out. Other families may transfer differently.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests use small stand-in models, so they run quickly and need no downloads.

## Roadmap

- Train on a mix of mistakes and correctly classified examples
- Hold out each perturbation family in turn
- Search combinations of settings instead of one at a time
- Compare multiple models on the same dataset

## Credits and license

The sample photo of Chelsea the cat is by Stéfan van der Walt, released under CC0 and distributed with [scikit-image](https://scikit-image.org/).

Blindspot is available under the [MIT License](LICENSE).
