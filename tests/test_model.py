import numpy as np
import pytest

from blindspot.model import Classifier
from blindspot.perturb import Perturbation, apply
from blindspot.sweep import sweep


def test_predict_consumes_one_batch_at_a_time(classifier, image):
    classifier.batch_size = 2
    images = [image, image // 2, image // 3, image // 4, image // 5]
    expected = classifier.predict(images)
    batches = []
    classifier.model.register_forward_hook(lambda _, inputs, output: batches.append(len(inputs[0])))

    def stream():
        for i, item in enumerate(images):
            assert len(batches) == i // 2
            yield item

    assert classifier.predict(stream()) == expected
    assert batches == [2, 2, 1]
    assert classifier.probabilities(iter(())).shape == (0, 3)


def test_sweep_preserves_grid_order_and_duplicates(classifier, image):
    classifier.batch_size = 2
    grid = [Perturbation(exposure=1), Perturbation(gamma=2), Perturbation(exposure=1)]
    expected = classifier.predict([image] + [apply(image, p) for p in grid])
    result = sweep(image, classifier, grid)
    assert [r.perturbation for r in result.rows] == grid
    assert [result.clean] + [r.top for r in result.rows] == expected


def test_top_one_preserves_first_label_on_ties(classifier):
    probs = np.array([0.1, 0.45, 0.45])
    assert classifier.rank(probs, 1) == classifier.rank(probs)[:1]


def test_invalid_batch_size_fails_before_inference(classifier):
    with pytest.raises(ValueError, match="batch_size"):
        Classifier(classifier.model, classifier.preprocess, classifier.labels, {}, batch_size=0)
