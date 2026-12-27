import numpy as np
import pytest
from blindspot.dataset import read_manifest, evaluate_dataset, summarize
from blindspot.model import Prediction
from blindspot.perturb import Perturbation


class BrightnessClassifier:
    identity = {"arch": "test"}

    def resolve_label(self, label):
        if label not in ("dark", "bright"):
            raise ValueError("Unknown label")
        return label

    def predict(self, images, k=1):
        return [[Prediction(int(image.mean() >= 128),
                            "bright" if image.mean() >= 128 else "dark", 1.0)]
                for image in images]


def test_dataset_metrics(tmp_path, monkeypatch):
    for name in ("a.png", "b.png"):
        (tmp_path / name).touch()
    manifest = tmp_path / "data.csv"
    manifest.write_text("image,label\na.png,dark\nb.png,dark\n")
    examples = read_manifest(manifest)
    monkeypatch.setattr("blindspot.dataset.read_image",
                        lambda p: np.full((8, 8, 3), 80 if p.name == "a.png" else 160,
                                          dtype=np.uint8))
    report = evaluate_dataset(examples, BrightnessClassifier(),
                              [Perturbation(exposure=1), Perturbation(exposure=-1)])
    assert report["clean_accuracy"] == .5
    assert report["overall"]["tests"] == 4
    assert report["overall"]["accuracy"] == .5
    assert report["overall"]["new_failures"] == 1
    assert report["overall"]["failure_rate_on_clean_correct"] == .5
    assert report["overall"]["recoveries"] == 1
    assert report["families"]["lighting"]["tests"] == 4
    assert report["settings"]["exposure=1"]["accuracy"] == 0
    assert "Clean accuracy: 50.0%" in summarize(report)


@pytest.mark.parametrize("content", ["bad,label\na.png,dark\n", "image,label\n",
    "image,label\na.png,\n", "image,label\na.png,dark\na.png,bright\n",
    "image,label\nmissing.png,dark\n"])
def test_invalid_manifest(tmp_path, content):
    (tmp_path / "a.png").touch()
    manifest = tmp_path / "data.csv"
    manifest.write_text(content)
    with pytest.raises(ValueError):
        read_manifest(manifest)



def test_progress_and_csv(tmp_path, monkeypatch):
    import csv
    import io
    from blindspot.dataset import Example, predictions_csv

    monkeypatch.setattr("blindspot.dataset.read_image",
                        lambda p: np.full((8, 8, 3), 80, dtype=np.uint8))
    progress = []
    report = evaluate_dataset(
        [Example("=unsafe.png", tmp_path / "a.png", "dark")], BrightnessClassifier(),
        [Perturbation(exposure=1), Perturbation(exposure=-1)],
        progress=lambda done, total: progress.append((done, total)),
    )
    assert progress == [(1, 1)]
    rows = list(csv.DictReader(io.StringIO(predictions_csv(report, failures_only=True))))
    assert len(rows) == 1
    assert rows[0]["image"] == "'=unsafe.png"
    assert rows[0]["correct"] == "False"


def test_dataset_app(tmp_path, monkeypatch):
    import cv2
    from pathlib import Path
    import blindspot
    from blindspot.model import Classifier
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    classifier = BrightnessClassifier()
    classifier.labels = ["dark", "bright"]
    monkeypatch.setattr(Classifier, "pretrained", classmethod(lambda cls, *args: classifier))
    monkeypatch.setenv("BLINDSPOT_CASES", str(tmp_path / "cases"))
    assert cv2.imwrite(str(tmp_path / "a.png"), np.full((8, 8, 3), 80, dtype=np.uint8))
    manifest = tmp_path / "data.csv"
    manifest.write_text("image,label\na.png,dark\n")
    st.cache_resource.clear()
    app = AppTest.from_file(str(Path(blindspot.__file__).with_name("app.py")))
    app.run()
    assert not app.exception
    app.radio[0].set_value("Dataset evaluation").run()
    assert not app.exception
    app.text_input(key="dataset_path").set_value(str(manifest)).run()
    app.button[0].click().run(timeout=30)
    assert not app.exception
    assert not app.error, [error.value for error in app.error]
    assert app.metric[0].value == "100.0%"
    st.cache_resource.clear()
