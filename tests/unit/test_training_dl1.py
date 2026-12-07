import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts.training.dl1 import train_dl1


def test_handover_export_and_restore(tmp_path):
    experiment = train_dl1.METHODS["within"][0]
    bundle = SimpleNamespace(metadata=pd.DataFrame({"trial_uid": ["a", "b"]}))
    scores = {name: 1.0 for name in train_dl1.METRIC_NAMES}
    metrics = dict(scores, subject_id="sub-01", fold=0)
    predictions = pd.DataFrame({
        "trial_uid": ["b", "a"], "subject_id": "sub-01", "protocol": experiment.protocol,
        "fold": 0, "y_true": [1, 0], "y_prob": [0.9, 0.1], "y_pred": [1, 0], "threshold": 0.5,
    })
    metrics_dir = tmp_path / "metrics" / "dl1"
    metrics_dir.mkdir(parents=True)
    train_dl1._handover(tmp_path, experiment.label, bundle, [metrics], predictions)

    handover = tmp_path / "handover_standard" / "DL1"
    folds = handover / "ms_cnn_bigru_within_per_fold.csv"
    archive = handover / "ms_cnn_bigru_within_preds.npz"
    assert pd.read_csv(folds)["bal_acc"].tolist() == [1.0]
    assert pd.read_csv(metrics_dir / "handover_predictions_dl1_within.csv")["trial_uid"].tolist() == ["a", "b"]

    # A previous run may have left its handover files in the parent directory.
    for path in (archive, folds):
        path.rename(handover.parent / path.name)
    results = {"fold0": train_dl1.FoldResult(metrics, predictions)}
    train_dl1._restore_handover(tmp_path, experiment, bundle, [{"fold_key": "fold0"}], results)
    assert folds.is_file()
    with np.load(archive) as restored:
        assert restored["trial_uid"].tolist() == ["a", "b"]
        assert restored["y_true"].tolist() == [0, 1]


def test_subject_summary_reads_data_audit(tmp_path, monkeypatch):
    monkeypatch.setattr(train_dl1, "REPO_DIR", tmp_path)
    audit = tmp_path / "reports" / "data_audit"
    audit.mkdir(parents=True)
    (audit / "audit_per_subject.csv").write_text("subject_id,hit_rate_pct\nsub-01,82.5\n")
    directory = tmp_path / "metrics" / "dl1"
    directory.mkdir(parents=True)
    scores = {name: 1.0 for name in train_dl1.METRIC_NAMES}
    report = {"trial_uid_sha256": "abc", "per_subject": {"sub-01": scores}}
    for method in ("within", "loso"):
        name = train_dl1.METHODS[method][0].run_name("full")
        (directory / f"metrics_{name}.json").write_text(json.dumps(report))

    train_dl1._save_subject_summary(tmp_path, tmp_path, "abc")
    summary = pd.read_csv(directory / "handover_per_subject_summary_dl1.csv").set_index("subject_id")
    assert summary.loc["sub-01", "hit_rate_pct"] == 82.5
