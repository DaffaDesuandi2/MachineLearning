"""Restore the team's final XGBoost pipeline without retraining or scoring the test set.
Place this script in ml/src/ and run from the repository root.
Only use trusted team artifacts. No existing model or metadata is overwritten.
"""
from pathlib import Path
import json
import os
import platform
import sys
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
import evaluation as ev
from preprocessing import build_preprocessor


def main():
    art = ev.ARTIFACT_DIR
    target = art / 'mindcare_xgboost_pipeline.joblib'
    meta = json.loads((art / 'metadata.json').read_text(encoding='utf-8'))
    fixtures = json.loads((art / 'sample_inputs.json').read_text(encoding='utf-8'))
    actual_versions = {'python': platform.python_version(), 'scikit-learn': sklearn.__version__,
                       'xgboost': xgboost.__version__, 'pandas': pd.__version__,
                       'numpy': np.__version__, 'joblib': joblib.__version__}
    differences = {k: (meta['versions'][k], v) for k, v in actual_versions.items()
                   if meta['versions'].get(k) != v}
    if differences:
        print('WARNING: original vs local versions:', differences)
        print('Use matching runtime for production handoff; this is a local reconstruction.')
    if target.exists():
        print(f'{target.name} already exists. No overwrite; run contract tests on it.')
        return
    X, y, _, _ = ev.load_train_data()
    if list(X.columns) != meta['columns']:
        raise ValueError('Training feature order does not match original metadata')
    prep = build_preprocessor().fit(X)
    clf = XGBClassifier()
    clf.load_model(str(art / 'mindcare_xgboost_model.json'))
    if list(prep.get_feature_names_out()) != clf.get_booster().feature_names:
        raise ValueError('Encoded feature names/order do not match original booster')
    if list(clf.classes_) != list(range(len(meta['label_names']))):
        raise ValueError('Class order mismatch')
    pipe = Pipeline([('prep', prep), ('clf', clf)])
    samples = fixtures['samples']
    probs = pipe.predict_proba(pd.DataFrame([s['input'] for s in samples])[meta['columns']])
    expected = np.array([[s['expected']['probabilities'][k] for k in meta['label_names']] for s in samples])
    np.testing.assert_allclose(probs, expected, rtol=0, atol=fixtures['tolerance'])
    np.testing.assert_allclose(probs.sum(axis=1), 1, rtol=0, atol=1e-6)
    threshold = meta['decision']['high_risk_threshold']
    pred = ev.apply_threshold(probs, threshold)
    np.testing.assert_array_equal(pred, [s['expected']['risk_index'] for s in samples])
    joblib.dump(pipe, target, compress=3)
    report = {'method': 'original JSON booster + preprocessor fitted on official training rows',
              'train_rows': len(X), 'encoded_features': len(prep.get_feature_names_out()),
              'sample_count': len(samples), 'max_sample_probability_error': float(np.max(np.abs(probs-expected))),
              'sample_tolerance': fixtures['tolerance'], 'versions': actual_versions,
              'original_versions': meta['versions'], 'version_mismatches': differences,
              'test_scoring_performed': False}
    (art / 'restore_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print(f'Saved: {target}')

if __name__ == '__main__':
    main()
