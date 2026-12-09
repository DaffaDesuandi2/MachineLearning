"""MindCare: immutable holdout and reusable stratified CV folds (prototype)."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold
from features import FEATURES, ID_COLUMN, LABEL_MAP, RANDOM_STATE, TARGET

N_SPLITS = 5


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def load_training_data(data_path, split_path):
    """Return raw X, encoded y, ordered train IDs and verified split manifest.

    Test IDs are checked for membership only. No test labels/features are returned.
    """
    data_path, split_path = Path(data_path), Path(split_path)
    if not split_path.is_file():
        raise FileNotFoundError('Jalankan 01_eda.ipynb untuk membuat split_manifest.json.')
    split = json.loads(split_path.read_text(encoding='utf-8'))
    _require(hashlib.sha256(data_path.read_bytes()).hexdigest() == split['dataset_sha256'],
             'CSV berbeda dari split manifest. Jangan buat ulang split tanpa persetujuan tim.')
    _require(split['target'] == TARGET and split['label_map'] == LABEL_MAP
             and split['random_state'] == RANDOM_STATE, 'Kontrak target/seed berubah.')
    tr, te = split['train_ids'], split['test_ids']
    ids = pd.read_csv(data_path, usecols=[ID_COLUMN])[ID_COLUMN]
    _require(ids.notna().all() and ids.is_unique, 'ID CSV tidak unik atau kosong.')
    _require(len(tr) == len(set(tr)) and len(te) == len(set(te)), 'ID ganda dalam split.')
    _require(not set(tr).intersection(te), 'Train dan test overlap.')
    _require(set(tr).union(te) == set(ids), 'Split tidak mencakup seluruh ID CSV.')
    _require(len(te) == int(np.ceil(0.2 * len(ids))), 'Ukuran test bukan 20%.')
    # Read in chunks, retain only train rows. Never inspect test features or targets.
    train_parts = []
    tr_set = set(tr)
    for chunk in pd.read_csv(data_path, usecols=[ID_COLUMN, TARGET] + FEATURES, chunksize=2000):
        train_parts.append(chunk.loc[chunk[ID_COLUMN].isin(tr_set)])
    train = pd.concat(train_parts, ignore_index=True).set_index(ID_COLUMN).loc[tr]
    X = train[FEATURES].copy()
    y = train[TARGET].map(LABEL_MAP)
    _require(y.notna().all() and set(y) == set(LABEL_MAP.values()), 'Label training tidak valid.')
    return X, y.astype(int), list(tr), split


def _validate_cv(cv, train_ids, y, split):
    _require(cv['split_sha256'] == _fingerprint(split), 'CV manifest tidak cocok dengan split awal.')
    _require(cv['n_splits'] == N_SPLITS and cv['random_state'] == RANDOM_STATE
             and cv['shuffle'] is True and cv['method'] == 'StratifiedKFold', 'Konfigurasi CV berubah.')
    _require(list(y.index) == list(train_ids), 'Urutan/index training tidak sesuai manifest.')
    _require(len(cv['validation_ids']) == N_SPLITS, 'Jumlah fold salah.')
    positions = {v: i for i, v in enumerate(train_ids)}
    all_val = []
    folds = []
    counts = []
    for val_ids in cv['validation_ids']:
        _require(len(val_ids) == len(set(val_ids)) and set(val_ids) <= set(positions),
                 'Validation ID ganda atau di luar training set.')
        val_idx = np.array(sorted(positions[v] for v in val_ids), dtype=int)
        train_idx = np.setdiff1d(np.arange(len(train_ids)), val_idx)
        _require(len(val_idx) > 0 and len(train_idx) > 0, 'Fold kosong.')
        _require(set(y.iloc[val_idx]) == set(LABEL_MAP.values()) and
                 set(y.iloc[train_idx]) == set(LABEL_MAP.values()), 'Kelas hilang pada fold.')
        all_val.extend(val_ids)
        counts.append(y.iloc[val_idx].value_counts().reindex(list(LABEL_MAP.values()), fill_value=0).to_numpy())
        folds.append((train_idx, val_idx))
    _require(len(all_val) == len(train_ids) and set(all_val) == set(train_ids),
             'Setiap training ID harus menjadi validation tepat sekali.')
    _require(max(map(len, cv['validation_ids'])) - min(map(len, cv['validation_ids'])) <= 1,
             'Ukuran fold tidak seimbang.')
    _require(np.all(np.ptp(np.array(counts), axis=0) <= 1), 'Distribusi kelas fold tidak stratified.')
    return folds


def load_cv_folds(cv_path, train_ids, y, split):
    """Load fixed positional indices for sklearn. Call with manifest-ordered X/y."""
    cv_path = Path(cv_path)
    if not cv_path.is_file():
        raise FileNotFoundError('Jalankan 04_splitting_validation.ipynb dahulu.')
    return _validate_cv(json.loads(cv_path.read_text(encoding='utf-8')), train_ids, y, split)


def create_or_load_cv(cv_path, train_ids, y, split):
    """Create CV manifest only once; reject inconsistencies rather than overwrite."""
    cv_path = Path(cv_path)
    if cv_path.exists():
        return load_cv_folds(cv_path, train_ids, y, split), False
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    cv = {'split_sha256': _fingerprint(split), 'method': 'StratifiedKFold',
          'n_splits': N_SPLITS, 'shuffle': True, 'random_state': RANDOM_STATE,
          'sklearn_version_created': sklearn.__version__,
          'validation_ids': [[train_ids[i] for i in val] for _, val in splitter.split(np.zeros(len(y)), y)]}
    folds = _validate_cv(cv, train_ids, y, split)
    cv_path.parent.mkdir(parents=True, exist_ok=True)
    with cv_path.open('x', encoding='utf-8') as f:
        json.dump(cv, f, ensure_ascii=False, indent=2)
    return folds, True
