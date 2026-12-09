"""Reusable MindCare preprocessing. Fit only inside training/CV pipelines."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from features import (
    FEATURES, BASE_FEATURES, NUMERIC_FEATURES, BASE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES, EXCLUDED_FEATURES, TARGET,
)


def build_preprocessor(feature_set='extended', scale_numeric=False):
    """Return a NEW, unfitted transformer; never share fitted state across folds.

    extended: 16 provisional prototype features; psychological label provenance
    remains unverified. context: 11 conservative comparison features.
    """
    if feature_set == 'extended':
        cols, nums = FEATURES, NUMERIC_FEATURES
    elif feature_set == 'context':
        cols, nums = BASE_FEATURES, BASE_NUMERIC_FEATURES
    else:
        raise ValueError('feature_set must be extended or context')
    assert set(cols) == set(nums + CATEGORICAL_FEATURES)
    assert TARGET not in cols and not set(cols).intersection(EXCLUDED_FEATURES)
    num_steps = [('imp', SimpleImputer(strategy='median'))]
    if scale_numeric:
        num_steps.append(('scale', StandardScaler()))
    return ColumnTransformer([
        ('num', Pipeline(num_steps), nums),
        ('cat', Pipeline([
            ('imp', SimpleImputer(strategy='most_frequent')),
            ('oh', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]), CATEGORICAL_FEATURES),
    ], remainder='drop', verbose_feature_names_out=True)


def build_model_pipeline(classifier, feature_set='extended', scale_numeric=False):
    """Wrap a classifier so preprocessing is fitted anew within each CV fold."""
    return Pipeline([
        ('prep', build_preprocessor(feature_set, scale_numeric)),
        ('clf', classifier),
    ])
