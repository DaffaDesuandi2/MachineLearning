# MindCare project rules

- Always use RANDOM_STATE = 42 from ml/src/config.py.
- Never modify files in ml/data/raw/.
- The test set (stratified 80/20 split) is locked after creation and is used exactly once at the end for final scores. Never use it for model or parameter selection.
- All preprocessing (imputer, scaler, encoder) lives inside a scikit-learn Pipeline, fit on train only.
- Primary metric is macro-F1; also track recall for the "Berat / Kritis" class.
- Notebooks are for exploration; reusable code goes in ml/src/.
- Follow the plan in docs/ stage by stage and do not skip ahead.
- This is a screening tool, not a diagnosis tool; keep wording consistent.
