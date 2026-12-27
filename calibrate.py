"""Day 7: calibrate XGBoost probabilities with isotonic regression.

Usage: python calibrate.py   (run after train.py)
Fits on the validation set only, then adds the calibrator to models.joblib.
"""
import joblib
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from train import load

m = joblib.load("models.joblib")
X_va, y_va = load("valid")
raw = m["xgb"].predict_proba(X_va)[:, 1]
m["calibrator"] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, y_va)
joblib.dump(m, "models.joblib")
print(f"Validation Brier: raw {brier_score_loss(y_va, raw):.3f} -> calibrated "
      f"{brier_score_loss(y_va, m['calibrator'].predict(raw)):.3f}")
print("Saved the calibrator into models.joblib.")
