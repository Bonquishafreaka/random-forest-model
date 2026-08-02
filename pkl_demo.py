"""
What is a .pkl file? A hands-on demo.

A pickle (.pkl) is just a Python object saved to disk as bytes so it
survives after the program ends. This script:

  1. Pickles a plain Python object (a dict) so you see it's not ML-specific.
  2. Trains a small random forest, pickles it, then loads it back and
     inspects it — proving the loaded model is the same trained model.

Run:  python pkl_demo.py
"""

import pickle
import joblib
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor


# ---------------------------------------------------------------------------
# PART 1 — A pickle is not an ML thing. You can pickle ANY Python object.
# ---------------------------------------------------------------------------
print("=" * 60)
print("PART 1: Pickling a plain dictionary")
print("=" * 60)

my_data = {"name": "Mike", "trees": 300, "scores": [0.44, 0.46, 0.45]}
print("Original object in memory:", my_data)

# Save it to disk (pickle.dump writes bytes to a file opened in 'wb' mode)
with open("example.pkl", "wb") as f:
    pickle.dump(my_data, f)
print("-> saved to example.pkl")

# Load it back — this is a brand-new object read from the file
with open("example.pkl", "rb") as f:
    loaded = pickle.load(f)
print("Loaded back from disk:     ", loaded)
print("Same contents?             ", loaded == my_data)


# ---------------------------------------------------------------------------
# PART 2 — Pickle a trained model, load it, and inspect it.
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("PART 2: Pickling a trained random forest")
print("=" * 60)

X, y = load_diabetes(return_X_y=True)

# Train a small forest (30 trees so it's quick)
model = RandomForestRegressor(n_estimators=30, random_state=42)
model.fit(X, y)
print("Trained a forest with", model.n_estimators, "trees.")

# Save it. joblib is preferred over raw pickle for scikit-learn models
# (it handles the big internal numpy arrays more efficiently), but it
# produces the same kind of .pkl file.
joblib.dump(model, "forest.pkl")
print("-> saved to forest.pkl")

# --- Now pretend this is a fresh session. Load and inspect the model. ---
loaded_model = joblib.load("forest.pkl")
print("\nInspecting the loaded model:")
print("  type            :", type(loaded_model).__name__)
print("  number of trees :", loaded_model.n_estimators)
print("  max_features    :", loaded_model.max_features)
print("  n_features_in_  :", loaded_model.n_features_in_)

# Prove it still works: make a prediction on the first patient
prediction = loaded_model.predict(X[:1])
print("  prediction for first patient:", round(float(prediction[0]), 1))

print("\nBoth files are now on disk: example.pkl and forest.pkl")