"""
train_semantic_model.py — Step 3: unified CPU-only semantic classifier.

Architecture
------------
Text  →  BAAI/bge-small-en-v1.5 embedding (ONNX, CPU, via fastembed)
      →  LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced")
      →  6-way probability distribution

Output: semantic_notice_clf.pkl  (classifier + metadata)
The embedding model itself is cached by fastembed in ./fastembed_cache
(gitignored) and loaded as a singleton by the FastAPI server.
"""
import os
import pickle
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from fastembed import TextEmbedding
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
DATA_FILE   = os.path.join(BASE_DIR, "dataset_clean.csv")
MODEL_DIR   = os.environ.get(
    "MODEL_DIR",
    os.path.join(REPO_ROOT, "backend", "app", "ml_artifacts"),
)
MODEL_OUT   = os.path.join(MODEL_DIR, "semantic_notice_clf.pkl")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# Must match the prefix used in backend/app/services/classifier.py at inference
# so training and inference see identical input distributions.
_BGE_PREFIX = "Represent this sentence for searching relevant passages: "

# Truncate to the same limit used at inference in classifier.py._embed()
# so the model is never trained on text it won't see at runtime.
_EMBED_MAX_CHARS = 1_200

# fastembed model cache INSIDE the project so .gitignore can exclude it
CACHE_DIR  = os.path.join(BASE_DIR, "fastembed_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def _prepare_text(text: str) -> str:
    """Truncate at word boundary then prepend BGE query prefix — mirrors inference."""
    t = str(text)
    if len(t) > _EMBED_MAX_CHARS:
        cut = t[:_EMBED_MAX_CHARS].rfind(" ")
        t = t[:cut if cut > 0 else _EMBED_MAX_CHARS]
    return _BGE_PREFIX + t


# ── 1. Load clean dataset ──────────────────────────────────────────────────
print("Loading dataset…")
df = pd.read_csv(DATA_FILE)
print(f"  rows: {len(df)}")

# ── 2. Embed all texts (CPU, ONNX) ─────────────────────────────────────────
print(f"Loading embedding model: {EMBED_MODEL} (first run downloads ~130 MB)…")
t0 = time.time()
embedder = TextEmbedding(model_name=EMBED_MODEL, cache_dir=CACHE_DIR)
print(f"  embedding model ready in {time.time()-t0:.1f}s")

texts = [_prepare_text(t) for t in df["text"].tolist()]
print(f"Embedding {len(texts)} texts (with BGE prefix + 1200-char truncation)…")
t0 = time.time()
X = np.array(list(embedder.embed(texts, batch_size=32)))
y = df["label"].to_numpy()
print(f"  embedded in {time.time()-t0:.1f}s  →  X: {X.shape}")

# ── 3. Stratified 80/20 split ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"  train: {len(X_train)}   test: {len(X_test)}")

# ── 4. Tune C with 5-fold cross-validation, then train best ───────────────
print("Tuning C with 5-fold cross-validation…")
t0 = time.time()
param_grid = {"C": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
gs = GridSearchCV(
    LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs"),
    param_grid, cv=cv, scoring="accuracy", n_jobs=-1, verbose=0,
)
gs.fit(X_train, y_train)
best_C = gs.best_params_["C"]
print(f"  Best C={best_C}  CV accuracy={gs.best_score_*100:.2f}%  ({time.time()-t0:.1f}s)")

print(f"Training final LogisticRegression with C={best_C}…")
clf = LogisticRegression(max_iter=1000, C=best_C, class_weight="balanced", solver="lbfgs")
clf.fit(X_train, y_train)

# ── 5. Holdout evaluation ──────────────────────────────────────────────────
print("\n--- Classification Report (holdout test set) ---")
pred = clf.predict(X_test)
print(classification_report(y_test, pred, digits=4))

print("--- Confusion Matrix ---")
labels = sorted(set(y))
cm = confusion_matrix(y_test, pred, labels=labels)
print("              " + "  ".join(f"{l[:8]:>8}" for l in labels))
for i, row in enumerate(cm):
    print(f"{labels[i][:12]:<13}" + "  ".join(f"{v:>8}" for v in row))

# ── 6. Save classifier + metadata ──────────────────────────────────────────
artifact = {
    "classifier":       clf,
    "embed_model":      EMBED_MODEL,
    "classes":          list(clf.classes_),
    "trained_at":       datetime.now(timezone.utc).isoformat(),
    "n_train":          len(X_train),
    "n_test":           len(X_test),
    "holdout_accuracy": float((pred == y_test).mean()),
    "best_C":           best_C,
    "data_source":      "dataset_clean.csv",
    "bge_prefix":       True,    # training used the BGE query prefix
    "max_chars":        _EMBED_MAX_CHARS,
}
with open(MODEL_OUT, "wb") as f:
    pickle.dump(artifact, f)

size_kb = os.path.getsize(MODEL_OUT) / 1024
print(f"\n✅ Saved {MODEL_OUT}  ({size_kb:.1f} KB)")
print(f"   holdout accuracy: {(pred == y_test).mean()*100:.2f}%")
print(f"   best C          : {best_C}")
print(f"   BGE prefix      : enabled")
print(f"   text truncation : {_EMBED_MAX_CHARS} chars")
