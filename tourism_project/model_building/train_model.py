import pandas as pd
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from huggingface_hub import hf_hub_download, HfApi

# -----------------------------
# Config
# -----------------------------
HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("HF_TOKEN not found")

DATASET_REPO = "adityasharma2011/tourism-dataset"
MODEL_REPO = "adityasharma2011/tourism-model"

# -----------------------------
# Load train & test data from HF
# -----------------------------
train_path = hf_hub_download(
    repo_id=DATASET_REPO,
    filename="train.csv",
    repo_type="dataset"
)

test_path = hf_hub_download(
    repo_id=DATASET_REPO,
    filename="test.csv",
    repo_type="dataset"
)

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_train = train_df.drop("ProdTaken", axis=1)
y_train = train_df["ProdTaken"]

X_test = test_df.drop("ProdTaken", axis=1)
y_test = test_df["ProdTaken"]

# -----------------------------
# Train model
# -----------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# Evaluate
# -----------------------------
preds = model.predict(X_test)
f1 = f1_score(y_test, preds)

print(f"✅ F1 Score: {f1}")

# -----------------------------
# Save & upload model
# -----------------------------
os.makedirs("artifacts", exist_ok=True)
model_path = "artifacts/model.pkl"

joblib.dump(model, model_path)

api = HfApi(token=HF_TOKEN)

api.upload_file(
    path_or_fileobj=model_path,
    path_in_repo="model.pkl",
    repo_id=MODEL_REPO,
    repo_type="model"
)

print("✅ Model trained and uploaded to Hugging Face")
