import os
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download, HfApi, create_repo

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report

# ---------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------
HF_TOKEN = os.environ.get("HF_TOKEN")
DATASET_REPO = "adityasharma2011/tourism-dataset"
MODEL_REPO = "adityasharma2011/tourism-model"

MODEL_PATH = "tourism_project/model_building/model.pkl"

os.makedirs("tourism_project/model_building", exist_ok=True)

# ---------------------------------------------------
# LOAD TRAIN & TEST DATA FROM HUGGING FACE
# ---------------------------------------------------
print("📥 Downloading datasets from Hugging Face...")

train_file = hf_hub_download(
    repo_id=DATASET_REPO,
    filename="train.csv",
    repo_type="dataset",
    token=HF_TOKEN
)

test_file = hf_hub_download(
    repo_id=DATASET_REPO,
    filename="test.csv",
    repo_type="dataset",
    token=HF_TOKEN
)

train_df = pd.read_csv(train_file)
test_df = pd.read_csv(test_file)

print("✅ Data loaded successfully")

# ---------------------------------------------------
# SPLIT FEATURES & TARGET
# ---------------------------------------------------
TARGET = "ProdTaken"

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

# ---------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------
categorical_cols = X_train.select_dtypes(include=["object"]).columns
numerical_cols = X_train.select_dtypes(exclude=["object"]).columns

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numerical_cols)
    ]
)

# ---------------------------------------------------
# MODEL DEFINITION
# ---------------------------------------------------
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    ))
])

# ---------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------
print("🚀 Training model...")
model.fit(X_train, y_train)

# ---------------------------------------------------
# EVALUATION
# ---------------------------------------------------
y_pred = model.predict(X_test)

f1 = f1_score(y_test, y_pred)
print("\n📊 Model Performance")
print("F1 Score:", f1)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ---------------------------------------------------
# SAVE MODEL LOCALLY
# ---------------------------------------------------
joblib.dump(model, MODEL_PATH)
print(f"💾 Model saved at {MODEL_PATH}")

# ---------------------------------------------------
# REGISTER MODEL ON HUGGING FACE MODEL HUB
# ---------------------------------------------------
print("☁️ Uploading model to Hugging Face Model Hub...")

api = HfApi(token=HF_TOKEN)

create_repo(
    repo_id=MODEL_REPO,
    repo_type="model",
    exist_ok=True,
    token=HF_TOKEN
)

api.upload_file(
    path_or_fileobj=MODEL_PATH,
    path_in_repo="model.pkl",
    repo_id=MODEL_REPO,
    repo_type="model"
)

print("✅ Model successfully uploaded to Hugging Face!")
