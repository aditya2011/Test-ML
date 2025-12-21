# tourism_project/data/data_preparation.py

import pandas as pd
from sklearn.model_selection import train_test_split
from huggingface_hub import HfApi
import os

HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("HF_TOKEN not found")

DATASET_REPO = "adityasharma2011/tourism-dataset"

# Load dataset from HF
df = pd.read_csv(
    f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main/tourism.csv"
)

# Drop unnecessary columns
df.drop(columns=["CustomerID"], inplace=True)

# Handle missing values
df.fillna(method="ffill", inplace=True)

# Train-test split
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["ProdTaken"]
)

# Save locally
os.makedirs("tourism_project/data/processed", exist_ok=True)
train_path = "tourism_project/data/processed/train.csv"
test_path = "tourism_project/data/processed/test.csv"

train_df.to_csv(train_path, index=False)
test_df.to_csv(test_path, index=False)

# Upload back to HF
api = HfApi(token=HF_TOKEN)

api.upload_file(
    path_or_fileobj=train_path,
    path_in_repo="train.csv",
    repo_id=DATASET_REPO,
    repo_type="dataset"
)

api.upload_file(
    path_or_fileobj=test_path,
    path_in_repo="test.csv",
    repo_id=DATASET_REPO,
    repo_type="dataset"
)

print("✅ Data preparation completed and uploaded to Hugging Face")
