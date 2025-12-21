from huggingface_hub import HfApi, create_repo
import os

HF_TOKEN = os.environ.get("HF_TOKEN")

if not HF_TOKEN:
    raise ValueError("HF_TOKEN not found in environment variables")

REPO_ID = "adityasharma2011/tourism-dataset"

api = HfApi(token=HF_TOKEN)

# Create dataset repo
create_repo(
    repo_id=REPO_ID,
    repo_type="dataset",
    token=HF_TOKEN,
    exist_ok=True
)

# Upload dataset
api.upload_file(
    path_or_fileobj="tourism_project/data/tourism.csv",
    path_in_repo="tourism.csv",
    repo_id=REPO_ID,
    repo_type="dataset"
)

print("✅ Dataset uploaded successfully to Hugging Face!")
