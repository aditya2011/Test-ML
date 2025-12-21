from huggingface_hub import HfApi, create_repo
import os

SPACE_ID = "adityasharma2011/tourism-streamlit"
TOKEN = os.environ["HF_TOKEN"]

create_repo(
    repo_id=SPACE_ID,
    repo_type="space",
    space_sdk="streamlit",
    exist_ok=True
)

api = HfApi(token=TOKEN)

files = ["app.py", "requirements.txt", "Dockerfile"]

for file in files:
    api.upload_file(
        path_or_fileobj=file,
        path_in_repo=file,
        repo_id=SPACE_ID,
        repo_type="space"
    )

print("Deployment files pushed successfully!")
