from huggingface_hub import HfApi, create_repo
import os

# -----------------------------------------
# CONFIG
# -----------------------------------------
SPACE_ID = "adityasharma2011/tourism-streamlit"
HF_TOKEN = os.environ["HF_TOKEN"]

api = HfApi(token=HF_TOKEN)

# -----------------------------------------
# CREATE SPACE (DOCKER-BASED)
# -----------------------------------------
create_repo(
    repo_id=SPACE_ID,
    repo_type="space",
    space_sdk="docker",
    exist_ok=True,
    token=HF_TOKEN
)

# -----------------------------------------
# FILES TO UPLOAD
# -----------------------------------------
files = [
    "tourism_project/deployment/app.py",
    "tourism_project/deployment/requirements.txt",
    "tourism_project/deployment/Dockerfile"
]

# -----------------------------------------
# UPLOAD FILES
# -----------------------------------------
for file in files:
    api.upload_file(
        path_or_fileobj=file,
        path_in_repo=file.split("/")[-1],
        repo_id=SPACE_ID,
        repo_type="space"
    )

print("Streamlit Docker Space deployed successfully!")
