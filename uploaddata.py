import os
os.environ["HF_ENDPOINT"] = 'https://hf-mirror.com'
from huggingface_hub import HfApi

api = HfApi()

# 配置你的上传信息
repo_id = "MlSAKA/FORGE"  # 例如 "Qingchuan/my-awesome-model"
local_folder_path = "/data/qingczhang/molecule/SME/sme_data/useful_data"  # 本地存放模型文件的文件夹路径

try:
    print(f"正在尝试在远程创建仓库: {repo_id}...")
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        exist_ok=True,  # 如果仓库已存在，不报错，直接跳过
        private=True,   # 可选：如果你想先作为私有仓库上传，设为 True
    )
    print("远程仓库已就绪。")
except:
    print(f"创建仓库时遇到问题（可能由于权限或网络）: {e}")

# 3. 执行大文件断点续传
try:
    print("开始上传模型文件...")
    api.upload_folder(
        folder_path=local_folder_path,
        repo_id=repo_id,
        repo_type="dataset",
    )
    print(f"🎉 上传成功！模型已托管至: https://huggingface.co/{repo_id}")
except Exception as e:
    print(f"上传过程中发生错误: {e}")