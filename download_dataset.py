from huggingface_hub import snapshot_download

#先在终端运行命令：pip install huggingface_hub

# 数据集在 Hugging Face 上的仓库 ID
repo_id = "AnyModal/flickr30k"

# 你希望保存的本地完整路径
local_directory = r"C:\Users\SUN\Desktop\class\datam\OpenProject\data_flickr30k"

print("开始下载数据集，请耐心等待...")

# 调用 snapshot_download 进行完整下载
snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",       # 关键参数：声明下载的是数据集
    local_dir=local_directory, # 指定下载到你的本地路径
    local_dir_use_symlinks=False, # 在 Windows 下禁用符号链接，确保文件真实保存在目标文件夹
    resume_download=True       # 启用断点续传，网络中断后可继续
)

print(f"数据集下载完成！已保存至: {local_directory}")
