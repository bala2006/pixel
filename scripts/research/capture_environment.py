"""Capture environment evidence without credentials, host names or GPU IDs."""
import json,platform,sys,subprocess,importlib.metadata
import torch
def main():
    names=["torch","numpy","transformers","datasets","huggingface-hub","psutil","kaggle"]
    packages={}
    for name in names:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    gpu=[dict(name=torch.cuda.get_device_name(i),capability=torch.cuda.get_device_capability(i),bytes=torch.cuda.get_device_properties(i).total_memory) for i in range(torch.cuda.device_count())]
    driver=None
    if gpu:
        try:driver=subprocess.run(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],check=True,capture_output=True,text=True,timeout=5).stdout.strip().splitlines()
        except (OSError,subprocess.SubprocessError):pass
    print(json.dumps(dict(schema_version=1,python=sys.version,os=platform.system(),release=platform.release(),architecture=platform.machine(),packages=packages,cuda=torch.version.cuda,nccl=torch.cuda.nccl.version() if gpu else None,gpus=gpu,driver=driver),indent=2))
if __name__=="__main__":main()
