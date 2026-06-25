import urllib.request
import os
import torch

def download_file(url, dest):
    print(f"Downloading {url} to {dest}...")
    urllib.request.urlretrieve(url, dest)
    print("Download completed.")

def check_model(path):
    print(f"Checking model {path}...")
    # Attempt 1: load as JIT (TorchScript)
    try:
        model = torch.jit.load(path, map_location='cpu')
        print("SUCCESS: Loaded as a serialized TorchScript model!")
        print("Model structure:", type(model))
        return "torchscript", model
    except Exception as e:
        print("Failed to load as JIT model:", e)

    # Attempt 2: load as state dict or pickle
    try:
        data = torch.load(path, map_location='cpu')
        print("SUCCESS: Loaded via torch.load!")
        print("Type:", type(data))
        if isinstance(data, dict):
            print("Keys:", list(data.keys())[:10])
            if "state_dict" in data:
                print("Found 'state_dict' key.")
            return "state_dict", data
        else:
            print("Loaded object class:", type(data))
            return "full_model", data
    except Exception as e:
        print("Failed to load via torch.load:", e)
        return "error", None

if __name__ == "__main__":
    os.makedirs("scratch", exist_ok=True)
    # OSNet Market1501 Google Drive download ID
    reid_url = "https://drive.google.com/uc?export=download&id=1vduhq5DpN2q1g4fYEZfPI17MJeh9qyrA"
    reid_path = "scratch/osnet_x1_0_market1501.pt"
    
    if not os.path.exists(reid_path):
        download_file(reid_url, reid_path)
        
    mtype, model = check_model(reid_path)
    print(f"Model type detected: {mtype}")
