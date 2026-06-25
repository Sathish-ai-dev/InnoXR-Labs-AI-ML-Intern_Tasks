import urllib.request

url = "https://raw.githubusercontent.com/KaiyangZhou/deep-person-reid/master/torchreid/models/osnet.py"
dest = "backend/app/reid/osnet_model.py"

print(f"Downloading {url} to {dest}...")
urllib.request.urlretrieve(url, dest)
print("Download completed successfully.")
