"""Download the four official Fashion-MNIST files (Xiao et al., 2017) into data/fashion/.
Usage: python scripts/download_fmnist.py [target_dir]"""
import os, sys, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rgsinfer.fmnist import URL, FILES

d = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "fashion")
os.makedirs(d, exist_ok=True)
for f in FILES:
    p = os.path.join(d, f)
    if os.path.exists(p):
        print("exists", p); continue
    print("downloading", URL + f)
    urllib.request.urlretrieve(URL + f, p)
print("done:", d)
