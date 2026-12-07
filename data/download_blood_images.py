"""Download the public Blood Cell Images archive without committing raw images."""
from pathlib import Path
import hashlib
import requests
import zipfile

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'data'/'blood_images_source.zip'
URL='https://www.kaggle.com/api/v1/datasets/download/paultimothymooney/blood-cells'
EXPECTED='38e9d5fc04e4bfb562dd6f170175e5fb12e8460b5a92cf226b0f96549e280d06'

def main():
    if not DEST.exists():
        with requests.get(URL,stream=True,timeout=180) as r:
            r.raise_for_status()
            with DEST.open('wb') as out:
                for chunk in r.iter_content(1<<20):out.write(chunk)
    digest=hashlib.sha256(DEST.read_bytes()).hexdigest()
    if digest!=EXPECTED:
        raise ValueError(f'Archive hash changed: {digest}; review source version before using it')
    with zipfile.ZipFile(DEST) as z:
        required=['dataset-master/dataset-master/labels.csv',
                  'dataset-master/dataset-master/JPEGImages/BloodImage_00000.jpg']
        if any(name not in z.namelist() for name in required):raise ValueError('Expected original image files missing')
    print(f'Validated {DEST} SHA256 {digest}')

if __name__=='__main__':main()
