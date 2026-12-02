"""Download the published model weights, verifying every file before replacing it."""

from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

TINY = "https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M/resolve/a2a8c6eaa2549ad66eb7c31b85022bf58273a26c/"
YOLO = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
PARSER = "https://huggingface.co/mattmdjaga/segformer_b2_clothes/resolve/584abc1e1d260e23c0fc627c5217a09b2b461046/"
FASHION = "https://huggingface.co/patrickjohncyh/fashion-clip/resolve/7e3ba62ce16b379a1ab479346b66f192e76f51b7/"
POSTURE = "https://huggingface.co/google/siglip2-base-patch16-224/resolve/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2/"
FILES = [
    ("siglip2-posture/config.json", POSTURE + "config.json",
     "fe8b5fe6d5734360678fd71c11c21e1ea3364bd8598d34295d9206335973ffd7"),
    ("siglip2-posture/preprocessor_config.json", POSTURE + "preprocessor_config.json",
     "9b36b57ebaf20f09bf4c22100ccc21877ea6bfe5aead0c00c59f8af8ccefacfc"),
    ("siglip2-posture/tokenizer.json", POSTURE + "tokenizer.json",
     "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322"),
    ("siglip2-posture/tokenizer_config.json", POSTURE + "tokenizer_config.json",
     "14afe629fe4959b9e0d51e1852b8d9f7ad074f90a1a7125a4fcdd17f06e78fc8"),
    ("siglip2-posture/special_tokens_map.json", POSTURE + "special_tokens_map.json",
     "baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351"),
    ("siglip2-posture/model.safetensors", POSTURE + "model.safetensors",
     "612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b"),
    ("fashion-clip/config.json", FASHION + "config.json",
     "79595b5c6be8867e3ba42c34b1e6b9a0f957e549c1e7f43b5c6945f4f6f59471"),
    ("fashion-clip/preprocessor_config.json", FASHION + "preprocessor_config.json",
     "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd"),
    ("fashion-clip/tokenizer.json", FASHION + "tokenizer.json",
     "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842"),
    ("fashion-clip/model.safetensors", FASHION + "model.safetensors",
     "4977e3a54929eccf065ce449aeaf296f0e5cb6b28e8798c3c97d67cb2f6dafc9"),
    ("clothes-segformer/config.json", PARSER + "config.json",
     "4b5127ca00fe61187b6cc6c232c9e19326ed228683f8f5c221790be9cc196a6e"),
    ("clothes-segformer/preprocessor_config.json", PARSER + "preprocessor_config.json",
     "a608e3a47dcfba8dc052a766babb4b6c963285ab4f176bc6c1eb2b257fd3ad93"),
    ("clothes-segformer/model.safetensors", PARSER + "model.safetensors",
     "8f86fd90c567afd4370b3cc3a7e81ed767a632b2832a738331af660acc0c4c68"),
    (
        "yolo26m-pose.pt",
        YOLO + "yolo26m-pose.pt",
        "2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4",
    ),
    (
        "yolo26s-pose.pt",
        YOLO + "yolo26s-pose.pt",
        "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646",
    ),
    (
        "tinyclip/model.safetensors",
        TINY + "model.safetensors",
        "9339ee3d736344d0ddcaa6c03edc9f89688f08caaea5401220885233da726fcc",
    ),
    (
        "tinyclip/config.json",
        TINY + "config.json",
        "c586d856dbd5589b67525db9e791ee0917402405672c7773aead373efb7d7bca",
    ),
    (
        "tinyclip/preprocessor_config.json",
        TINY + "preprocessor_config.json",
        "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
    ),
    (
        "tinyclip/tokenizer.json",
        TINY + "tokenizer.json",
        "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
    ),
]


def checksum(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def main():
    for name, url, expected in FILES:
        path = Path("models") / name
        if path.is_file() and checksum(path) == expected:
            print(f"Verified {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as f:
            temp = Path(f.name)
        try:
            with urlopen(url, timeout=90) as source, temp.open("wb") as target:
                copyfileobj(source, target)
            if checksum(temp) != expected:
                raise ValueError(f"SHA-256 mismatch: {name}")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
