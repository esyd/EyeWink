import platform, sys, hashlib, pathlib
import importlib

PKGS = ["mediapipe","opencv_python","numpy","pandas","matplotlib","scipy","openpyxl"]

def pkg_ver(name):
    try:
        m = importlib.import_module(name)
        return getattr(m, "__version__", "n/a")
    except Exception:
        return "not installed"

def sha256(path):
    p = pathlib.Path(path)
    if not p.exists():
        return "missing"
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

print("python:", sys.version.replace("\n"," "))
print("platform:", platform.platform())
print("model_sha256(face_landmarker.task):", sha256("face_landmarker.task"))
for n in PKGS:
    print(f"{n}: {pkg_ver(n)}")