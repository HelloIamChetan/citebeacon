"""Download pinned public ColModernVBERT assets only. No credentials or user files."""
from hashlib import sha256
import json
import shutil
from pathlib import Path
import urllib.request

MODELS = {
    "colmodernvbert-base": "17604b47f51828a5e904557094552bf23fdd9fca",
    "colmodernvbert": "4c604428a6e1a7e33d0fb34837f0cdecbc22026e",
}


def install(root):
    for name, revision in MODELS.items():
        repo = "ModernVBERT/"+name
        info = "https://huggingface.co/api/models/"+repo+"/revision/"+revision+"?blobs=true"
        with urllib.request.urlopen(info, timeout=40) as response:
            meta = json.load(response)
        if meta["sha"] != revision:
            raise ValueError("Unexpected revision")
        for f in meta["siblings"]:
            path = Path(f["rfilename"])
            if path.suffix not in {".safetensors", ".json", ".jinja"}:
                continue
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Invalid model path")
            dest = root/name/path
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not dest.exists():
                src = "https://huggingface.co/"+repo+"/resolve/"+revision+"/"+str(path)
                print("Fetching", name, path, flush=True)
                with urllib.request.urlopen(src, timeout=90) as response, dest.open("xb") as out:
                    while chunk := response.read(1024*1024):
                        out.write(chunk)
            if dest.stat().st_size != f["size"]:
                raise ValueError("Incomplete download: "+str(path))
            if "lfs" in f:
                h = sha256()
                with dest.open("rb") as inp:
                    while chunk := inp.read(1024*1024):
                        h.update(chunk)
                if h.hexdigest() != f["lfs"]["sha256"]:
                    raise ValueError("Model hash mismatch")
        print("Verified", name, revision, flush=True)


if __name__ == "__main__":
    root = Path("outputs/pdf-reader/vision/models").resolve()
    install(root)
    # PEFT resolves the adapter's upstream model name separately, even offline.
    local = root / "offline"
    shutil.copytree(root / "colmodernvbert", local, dirs_exist_ok=True)
    config = local / "adapter_config.json"
    adapter = json.loads(config.read_text())
    adapter["base_model_name_or_path"] = str(root / "colmodernvbert-base")
    config.write_text(json.dumps(adapter))
