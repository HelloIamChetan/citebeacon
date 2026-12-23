"""Standalone offline embedding worker. Receives only a question and masked RGB."""
import base64
import sys

from PIL import Image
from sentence_transformers import MultiVectorEncoder


def emit(matrix):
    data = matrix.detach().cpu().float().numpy().astype("<f4").tobytes()
    print(base64.b64encode(data).decode("ascii"), flush=True)


def main():
    model = MultiVectorEncoder("models/offline", device="cpu", local_files_only=True,
                               trust_remote_code=False)
    stream = sys.stdin.buffer
    question = base64.b64decode(stream.readline()).decode()
    emit(model.encode_query([question], show_progress_bar=False)[0])
    for line in stream:
        w, h = map(int, line.split())
        image = Image.frombytes("RGB", (w, h), stream.read(3*w*h))
        try:
            emit(model.encode_document([image], show_progress_bar=False)[0])
        except (ValueError, RuntimeError):
            print("skip", flush=True)


if __name__ == "__main__":
    main()
