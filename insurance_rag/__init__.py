"""Local evidence preparation and document retrieval."""

import hashlib as _hashlib
from pathlib import Path as _Path

LOADED_SOURCE_SHA256 = _hashlib.sha256(_Path(__file__).read_bytes()).hexdigest()
