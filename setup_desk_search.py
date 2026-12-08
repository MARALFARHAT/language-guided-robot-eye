"""Install or verify the pinned Grounding DINO files for offline desk search."""

import argparse
import hashlib
from pathlib import Path

from desk_grounded import model_directory


MODEL = "IDEA-Research/grounding-dino-tiny"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
ONNX_MODEL = "onnx-community/grounding-dino-tiny-ONNX"
ONNX_REVISION = "ff690b0a8050566c290287545bd059350f3e9096"
ONNX_FILES = {"onnx/model_uint8.onnx": "70bf2d3310d1ae73769c96a71e00cbf2861eb33a1f4d97d84a108a7bf02c03c9"}
FILES = {
    "added_tokens.json": "909e96cb32d92ce728a01bc99850cbba26196d74115c17ebeb019275412588f2",
    "config.json": "eec82c5ab66e16df12a9a212e68ac011779927c2536cf9078658e35d85f0c67a",
    "model.safetensors": "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3",
    "preprocessor_config.json": "8454179ba95e2ad22947835aad7b45862a601fc0055ab88bf1ee70892d3aea60",
    "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "d40ab645b68211910b9170d22433d43186a6ec8ee6fd10ba170524b25bf4fb56",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def file_matches(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def ensure_files(root, repo, revision, files, check):
    missing = [name for name, digest in files.items() if not file_matches(root / name, digest)]
    if missing and check:
        raise SystemExit(f"Missing or mismatched in {root}: {', '.join(missing)}")
    if missing:
        from huggingface_hub import hf_hub_download
        for name in missing:
            path = root / name
            hf_hub_download(repo, name, revision=revision, local_dir=root,
                            force_download=path.is_file())
            if not file_matches(path, files[name]):
                raise SystemExit(f"Integrity check failed for {path}")
    print(f"Verified {len(files)} files for {repo} at {revision}\n{root.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Destination or existing snapshot directory.")
    parser.add_argument("--check", action="store_true", help="Verify all files offline without downloading.")
    parser.add_argument("--onnx", action="store_true", help="Also install or verify the quantized ONNX CPU fallback graph.")
    args = parser.parse_args()
    root = model_directory(args.model_dir)
    ensure_files(root, MODEL, REVISION, FILES, args.check)
    if args.onnx:
        ensure_files(root, ONNX_MODEL, ONNX_REVISION, ONNX_FILES, args.check)


if __name__ == "__main__":
    main()
