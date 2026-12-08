# Set up a fresh clone on Windows

Run these commands in PowerShell from the repository root. The seminar laptop used Python 3.13.9. The camera-only console works without an Arduino or an API key.

### Install the software and models

```powershell
py -3.13 -m venv .venv
$py = (Resolve-Path .venv\Scripts\python.exe).Path
& $py -m pip install -r requirements-operator.txt
& $py -m pip install "git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"
& $py setup_desk_search.py --model-dir models/grounding-dino-tiny
& $py setup_desk_search.py --model-dir models/grounding-dino-tiny --check
& $py -c "import whisper; whisper.load_model('base', device='cpu', download_root='models/speech')"
curl.exe --fail --location --output models/ViT-B-16.pt https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt
(Get-FileHash models/ViT-B-16.pt -Algorithm SHA256).Hash
```

The expected CLIP hash is `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`. Grounding DINO finds objects from text descriptions, CLIP compares the item in the hand against competing descriptions, and Whisper base transcribes the microphone. The DINO and Whisper installers verify their downloads. [Pinned Grounding DINO weights](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) · [OpenAI Whisper model registry](https://github.com/openai/whisper/blob/v20250625/whisper/__init__.py) · [OpenAI CLIP](https://github.com/openai/CLIP)

The clone includes the hand detector in `models/hand_yolov8n.onnx`, YOLOv8n in `yolov8n.pt`, the YOLOE scene checkpoint in `models/yoloe-11s-seg-pf.pt`, and its text-prompt counterpart in `models/text/yoloe-11s-seg.pt`. The hand ONNX export uses a static 256 × 448 input. The earlier `robot_eye.py --look-for` demo additionally needs `mobileclip_blt.ts` saved under `models/text/` to encode new custom labels. [Hand model source](https://huggingface.co/Bingsu/adetailer/tree/53cc19de382014514d9d4038601d261a7faa9b7b) · [Ultralytics checkpoints](https://github.com/ultralytics/assets/releases/tag/v8.4.0) · [Optional MobileCLIP text encoder](https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip_blt.ts)

### Open the console

```powershell
& $py operator_app.py --camera 1 --prepare-demo
```

Use the index of your webcam. The seminar C270 was camera 1. Windows users can click **Record voice**, ask “What’s in my hand?”, and click **Send voice**. To use a commissioned pan head, add its actual serial port, such as `--port COM6`. To use the double-click launcher with this environment, set `$env:ROBOT_EYE_PYTHON = $py` and start the launcher from that same PowerShell session.

### Run the tests with recorded camera frames

```powershell
$env:ROBOT_EYE_REPLAY_FIXTURES = (Resolve-Path docs/demo/operator-console/perception-fixtures).Path
& $py -m unittest discover -s tests -v
```

The saved-camera test checks a real mouse frame and a zipper that previously triggered a false detection. The recorded camera evidence also shows how the held-object command performs under different lighting and camera angles. [View the seminar demo and measurements](demo/README.md)
