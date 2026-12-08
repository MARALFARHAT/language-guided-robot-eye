# Language-Guided Robot Eye

For a new machine, start with the [Windows setup for a fresh clone](docs/github-setup.md). The [recorded demo and measurements](docs/demo/README.md) can be reviewed without hardware.

## Run the operator console

Double-click **Start Robot Eye Console.cmd** in this folder. The **Live camera** panel shows the mounted Logitech C270 beside the controls. The line underneath shows what the tracker is doing. **Open full view** opens a separate camera window. Close the main console to release camera 1 and the Uno on COM6.

**Ask by voice.** Show the item and your fingertips together. Click **Record voice**, wait for **Listening**, ask **“What’s in my hand?”**, then click **Send voice**. The camera holds its position. The console checks the frame captured when you finish speaking, highlights the identified item, and can check a newer frame if the first view is unclear. If you want a second look, say **“Try again, what’s in my hand?”** A bare **“Try again”** repeats your last request. To switch to tracking after a successful identification, say **“Follow it.”**

**Follow and find.** Say **“Track my hand and keep it in the middle of the frame.”** Show an open hand and move it slowly. The camera pans left or right and shifts the displayed picture vertically around the target. Recognition still uses the full camera frame. The crosshair marks the center of the displayed view. At the edge of the camera’s travel, the console reports the target’s position.

Say **“I took the pencil case, now follow it.”** After a find, **“Now follow it”** uses the same target. **“Stop following”** ends tracking. **“Find a banana”** searches once and reports whether the camera found one in the area it checked. **Speak replies** lets the console read the results of voice commands aloud. The microphone listens only after you press **Record voice**.

**Ctrl+Shift+Space** starts or ends a recording while the console has focus. Speech is transcribed on this PC. The first transcription takes longer while the model loads. Session logs save the transcript and answer when recording is enabled. Microphone audio stays in memory.

The console requests the C270’s full 1280 × 960 image and falls back to 1280 × 720. On this camera the extra 240 rows extend the view vertically. For more horizontal coverage, move the camera back and aim down at the tabletop. A thin pen occupies fewer pixels as you move away.

1. Open the console and wait for **Visible objects**. Each recognized object has its name beside its box. Scene recognition runs before a command and resumes after **Clear target**. YOLOE proposes names from its built-in vocabulary and Grounding DINO checks them against the image alongside common desk objects.
2. Type **Track my hand** for a visual hand box on each incoming frame. The hand detector runs locally on the CPU, independently of the slower scene model, and guides horizontal panning once a hand is detected. **Please track the pen** selects the pen. If a hand is visible and the pen is hard to find, the software also searches the image around the grip for the pen. **Where is my doll?** reports the doll’s location. **Where are my tools?** highlights supported hand tools it can recognize and names their locations. You can also request an object outside the automatic labels, such as **Find my phone charger**.
3. In **Live camera**, click a visible box to lock that instance, or drag around a specific object. These controls also work in the separate full view. **Lock selected** uses the current selection or the highest-confidence visible box. A manually drawn region without a matching detection tracks appearance and displays a dash for model confidence.
4. Follow the target ID in the console. **LOCKED** marks acquisition, **TRACKING** shows a current track, and **LOST** marks the loss of visual contact. **SEARCHING** checks the frame and overlapping crops for evidence. The console shows camera FPS separately from inference latency, the target's image coordinates, and its last seen time and zone.
5. With the Uno connected on COM6, type **Track the pen**. The camera searches the calibrated desk range when the pen is missing. Once it sees the pen, the crosshair marks the center of the displayed frame. The line from the center to the tracking box shrinks as the head brings the pen toward the middle. Move the pen left or right to keep testing. If it leaves the view, the head searches for it again. The status below the camera shows what the head is doing. **Horizontal offset** gives the distance and direction from center in camera pixels.
6. **Pause pan** holds the current motor position. **Resume pan** enables movement and **Reset search** starts a fresh search. Pan travel is 90°–148°, tilt stays at 90°, and the laser stays off. A vertical crop follows the target while the tilt servo stays parked.

Held-object identification uses Grounding DINO, a hand detector, and OpenAI CLIP ViT-B/16 to compare the item at the grip with other possible labels. The included reference image of the white mouse comes from an earlier camera session. This laptop already has the CLIP weights at `D:\robot-eye-vision-models\ViT-B-16.pt`. To reproduce the video on another computer, save the checkpoint in `models/ViT-B-16.pt` or point `ROBOT_EYE_CLIP` at it. Its SHA-256 is `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`. [OpenAI CLIP ViT-B/16 checkpoint](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt)

To run with the camera alone, omit the port. To record a session, add `--record` with a fresh output folder.

```powershell
& "$env:USERPROFILE\anaconda3\python.exe" operator_app.py --camera 1 --intent "where is my white computer mouse"
& "$env:USERPROFILE\anaconda3\python.exe" operator_app.py --camera 1 --port COM6 --intent "track pen" --record ../pen-console-session
```

On a new Windows installation, run the following once in the project folder. The setup script downloads and checks the pinned Grounding DINO Tiny weights for offline use. Automatic backend selection uses CUDA or MPS when available, then a compatible local ONNX model, then PyTorch CPU. The active backend appears beneath **Operator console**. Install the optional CPU fallback with `python setup_desk_search.py --onnx`. Set `ROBOT_EYE_DINO_DIR` for a custom model directory and `ROBOT_EYE_DINO_ONNX` for an optional compatible export. If Python lives outside Anaconda and is absent from PATH, set `ROBOT_EYE_PYTHON` to the full path of the interpreter before starting the launcher.

```powershell
python -m pip install -r requirements-operator.txt
python setup_desk_search.py
python setup_desk_search.py --check
```

## Earlier desk-finder demonstrations

Choose one launcher at a time for the mounted C270.

- **Start Moving Desk Finder.cmd** opens the Uno on COM6 and asks “Where is the doll?” The head checks successive desk views until it confirms the requested object or finishes the sweep. Once it finds the object, it turns horizontally to center it. Tilt stays at 90°. Press **P** to pause or resume motor movement.
- **Start Stationery Finder.cmd** keeps the camera stationary and starts with “Is there a pencil?”

Click the finder window. Press **1** for pencil, **2** for pencil case, **3** for computer mouse, **4** for doll, or **5** for pen. To ask a different question, press **I**, type it, then press **Enter**. Press **Q** to quit.

The moving finder checks the current view first. If needed, it scans overlapping views between 90° and 148°, pausing for fresh camera images at each stop. A confirmed box drives small horizontal corrections. **P** holds the current position, and **P** again starts a fresh search for the same object. An exhausted sweep stops automatically. To save a run, add `--record-search ../new-search` to the powered command and select a fresh directory. The recording and frame log document the first model confirmation and any subsequent horizontal hold.

The finder checks the current view repeatedly with YOLOE and Grounding DINO. A confirmed answer shows the requested object's visible outline and its image location. When an object disappears the box clears. The window can report “I don't see … in this view” when it finds no reliable sighting or “I can't confirm …” when classifications conflict. An ink pen and a graphite or mechanical pencil are separate classes.

The desk finder runs offline on Maral's laptop. On a new computer, open this project folder, install the extra requirements and download the pinned Grounding DINO weights once. The compact project archive includes the YOLOE checkpoints and desk vocabulary. The extra download is about 690 MB.

```powershell
python -m pip install -r requirements-desk.txt
python setup_desk_search.py
python setup_desk_search.py --check
python robot_eye.py --desk-search --dry-run --camera 1 --intent "Is there a pencil?"
```

The moving launcher saves its answers to `moving_desk_trials.csv`. Its equivalent command is

```powershell
python robot_eye.py --desk-search --port COM6 --pan-only --camera 1 --intent "Where is the doll?" --log moving_desk_trials.csv
```

The earlier stationery experiment used hand-identified reference patches. Its historical logs and replay script, `verify_stationery.py`, are retained with the original evidence.

## Recorded hardware demonstration

Open [the demo and results](docs/demo/README.md). The recording shows the mounted C270 finding a real cup and the pan motor bringing it toward the crosshair. The language request was “find something I can drink from.” The page includes the video and measured results from all ten attempts.

To repeat the recorded experiment on the assembled bench, place a cup in the camera view and close other apps using the C270 or COM6. From this folder, run the following in a fresh output directory. The test uses local selection, fixes tilt at 90°, and ends automatically.

```powershell
python verify_pan.py --port COM6 --camera 1 --out ../my-pan-run --trials 10
```

The ten-request language pilot can be replayed from the saved webcam frame on a computer without robot hardware. With the project dependencies installed, run

```powershell
python verify_intents.py docs/demo/scene-reference.jpg --csv ../intent-replay.csv --report ../intent-replay.md
```

## Recognize objects with YOLOE

On this laptop, double-click **Start Object Finder.cmd** to open the C270. Press **v** for the objects YOLOE sees, or **i** to enter a request. This launcher uses the webcam with simulated head movement.

Open PowerShell in the folder containing `robot_eye.py`. On Maral’s laptop, the following command opens the Logitech C270 with local object recognition. The Uno and servo adapter can stay unplugged. `--dry-run` simulates the head and `--no-llm` keeps request selection offline.

```powershell
& 'C:\Users\Maral\anaconda3\python.exe' .\robot_eye.py --dry-run --camera 1 --detector yoloe --no-llm --log .\open_vision_trials.csv
```

1. Click the **Robot Eye** window. Press **v** to list the labels detected in the current frame. The console shows the full list.
2. Press **i**, type a request such as **find my stapler** or **find something I can drink from**, then press **Enter**. The selected object's box turns green. **q** ends the run and saves the current trial.
3. For the powered pan demo, use `--port COM6 --pan-only` in place of `--dry-run` after the usual hardware checks. Objects such as a cup, stapler, or pencil can drive pan. Other detected labels can be selected and highlighted on screen while the head holds position.

Scene mode uses YOLOE-11s with a vocabulary of 4,585 labels. It can miss objects or confuse similar ones. To search for specific visual categories, supply their names as separate arguments. Quote each multiword name. This example searches for just the two requested categories.

```powershell
& 'C:\Users\Maral\anaconda3\python.exe' .\robot_eye.py --dry-run --camera 1 --no-llm --look-for "glue stick" "binder clip" --log .\open_vision_trials.csv
```

Local selection recognizes object names and common uses. For broader requests, set `ANTHROPIC_API_KEY` and omit `--no-llm`. Claude receives the request and visible labels. Local selection remains available if the service is unavailable.

### Model files

The project uses YOLOE from revision `b584da188a198a2e6aa0e013d3fef6d55b212603` and loads the compatible Ultralytics v8.4.0 runtime conversions from the paths below. [Authors’ pinned model repository](https://huggingface.co/jameslahm/yoloe/tree/b584da188a198a2e6aa0e013d3fef6d55b212603) · [YOLOE guide](https://docs.ultralytics.com/models/yoloe/)

- Scene mode uses `models/yoloe-11s-seg-pf.pt`. [Download the scene weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-11s-seg-pf.pt)
- Custom labels use `models/text/yoloe-11s-seg.pt` and `models/text/mobileclip_blt.ts`. Both are installed on the seminar laptop. A fresh clone includes the first file. Install the tokenizer from the setup guide and download the text encoder to `models/text`. [Tokenizer setup](docs/github-setup.md) · [Custom-label weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-11s-seg.pt) · [600 MB text encoder](https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip_blt.ts)

The compact `robot-eye-open-vision.zip` includes both detector checkpoints and the tokenizer. On a new machine, install `requirements.txt`. For custom labels, add the text encoder from the link above and install the tokenizer dependencies with `python -m pip install regex wcwidth tqdm`. The scene mode works with the checkpoints in the archive. [Original model card and license](https://huggingface.co/jameslahm/yoloe)

## Stage 1 · Camera-only check

Keep the Uno and servo adapter unplugged. Place a mug or cup in view of the laptop camera. Open PowerShell in the folder containing `robot_eye.py`. On Maral's laptop, run

```powershell
& 'C:\Users\Maral\anaconda3\python.exe' .\robot_eye.py --dry-run --no-llm --camera 0
```

1. Look for a box labeled **cup**. Click the **Robot Eye** window to give it keyboard focus.
2. Press **i**, type **find something I can drink from**, and press **Enter**. The status should name **cup** and its box should turn green.
3. Hold the cup near the white crosshair to see **Locked**. The webcam stays fixed during a dry-run. Press **q** to save the trial and release the webcam.

Press **c** to finish a trial and reset the simulated head to 90°, 90°. If there is no matching object, improve the view, wait for the cup label, and submit the intent again. Use `--camera 1` to try the C270 if it is connected at that index.

The project includes YOLOv8n weights so the camera-only test works offline. The optional Claude selector uses `ANTHROPIC_API_KEY`, supports an `ANTHROPIC_MODEL` override, and sends only the typed intent and visible tabletop labels. Without a key or when the request fails, the app uses local keywords. The on-screen crosshair indicates the camera center. The host never energizes the laser.

## Software checks

Run the tests from the same folder.

```powershell
& 'C:\Users\Maral\anaconda3\python.exe' -m unittest discover -s tests -v
```

The firmware is `robot_eye/robot_eye.ino`. It targets `arduino:avr:uno` and uses the **Adafruit PWM Servo Driver Library** and **Adafruit_VL53L0X**. The optional range sensor is enabled by `#define USE_VL53L0X`. Both sensor configurations support the same host protocol. `D` returns millimeters or `D NA` when unavailable. The Uno uses 115200 baud, one command per line, and accepts `C`, `A <pan> <tilt>`, `L 0`, `L 1`, `N`, `S`, `D` and `?`. D7 is a separately interlocked bench output with a two-second cutoff. Initial software limits are 30–150° pan and 60–110° tilt. Confirm physical travel on the actual bracket during calibration.

A submitted intent writes one row to `trials_log.csv` when it ends. Read `dry_run=1` as simulated motion. A blank distance means no measurement. The tracking columns count analyzed frames, associated frames, and transitions from matched to missing. The short programmed nod interval is excluded from these counters. A return to the same box after a loss does not create another first-lock event.

The detector and bundled weights come from the [Ultralytics assets release](https://github.com/ultralytics/assets/releases/tag/v8.4.0).
