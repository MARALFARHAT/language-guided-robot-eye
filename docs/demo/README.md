# Robot Eye demo and measurements

## Cup tracking on the real pan head

The Logitech C270 and Arduino-controlled head ran ten trials with the same stationary cup. The request was “Find something I can drink from.” The camera aligned the cup horizontally in all ten trials. The median time to horizontal alignment was 2.49 seconds, including the required 1.8-second hold. Tilt stayed at 90°, and the cup remained below the vertical lock band in every trial. Full two-axis locks were **0/10**. [First trial video](pan-trials/demo.mp4) · [Before](pan-trials/before.jpg) · [After](pan-trials/after.jpg) · [Bench report](bench-results.md) · [Trial CSV](pan-trials/trials_log.csv) · [Frame CSV](pan-trials/frames.csv)

![Horizontal alignment across ten hardware trials](pan-alignment.png)

## Identifying an object in a hand

The C270 captured six views of the same white mouse in a hand. The original recognizer named the mouse once, gave two uncertain answers and three wrong answers. On the same six images, the updated recognizer named the mouse five times and gave one uncertain answer on the motion-blurred view. Its reference crop came from an earlier session. This small check measures performance on one particular mouse. [Six-view comparison](held-question/six-mouse-views.jpg) · [Measured results and controls](held-question/visual-replay.json)

In a separate console replay, a synthesized voice asked “Try again, what is in my hand?” Offline speech recognition passed the question to the app, which processed one saved C270 image and spoke “You're holding a computer mouse.” The predicted box overlapped the manually marked mouse with an intersection-over-union score of 0.887. Camera, microphone and motor I/O were isolated during this replay. [Console screenshot](held-question/console.png) · [Original camera frame](held-question/raw-c270.jpg) · [Synthesized answer](held-question/spoken-answer.wav) · [Replay record](held-question/replay.json)

## Language selection pilot

The offline keyword selector answered all ten requests correctly on one saved shelf image. Five requests referred to the visible cup and five named absent objects. A comparison across three layouts and both selectors remains open. [Source image](scene-reference.jpg) · [Results by request](intent-pilot.csv) · [Pilot report](intent-results.md)

## Run the optional saved-camera test

After installing the operator dependencies and model weights, run this from the repository root in PowerShell. The test checks that the model locates the white mouse and rejects a zipper that resembles it.

```powershell
$env:ROBOT_EYE_REPLAY_FIXTURES = (Resolve-Path 'docs/demo/operator-console/perception-fixtures').Path
python -m unittest discover -s tests -p test_operator_vision.py
```
