# Language-guided Robot Eye

## Fixed-cup hardware demonstration

The test used a Logitech C270, the YOLOE detector and the Uno-controlled pan head to find a tabletop cup. The first trial began at 2026-12-08 06:53:04 UTC. The tilt command stayed at 90°. The request was “find something I can drink from”.

| Measure | Result |
|---|---:|
| Trials attempted | 10 |
| Selection method (trials) | keywords (10) |
| Selected labels (trials) | insulated cup (3), cup (7) |
| Successful horizontal alignment | 10/10 |
| Full two-dimensional lock | 0/10 |
| Matched tracking frames | 397/409 (97.1%) |
| Time to full lock | No qualifying lock in these trials |
| Median elapsed time to the horizontal hold, including its 1.8 s dwell | 2.49 s (10 trials) |

The cup ended 26.5–29.2 pixels below the crosshair. With tilt fixed, turning the head could correct the horizontal offset while the cup remained below the vertical lock band.

A full lock requires the center of the selected box to stay within 18 pixels of the image crosshair on both axes for at least three consecutive matched frames and 0.45 seconds. Horizontal alignment alone is reported when the horizontal offset stays inside the same band for 1.8 seconds and three or more frames. The cup stayed stationary while the motor changed the camera view. Frame counts describe repeated observations of one scene.

![Measured pan alignment](pan-alignment.png)

[Recorded trial](pan-trials/demo.mp4) · [First frame](pan-trials/before.jpg) · [Final frame](pan-trials/after.jpg)

## Trial detail

| Trial | Initial pan | Selected | Last horizontal / vertical offset | Full lock | End reason |
|---:|---:|---|---:|---:|---|
| 1 | 90° | insulated cup | -8.1 / +29.2 px | — | horizontal_only |
| 2 | 118° | cup | -12.1 / +28.4 px | — | horizontal_only |
| 3 | 138° | cup | +3.2 / +28.5 px | — | horizontal_only |
| 4 | 123° | cup | -13.3 / +27.4 px | — | horizontal_only |
| 5 | 142° | cup | +10.7 / +26.9 px | — | horizontal_only |
| 6 | 128° | insulated cup | -0.2 / +27.2 px | — | horizontal_only |
| 7 | 145° | cup | +10.0 / +26.9 px | — | horizontal_only |
| 8 | 127° | insulated cup | -15.7 / +26.8 px | — | horizontal_only |
| 9 | 143° | cup | +10.2 / +26.5 px | — | horizontal_only |
| 10 | 129° | cup | -10.9 / +26.8 px | — | horizontal_only |

## Earlier bring-up result

The earlier manually positioned cup reached full lock after 315.746 seconds. That elapsed time includes the operator adjusting target height. The summary above uses only the new fixed-cup trials. [Bring-up trial log](bringup_pan_only_trials.csv)

## Seminar experiment status

- **E1. Selection accuracy.** This run used one live layout and the recorded selection method. The planned comparison uses ten requests, three layouts and both selectors.
- **E2. Moving-target tracking.** A person previously observed the webcam following a moved cup. Five instrumented moving-cup runs are still needed.
- **E3. Time to lock.** The table records every attempt and qualifying full-lock time from this fixed-cup run. The experiment calls for ten timed attempts.
- **Tilt, nod and distance.** This pan-only setup uses a fixed camera height. The distance sensor was set aside during bring-up. These trials provide no tilt, nod, laser or distance measurements.

[Trial data](pan-trials/trials_log.csv) · [Frame measurements](pan-trials/frames.csv)
