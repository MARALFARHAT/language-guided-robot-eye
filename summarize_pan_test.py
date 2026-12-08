"""Build a report and alignment plot from a completed Robot Eye pan test."""

import argparse
import csv
import math
import os
from collections import Counter
from pathlib import Path
import shutil
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TOLERANCE = 18


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    return float(value) if value not in ("", None) else math.nan


def measured_frames(frames):
    return [f for f in frames if f.get("label") and math.isfinite(number(f["error_x_px"]))
            and math.isfinite(number(f["error_y_px"]))]


def values(frames, name):
    return [number(f[name]) for f in frames]


def plot_alignment(output, trials, frames_by_trial):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#23343e", "text.color": "#172830"})
    fig, (ax, end) = plt.subplots(1, 2, figsize=(11, 4.75), gridspec_kw={"width_ratios": [1.65, 1]})
    fig.subplots_adjust(left=.08, right=.97, top=.81, bottom=.20, wspace=.32)
    fig.suptitle("Cup alignment in the camera image", x=.08, y=.965, ha="left", fontsize=19, fontweight="bold")
    first = next((i for i, group in frames_by_trial.items() if measured_frames(group)), 1)
    samples = frames_by_trial.get(first, [])
    for axis in (ax, end):
        axis.axhspan(-TOLERANCE, TOLERANCE, color="#cce9d8", alpha=.68)
        axis.axhline(0, color="#819b8a", lw=.8)
        axis.grid(axis="y", color="#c6cdd1", alpha=.5, linewidth=.65)
        axis.set_axisbelow(True)
    blue, orange = "#00639c", "#b54512"
    for name, color, label, style in (("error_x_px", blue, "Horizontal", "-"),
                                       ("error_y_px", orange, "Vertical", "--")):
        ax.plot(values(samples, "elapsed_s"), values(samples, name), style, color=color, lw=1.7,
                marker="." if len(samples) < 6 else None, label=label)
    first_lock = number(trials[first - 1]["seconds_to_lock"])
    if math.isfinite(first_lock):
        ax.axvline(first_lock, color="#455c50", ls=":", lw=1.3, label="First full lock")
    if not measured_frames(samples):
        ax.text(.5, .65, "No matched cup frames", ha="center", transform=ax.transAxes)
    ax.set(title=f"Trial {first} over time", xlabel="Seconds from request", ylabel="Offset from crosshair (pixels)")
    ax.legend(loc="best", frameon=True, fontsize=8)
    for i in range(1, len(trials) + 1):
        samples = measured_frames(frames_by_trial[i])
        if samples:
            last = samples[-1]
            end.scatter(i - .10, number(last["error_x_px"]), s=34, color=blue, marker="o", zorder=3)
            end.scatter(i + .10, number(last["error_y_px"]), s=32, color=orange, marker="^", zorder=3)
        else:
            end.annotate("—", xy=(i, .95), xycoords=("data", "axes fraction"), ha="center")
    end.set(title="Last matched frame of each trial", xlabel="Trial", xlim=(.5, len(trials) + .5))
    end.set_xticks(range(1, len(trials) + 1))
    for axis in (ax, end):
        low, high = axis.get_ylim()
        axis.set_ylim(min(-25, low), max(25, high))
    fig.text(.08, .04, "Green band = ±18 pixels. Positive offsets are right and down. Gaps indicate missing detections.",
             fontsize=9, color="#435760")
    fig.savefig(output, dpi=175, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--bringup", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Directory where the report and figure will be written")
    args = parser.parse_args()
    path = args.results
    output = args.output or path
    output.mkdir(exist_ok=True, parents=True)
    data_dir = Path(os.path.relpath(path, output))
    trials = csv_rows(path / "trials_log.csv")
    frames = csv_rows(path / "frames.csv")
    if not trials or any(row["dry_run"] != "0" for row in trials):
        raise ValueError("Expected at least one logged hardware trial")
    grouped = {i: [] for i in range(1, len(trials) + 1)}
    for frame in frames:
        grouped[int(frame["trial"])].append(frame)
    earlier = [r for r in csv_rows(args.bringup) if r["dry_run"] == "0" and r["locked"] == "1"
               and r["choice"] in {"cup", "mug", "coffee cup", "insulated cup"}]
    bringup = Path("bringup_pan_only_trials.csv")
    if args.bringup.resolve() != (output / bringup).resolve():
        shutil.copyfile(args.bringup, output / bringup)
    modes = Counter(row["selector"] for row in trials)
    choices = Counter(row["choice"] or "no selection" for row in trials)
    n = len(trials)
    horizontal = sum(row["end_reason"] in {"lock", "horizontal_only"} for row in trials)
    locks = [float(row["seconds_to_lock"]) for row in trials if row["locked"] == "1" and row["seconds_to_lock"]]
    total = sum(int(row["tracking_frames"]) for row in trials)
    matched = sum(int(row["matched_frames"]) for row in trials)
    dwell_times = [float(grouped[i][-1]["elapsed_s"]) for i, row in enumerate(trials, 1)
                   if row["end_reason"] == "horizontal_only" and grouped[i]]
    final_y = [number(measured_frames(group)[-1]["error_y_px"]) for group in grouped.values() if measured_frames(group)]
    labels = ", ".join(f"{label} ({count})" for label, count in choices.items())
    method = ", ".join(f"{name} ({count})" for name, count in modes.items())
    stamp = trials[0]["started_utc"].replace("T", " ").replace("+00:00", " UTC")
    report = [
        "# Language-guided Robot Eye", "",
        "## Fixed-cup hardware demonstration", "",
        f"The test used a Logitech C270, the YOLOE detector and the Uno-controlled pan head to find a tabletop cup. "
        f"The first trial began at {stamp}. The tilt command stayed at 90°. The request was “{trials[0]['intent']}”.", "",
        "| Measure | Result |", "|---|---:|",
        f"| Trials attempted | {n} |", f"| Selection method (trials) | {method} |",
        f"| Selected labels (trials) | {labels} |", f"| Successful horizontal alignment | {horizontal}/{n} |",
        f"| Full two-dimensional lock | {len(locks)}/{n} |",
        f"| Matched tracking frames | {matched}/{total}" + (f" ({100 * matched / total:.1f}%) |" if total else " |"),
    ]
    if locks:
        report.extend([f"| Median time to full lock (successful trials) | {median(locks):.2f} s |",
                       f"| Mean time to full lock (successful trials) | {mean(locks):.2f} s |",
                       f"| Fastest to slowest successful lock | {min(locks):.2f} to {max(locks):.2f} s |"])
    else:
        report.append("| Time to full lock | No qualifying lock in these trials |")
    if dwell_times:
        report.append(f"| Median elapsed time to the horizontal hold, including its 1.8 s dwell | {median(dwell_times):.2f} s ({len(dwell_times)} trials) |")
    if final_y and min(final_y) > TOLERANCE:
        report += ["", f"The cup ended {min(final_y):.1f}–{max(final_y):.1f} pixels below the crosshair. "
                   "With tilt fixed, turning the head could correct the horizontal offset while the cup remained below the vertical lock band."]
    report.extend(["", "A full lock requires the center of the selected box to stay within 18 pixels of the image crosshair "
                   "on both axes for at least three consecutive matched frames and 0.45 seconds. Horizontal alignment "
                   "alone is reported when the horizontal offset stays inside the same band for 1.8 seconds and three or more frames. "
                   "The cup stayed stationary while the motor changed the camera view. Frame counts describe repeated observations of one scene.", "",
                   "![Measured pan alignment](pan-alignment.png)", "",
                   f"[Recorded trial]({(data_dir / 'demo.mp4').as_posix()}) · [First frame]({(data_dir / 'before.jpg').as_posix()}) · [Final frame]({(data_dir / 'after.jpg').as_posix()})", "",
                   "## Trial detail", "", "| Trial | Initial pan | Selected | Last horizontal / vertical offset | Full lock | End reason |",
                   "|---:|---:|---|---:|---:|---|"])
    for i, row in enumerate(trials, 1):
        observations = measured_frames(grouped[i])
        last = observations[-1] if observations else None
        geom = (f"{number(last['error_x_px']):+.1f} / {number(last['error_y_px']):+.1f} px" if last else "No match")
        lock = f"{number(row['seconds_to_lock']):.2f} s" if row["locked"] == "1" and row["seconds_to_lock"] else "—"
        report.append(f"| {i} | {row['start_pan_deg']}° | {row['choice'] or '—'} | {geom} | {lock} | {row['end_reason']} |")
    if earlier:
        report += ["", "## Earlier bring-up result", "",
                   f"The earlier manually positioned cup reached full lock after {number(earlier[0]['seconds_to_lock']):.3f} seconds. "
                   "That elapsed time includes the operator adjusting target height. The summary above uses only the new fixed-cup trials. "
                   "[Bring-up trial log](bringup_pan_only_trials.csv)"]
    report += ["", "## Seminar experiment status", "",
               "- **E1. Selection accuracy.** This run used one live layout and the recorded selection method. The planned comparison uses ten requests, three layouts and both selectors.",
               "- **E2. Moving-target tracking.** A person previously observed the webcam following a moved cup. Five instrumented moving-cup runs are still needed.",
               f"- **E3. Time to lock.** The table records every attempt and qualifying full-lock time from this fixed-cup run. The experiment calls for ten timed attempts.",
               "- **Tilt, nod and distance.** This pan-only setup uses a fixed camera height. The distance sensor was set aside during bring-up. These trials provide no tilt, nod, laser or distance measurements.",
               "", f"[Trial data]({(data_dir / 'trials_log.csv').as_posix()}) · [Frame measurements]({(data_dir / 'frames.csv').as_posix()})", ""]
    plot_alignment(output / "pan-alignment.png", trials, grouped)
    (output / "bench-results.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Report generated for {n} physical trials, {horizontal} horizontal alignments and {len(locks)} full locks.")


if __name__ == "__main__":
    main()
