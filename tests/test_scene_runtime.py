"""Camera-free integration checks for automatic recognition and focused commands."""

import unittest
from dataclasses import replace
from threading import Event, Thread
from time import monotonic
from unittest.mock import Mock, patch

import numpy as np

from eye_head import Head
from eye_logic import Detection
from operator_held import HeldResult
from operator_runtime import OperatorRuntime, Request


PEN = Detection("pen", 0.78, (18, 12, 67, 24))
DOLL = Detection("doll", 0.82, (65, 23, 96, 64))
DRIVER = Detection("screwdriver", 0.79, (12, 13, 45, 38))
PLIERS = Detection("pliers", 0.84, (136, 64, 174, 96))
IMAGE = np.random.default_rng(9).integers(0, 255, (108, 192, 3), dtype=np.uint8)


class SceneRuntimeTests(unittest.TestCase):
    def test_spoken_pickup_followup_and_stop_share_context_without_acting_on_ambiguous_it(self):
        _, s, _ = self.simulate([
            {}, {"command": ("voice_submit", (1, "find it"))},
            {"command": ("voice_submit", (2, "I picked up the pencil case"))},
            {"command": ("voice_submit", (3, "now follow it"))},
            {"command": ("voice_submit", (4, "stop tracking"))},
            {"command": ("submit", "where is it?")},
        ])
        self.assertEqual(s[1]["state"], "IDLE")
        self.assertTrue(s[1]["reply_notice"])
        self.assertEqual(s[1]["voice_token"], 1)
        self.assertIn("pencil case", s[2]["answer"])
        self.assertEqual((s[3]["query_action"], s[3]["query"]), ("track", "pencil case"))
        self.assertEqual(s[4]["state"], "IDLE")
        self.assertIn("stopped", s[4]["answer"])
        self.assertEqual((s[5]["voice_token"], s[5]["query"]), (None, "pencil case"))

    def test_recognized_held_label_resolves_next_spoken_it(self):
        pen_answer = HeldResult("detected", "You're holding a pen.", (PEN,))
        run, s, _ = self.simulate([
            {}, {"command": ("submit", "what's in my hand?")}, {"held": pen_answer},
            {"command": ("submit", "now follow it")},
        ])
        self.assertEqual((s[-1]["query_action"], s[-1]["query"]), ("track", "pen"))
        self.assertTrue(run.request.prefer_grip)

    def test_initial_hand_search_stays_still_until_detection(self):
        hand = Detection("hand", .85, (0, 0, 65, 54))
        _, samples, head = self.simulate([
            {}, {"command": ("submit", "follow my hands")}, {"focus": []},
            {"focus": []}, {"focus": [hand]},
        ], port="simulated")
        head.assert_not_called()
        self.assertEqual(samples[1]["query"], "hand")
        self.assertEqual(samples[-1]["label"], "hand")
        self.assertIsNotNone(samples[-1]["target_id"])

    def test_pickup_prioritizes_full_frame_recovery_for_the_existing_id(self):
        run = OperatorRuntime(0)
        run.phrase = "pen"
        run.observations = 8
        run.tracker.locked_id = 2
        run.frames.put(IMAGE, 100)
        frame, _ = run.frames.read()
        run._publish(frame, 100, True)
        self.assertTrue(run.request.ready)
        self.assertTrue(run.request.recovery)
        self.assertIsNone(run.request.crop)
        self.assertFalse(run.request.scene_ready)
        run.frames.put(IMAGE, 104)
        frame, _ = run.frames.read()
        run._publish(frame, 104, True)
        self.assertIsNotNone(run.request.crop)
        self.assertTrue(run.request.scene_ready)

    def simulate(self, steps, port=None, wire_log=None):
        """Feed commands/results at successive camera captures into the normal control loop."""
        run = OperatorRuntime(0, port)
        head = Head()
        if wire_log is not None:
            original_reply = head._reply

            def record(command):
                wire_log.append((run.query_action, command))
                return original_reply(command)

            head._reply = record
        samples = []
        clock = 100.0
        script = iter(steps)

        def tick(_):
            nonlocal clock
            samples.append(run.stats)
            step = next(script, None)
            if step is None:
                return True
            clock += 0.2
            run.frames.put(IMAGE.copy(), clock)
            view, _fps = run.frames.read()
            job = run.request
            if "command" in step:
                run.command(*step["command"], frame=view)
            if "click" in step:
                selected = next(c for c in run.stats["candidates"] if c["label"] == step["click"])
                run.command("select_id", selected["id"], view)
            if step.get("old_revision"):
                job = replace(job, revision=job.revision - 1)
            if "focus" in step:
                run.latest_result = job, view, step["focus"], 130.0
            if "scene" in step:
                run.latest_scene = job, view, step["scene"], 240.0
            if "held" in step:
                run.latest_held = job, view, step["held"], 180.0
            return False

        with (
            patch.object(run.stop, "wait", side_effect=tick),
            patch("operator_runtime.monotonic", side_effect=lambda: clock),
            patch("operator_runtime.Head", return_value=head) as constructor,
        ):
            run._control()
        errors = []
        while not run.events.empty():
            kind, message, _ = run.events.get_nowait()
            if kind == "error":
                errors.append(message)
        self.assertEqual(errors, [])
        return run, samples[1:], constructor

    def test_retry_from_voice_or_button_identifies_the_current_hand_with_no_motor(self):
        detected = HeldResult("detected", "You're holding a pen.", (PEN,))
        for action in ("voice_submit", "find", "track"):
            with self.subTest(action=action):
                prompt = "Try again what is in my hand."
                command = (action, (7, prompt) if action == "voice_submit" else prompt)
                wire = []
                run, samples, head = self.simulate([
                    {}, {"command": ("submit", "I picked up the pencil case.")},
                    {"command": command}, {"held": detected}, {"command": ("submit", "Try again.")},
                    {"held": detected, "old_revision": True},
                    {"command": ("submit", "What is in my hand? Follow it.")},
                ], port="simulated", wire_log=wire)
                head.assert_not_called()
                self.assertEqual(wire, [])
                self.assertEqual(samples[2]["voice_token"], 7 if action == "voice_submit" else None)
                self.assertEqual(samples[3]["answer"], detected.answer)
                self.assertEqual(samples[4]["held_state"], "checking")
                self.assertEqual(samples[5]["held_state"], "checking")
                self.assertTrue(run.request.identify)
                self.assertEqual(run.referent, "")

    def test_retry_repeats_the_active_action_and_asks_when_there_is_no_prior_question(self):
        _, samples, _ = self.simulate([
            {}, {"command": ("submit", "Try again.")}, {"command": ("submit", "Find the pen.")},
            {"command": ("track", "Again.")}, {"command": ("clear", None)}, {"command": ("submit", "Again.")},
        ])
        for sample in (samples[1], samples[-1]):
            self.assertFalse(sample["query"])
            self.assertIn("What should I try again", sample["answer"])
        self.assertEqual((samples[3]["query_action"], samples[3]["query"]), ("find", "pen"))

    def test_held_question_waits_for_evidence_and_keeps_the_confirmed_answer(self):
        replies = [
            HeldResult("no_hand", "Show your hand and the object together."),
            HeldResult("uncertain", "I see your hand. I can't tell what you're holding yet."),
            HeldResult("ambiguous", "I see more than one possible item."),
            HeldResult("detected", "You're holding a pen.", (PEN,)),
        ]
        run, samples, head = self.simulate([
            {}, {"command": ("submit", "What am I holding?")},
            *({"held": reply} for reply in replies), {}, {},
        ], port="simulated")
        head.assert_not_called()
        self.assertEqual(samples[1]["held_state"], "checking")
        for sample, reply in zip(samples[2:6], replies):
            self.assertEqual(sample["answer"], reply.answer)
            self.assertEqual(sample["held_state"], reply.state)
            if not reply.detections:
                self.assertIsNone(sample["target_id"])
        self.assertEqual(samples[5]["label"], "pen")
        self.assertEqual(samples[5]["box"], PEN.box)
        self.assertEqual(samples[-1]["answer"], replies[-1].answer)
        self.assertTrue(run.request.identify)
        self.assertFalse(run.request.ready)

    def test_held_inference_uses_the_hand_exposure_and_runs_once_after_an_answer(self):
        run = OperatorRuntime(0)
        run.hand_available = True
        run.request = Request(4, "held object", None, True, identify=True)
        run.frames.put(IMAGE.copy(), 1.)
        hand_frame, _ = run.frames.read()
        run.frames.put(IMAGE.copy(), 2.)
        newer_frame, _ = run.frames.read()
        hand = Detection("hand", .85, (10, 10, 65, 44))
        reply = HeldResult("detected", "You're holding a pen.", (PEN,))
        reader = Mock()
        reader.identify.return_value = reply
        observations = iter([(3, hand_frame, [hand]), (4, hand_frame, [hand]), (4, newer_frame, [])])

        def next_observation(_):
            run.hand_observation = next(observations, None)
            return run.hand_observation is None

        engine = Mock(backend="test", fallback_reason="")
        with (
            patch("operator_runtime.OpenVision", return_value=engine),
            patch("operator_runtime.HeldObjectRecognizer", return_value=reader),
            patch.object(run.stop, "wait", side_effect=next_observation),
        ):
            run._infer()
        reader.identify.assert_called_once()
        image, observed_hands = reader.identify.call_args.args
        self.assertIs(image, hand_frame.image)
        self.assertEqual(observed_hands, [hand])
        self.assertIs(run.latest_held[1], hand_frame)
        self.assertEqual(run.latest_held[2], reply)
        engine.detect.assert_not_called()

    def test_pinned_submission_waits_for_its_own_hand_then_requires_a_distinct_confirmation(self):
        run = OperatorRuntime(0)
        run.frames.put(IMAGE, 1.)
        captured = run.frames.read()[0]
        run.frames.put(IMAGE.copy(), 8.)
        later = run.frames.read()[0]
        run._command("voice_submit", (7, "What's in my hand?"), captured)
        revision = run.revision
        run.request = Request(revision, run.phrase, None, True, identify=True)
        run.hand_available = True
        hand = Detection("hand", .9, (10, 12, 52, 61))
        item = Detection("origami bird", .8, (13, 11, 64, 43))
        answer = HeldResult("detected", "You're holding an origami bird.", (item,))
        observations = iter([(revision, later, []), (revision, captured, [hand]),
                             (revision, captured, [hand]), (revision, later, [hand])])
        states = []
        def next_observation(_):
            states.append(run.latest_held[2].state if run.latest_held else None)
            run.hand_observation = next(observations, None)
            return run.hand_observation is None

        reader = Mock()
        reader.identify.return_value = answer
        with (patch("operator_runtime.OpenVision", return_value=Mock(backend="test", fallback_reason="")),
              patch("operator_runtime.HeldObjectRecognizer", return_value=reader),
              patch.object(run.stop, "wait", side_effect=next_observation)):
            run._infer()
        self.assertEqual(states, [None, None, "checking", "checking", "detected"])
        self.assertEqual(reader.identify.call_count, 2)
        self.assertIs(reader.identify.call_args_list[0].args[0], captured.image)
        self.assertIs(reader.identify.call_args_list[1].args[0], later.image)
        self.assertIsNone(run.held_capture)
        run._command("find", "Try again, what is in my hand?", later)
        self.assertIs(run.held_capture[1], later)
        run._command("submit", "Find a pen", later)
        self.assertIsNone(run.held_capture)

    def test_hand_worker_locates_fingers_on_the_pinned_raw_image_before_resuming_live(self):
        run = OperatorRuntime(0)
        run.frames.put(IMAGE, 1.)
        captured = run.frames.read()[0]
        run.frames.put(IMAGE.copy(), 8.)
        later = run.frames.read()[0]
        run._command("find", "What is in my hand?", captured)
        run.request = Request(run.revision, run.phrase, None, True, identify=True)
        locator = Mock(error="", detect=Mock(return_value=[]))
        calls = 0
        def turn(_):
            nonlocal calls
            calls += 1
            if calls == 3:
                run.held_capture = None
            return calls > 3

        with patch("operator_hands.HandLocator", return_value=locator), patch.object(run.stop, "wait", side_effect=turn):
            run._hands()
        self.assertEqual(locator.detect.call_count, 2)
        self.assertIs(locator.detect.call_args_list[0].args[0], captured.image)
        self.assertIs(locator.detect.call_args_list[1].args[0], later.image)

    def test_held_answer_hides_competing_scene_labels_until_operator_leaves_hand_mode(self):
        mouse = Detection("computer mouse", .85, (25, 26, 68, 69))
        remote = Detection("remote control", .8, mouse.box)
        reply = HeldResult("detected", "You're holding a computer mouse.", (mouse,))
        run, samples, _ = self.simulate([
            {}, {"scene": [DOLL, remote]}, {"scene": [DOLL, remote]},
            {"command": ("submit", "What is in my hand?")}, {"held": reply, "scene": [DOLL, remote]},
        ])
        self.assertIn("remote control", [c["label"] for c in samples[2]["candidates"]])
        self.assertEqual([c["label"] for c in samples[-1]["candidates"]], ["computer mouse"])
        self.assertFalse(run.request.scene_ready)

    def test_open_ended_held_label_must_repeat_on_the_same_item_across_exposures(self):
        run = OperatorRuntime(0)
        run.hand_available = True
        run.request = Request(4, "held object", None, True, identify=True)
        reader = Mock()
        labels = iter(["cd player", "wireless presenter", "wireless presenter"])
        reader.identify.side_effect = lambda *_: HeldResult(
            "detected", "I recognize the item.", (Detection(next(labels), .78, (25, 26, 68, 69)),))
        frames = iter([1., 2., 3.])
        states = []

        def tick(_):
            if run.latest_held is not None:
                states.append(run.latest_held[2].state)
            stamp = next(frames, None)
            if stamp is None:
                return True
            run.frames.put(IMAGE, stamp)
            run.hand_observation = (4, run.frames.read()[0], [])
            return False

        with (
            patch("operator_runtime.OpenVision", return_value=Mock(backend="test", fallback_reason="")),
            patch("operator_runtime.HeldObjectRecognizer", return_value=reader),
            patch.object(run.stop, "wait", side_effect=tick),
        ):
            run._infer()
        self.assertEqual(states, ["checking", "checking", "detected"])
        self.assertEqual(run.latest_held[2].detections[0].label, "wireless presenter")

    def test_held_question_stops_an_active_desk_survey_without_sending_a_motor_command(self):
        wire = []
        survey_steps = [{}, {"command": ("submit", "Find the shelf.")}] + [{"focus": []}] * 25
        _, samples, head = self.simulate([
            *survey_steps, {"command": ("submit", "What’s in my hand?")},
            *([{"held": HeldResult("no_hand", "Show your hand.")}] * 20),
        ], port="simulated", wire_log=wire)
        head.assert_called_once()
        self.assertTrue(any(action == "find" and cmd.startswith("A ") for action, cmd in wire))
        self.assertFalse(any(action == "identify" for action, cmd in wire))
        previous_pose = samples[len(survey_steps) - 1]["pan_deg"]
        for sample in samples[len(survey_steps):]:
            self.assertEqual(sample["pan_deg"], previous_pose)
            self.assertIsNone(sample["target_id"])

    def test_new_utterance_discards_a_late_held_answer_and_returns_to_normal_tracking(self):
        pen_answer = HeldResult("detected", "You're holding a pen.", (PEN,))
        doll_answer = HeldResult("detected", "You're holding a doll.", (DOLL,))
        run, samples, _ = self.simulate([
            {}, {"command": ("submit", "What am I holding?")}, {"held": pen_answer},
            {"command": ("submit", "What's in my hand?"), "held": pen_answer},
            {"held": pen_answer, "old_revision": True}, {"held": doll_answer},
            {"command": ("submit", "Please track the pen."), "held": doll_answer},
            {"held": doll_answer, "old_revision": True},
            {"focus": [PEN]}, {"focus": [PEN]},
        ])
        self.assertEqual(samples[2]["answer"], pen_answer.answer)
        for sample in samples[3:5]:
            self.assertEqual(sample["held_state"], "checking")
            self.assertNotIn("pen", sample["answer"])
            self.assertIsNone(sample["box"])
        self.assertEqual(samples[5]["answer"], doll_answer.answer)
        for sample in samples[6:]:
            self.assertIsNone(sample["held_state"])
            self.assertIn("pen", sample["answer"])
            self.assertEqual(sample["query"], "pen")
        self.assertIsNotNone(samples[-1]["target_id"])
        self.assertEqual(samples[-1]["label"], "pen")
        self.assertFalse(run.request.identify)

    def test_idle_starts_automatic_detector_and_does_not_open_motor_port(self):
        run, snapshots, constructor = self.simulate([{}, {"scene": [PEN, DOLL]}], port="simulated")
        latest = snapshots[-1]
        constructor.assert_not_called()
        self.assertEqual(latest["state"], "IDLE")
        self.assertIsNone(latest["target_id"])
        self.assertEqual({c["label"] for c in latest["candidates"]}, {"pen", "doll"})
        self.assertTrue(run.request.scene_ready)
        self.assertFalse(run.request.ready)

        called = Event()
        engine = Mock(backend="test", fallback_reason="")
        engine.discover.side_effect = lambda _image: (called.set() or [DOLL])
        run.frames.put(IMAGE, monotonic())
        with patch("operator_runtime.OpenVision", return_value=engine):
            thread = Thread(target=run._infer)
            thread.start()
            try:
                self.assertTrue(called.wait(2), "An untouched console should run discovery.")
            finally:
                run.stop.set()
                thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(run.latest_scene[2], [DOLL])
        engine.detect.assert_not_called()

    def test_focused_tracking_keeps_scene_labels_and_never_locks_a_different_class(self):
        run, frames, _ = self.simulate(
            [
                {},
                {"scene": [DOLL]},
                {"command": ("submit", "please track the pen")},
                {"scene": [DOLL], "focus": []},
                {"focus": [PEN], "scene": [DOLL, PEN]},
            ]
        )
        self.assertIsNone(frames[-2]["target_id"])
        self.assertEqual(frames[-2]["state"], "SEARCHING")
        final = frames[-1]
        self.assertEqual(final["label"], "pen")
        self.assertEqual(final["state"], "LOCKED")
        self.assertEqual(sorted(c["label"] for c in final["candidates"]), ["doll", "pen"])
        self.assertEqual([c["label"] for c in final["candidates"] if c["is_match"]], ["pen"])
        self.assertTrue(run.request.ready)

    def test_clicking_passive_candidate_locks_that_instance_and_clear_resumes_discovery(self):
        _, frames, constructor = self.simulate(
            [
                {},
                {"scene": [PEN, DOLL]},
                {"click": "doll"},
                {"command": ("clear", None)},
            ],
            port="simulated",
        )
        constructor.assert_not_called()
        self.assertTrue(all(c["id"].startswith("scene:") for c in frames[1]["candidates"]))
        self.assertEqual(frames[2]["label"], "doll")
        self.assertEqual(frames[2]["state"], "LOCKED")
        self.assertEqual(frames[2]["box"], DOLL.box)
        self.assertEqual(frames[-1]["state"], "IDLE")
        self.assertIsNone(frames[-1]["box"])
        self.assertEqual(sorted(c["label"] for c in frames[-1]["candidates"]), ["doll", "pen"])

    def test_group_answers_include_all_confirmed_tools_and_locations_without_distractor(self):
        _, frames, _ = self.simulate(
            [
                {},
                {"command": ("submit", "where are my tools?")},
                {"scene": [DOLL], "focus": []},
                {"scene": [DOLL, DRIVER, PLIERS], "focus": [DRIVER, PLIERS]},
                {"command": ("clear", None)},
            ]
        )
        negative = frames[2]
        self.assertIsNone(negative["target_id"])
        self.assertIn("in this view", negative["answer"])
        positive = frames[3]
        self.assertEqual(
            {c["label"] for c in positive["candidates"] if c["is_match"]}, {"screwdriver", "pliers"}
        )
        for term in ("screwdriver", "pliers", "upper left", "lower right"):
            self.assertIn(term, positive["answer"].lower())
        self.assertNotIn("doll", positive["answer"])
        self.assertEqual(frames[-1]["answer"], "")

    def test_late_scene_from_previous_query_is_dropped_on_command_switch(self):
        _, samples, _ = self.simulate(
            [
                {},
                {"command": ("find", "doll")},
                {"command": ("track", "pen"), "scene": [DOLL]},
                {"focus": [PEN], "scene": [DOLL], "old_revision": True},
            ]
        )
        self.assertEqual(samples[-1]["query"], "pen")
        self.assertEqual(samples[-1]["candidates"], [])
        self.assertIsNone(samples[-1]["target_id"])

    def test_scene_cannot_leak_across_an_acknowledged_physical_pose_change(self):
        # The only screwdriver evidence is from 90°. Simulated repeated late results
        # just after each new angle must not put that box into the new camera view.
        steps = [{}, {"command": ("find", "shelf")}, {"focus": []}]
        for _ in range(44):
            steps.append({"focus": [], "scene": [DRIVER]})
            steps.append({"scene": [DOLL], "old_revision": True})
        _, samples, constructor = self.simulate(steps, "simulated")
        constructor.assert_called_once()
        moving = [s for s in samples if s.get("pan_deg") not in (90, None) and not s["settled"]]
        self.assertTrue(moving)
        self.assertTrue(all(not s["candidates"] for s in moving))
        self.assertFalse(any(c["label"] == "doll" for s in samples for c in s["candidates"]))

    def test_busy_automatic_detector_cannot_publish_after_query_revision_changes(self):
        run = OperatorRuntime(0)
        started, release, current_target = Event(), Event(), Event()
        engine = Mock(backend="test", fallback_reason="")

        def discover(_image):
            started.set()
            release.wait(2)
            return [DOLL]

        def detect(*_args, **_kwargs):
            current_target.set()
            return [PEN]

        engine.discover.side_effect = discover
        engine.detect.side_effect = detect
        run.frames.put(IMAGE, monotonic())
        run.request = Request(1, "", None, False, scene_ready=True)
        with patch("operator_runtime.OpenVision", return_value=engine):
            thread = Thread(target=run._infer)
            thread.start()
            try:
                self.assertTrue(started.wait(2))
                with run.guard:
                    run.request = Request(2, "pen", None, True)
                run.frames.put(IMAGE, monotonic())
                release.set()
                self.assertTrue(current_target.wait(2))
            finally:
                run.stop.set()
                release.set()
                thread.join(2)
        self.assertIsNone(run.latest_scene)
        self.assertEqual(run.latest_result[0].revision, 2)
        self.assertEqual(run.latest_result[2], [PEN])
