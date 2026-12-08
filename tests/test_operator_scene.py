import unittest
from unittest.mock import Mock

import numpy as np

from eye_logic import Detection
from operator_scene import SceneDetector, is_tool
from operator_vision import OpenVision, parse_prompt


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((240, 320, 3), np.uint8)
        self.scene = SceneDetector(Mock())

    def test_automatic_labels_verify_proposals_against_the_same_region(self):
        box = (20, 30, 100, 150)
        self.scene._proposals = Mock(return_value=[
            Detection("squirrel", .81, box), Detection("teapot", .86, (115,60,205,140)),
            Detection("clock", .73, (250,20,299,80))])
        grounded = [
            Detection("doll", .62, box), Detection("squirrel", .65, box),
            Detection("teapot", .57, (117,60,205,140)), Detection("clock", .50, (10,190,25,200))]
        self.scene._named = lambda frame, terms: [d for d in grounded if d.label in terms.values()]
        objects = self.scene.discover(self.frame)
        self.assertEqual([d.label for d in objects], ["doll", "teapot"])

    def test_named_tools_are_returned_individually(self):
        self.scene.tool_verifier.classify = Mock(return_value=[("screwdriver", 3.0), ("pliers", 2.0)])
        self.scene._named = Mock(return_value=[
            Detection("screwdriver", .64, (20,10,60,40)), Detection("pliers", .55, (70,12,130,45)),
            Detection("pen", .80, (100,80,240,99))])
        engine = OpenVision.__new__(OpenVision)
        engine.scene = self.scene
        self.assertEqual([d.label for d in engine.detect(self.frame, "Where are my tools?")],
                         ["screwdriver", "pliers"])
        self.assertFalse(is_tool("pencil case"))
        self.assertTrue(is_tool("spanner"))
        self.assertEqual(parse_prompt("Where are my doll?"), ("find","doll"))
        self.assertEqual(parse_prompt("Please track the pen."), ("track","pen"))

    def test_tool_crop_boxes_use_original_pixels_and_empty_is_allowed(self):
        v = self.scene.vision
        v._caption.return_value = ("wrench.", [range(1,2)])
        v._predict.return_value = (np.array([[.62],[.20]],dtype=float),
                                   np.array([[.5,.5,.5,.5],[.5,.5,.1,.1]],dtype=float))
        items = self.scene._named(self.frame, {"wrench":"wrench"}, (80,40,280,200))
        self.assertEqual(items[0].box, (130.,80.,230.,160.))
        self.scene._named = Mock(return_value=[Detection("wires",.76,(10,20,40,50))])
        self.assertEqual(self.scene.tools(self.frame), [])

    def test_tool_confirmation_rejects_pen_and_wire_lookalikes(self):
        self.scene._named = Mock(return_value=[
            Detection("tweezers", .69, (20,10,60,40)), Detection("screwdriver", .56, (90,10,150,45))])
        self.scene.tool_verifier.classify = Mock(return_value=[("wires", 6.0), ("pen", 3.0)])
        self.assertEqual(self.scene.tools(self.frame), [])

    def test_sparse_view_needs_evidence_for_shelf_and_travel_mug(self):
        self.scene._proposals = Mock(return_value=[])
        mug, shelf = (180,140,230,235), (0,135,110,235)
        desk_pass = [Detection("cup", .73, mug), Detection("shelf", .31, shelf)]
        detail_pass = [Detection("travel mug", .40, mug), Detection("shelf", .42, shelf)]
        self.scene._named = Mock(side_effect=[desk_pass, [Detection("shelf", .36, shelf)], detail_pass])
        self.assertEqual([d.label for d in self.scene.discover(self.frame)], ["travel mug", "shelf"])
        self.scene._named = Mock(side_effect=[[], [Detection("shelf", .34, shelf)]])
        self.assertEqual(self.scene.discover(self.frame), [])

    def test_wide_pass_checks_other_caption_and_budgets_one_tile(self):
        frame = np.zeros((960,1280,3), np.uint8)
        camera_box, bedding = (50,270,203,364), (890,282,1277,520)
        overview = [Detection("camera",.53,camera_box), Detection("doll",.72,bedding)]
        details = [Detection("camera",.45,camera_box), Detection("blanket",.55,bedding)]
        self.scene._named = Mock(side_effect=[overview, details, overview, details])
        results = self.scene._wide(frame, [], [], [])
        self.assertEqual({d.label for d in results}, {"camera"})
        self.scene._wide(frame, [], [], [])
        self.assertIsNone(self.scene._named.call_args_list[1].args[2])
        self.assertIsInstance(self.scene._named.call_args_list[3].args[2], tuple)

    def test_wide_books_group_uses_individual_upright_spines(self):
        frame = np.zeros((960,1280,3), np.uint8)
        recognized = [Detection("book",.32,(300,50,340,320)), Detection("book",.29,(342,45,380,315))]
        self.scene._named = Mock(side_effect=[[Detection("books",.42,(100,20,400,340))], []])
        results = self.scene._wide(frame, recognized, [], [])
        self.assertEqual([(d.label,d.box) for d in results], [("books",(300,45,380,320))])
