"""The temporary read-only preview (tracker/preview.py), against a real reset and rebuild on synthetic traces."""
from unittest import mock

from tracker import preview
from tracker.inference import pipeline
from tracker.models import Aircraft, Leg, Mission, Site

from . import test_pipeline as tp

NOTE = "Radius widened automatically from {} m to {} m: 3 landings just outside."
LEG = ("hex", "start_ts", "start_site_id", "end_site_id", "end_state", "confidence")


class PreviewTests(tp.PipelineTests):
    # Only the set-up is wanted from the parent: its own tests run in test_pipeline.
    def setUp(self):
        super().setUp()
        preview._state.update(run=None, done=False)
        self.addCleanup(preview._state.update, run=None, done=False)
        # Hospital A's pin is about 670 m from where the helicopter lands: only the widened radius reaches it.
        Site.objects.filter(pk=self.hosp_a.pk).update(lat=tp.HOSP_A[0] + 0.006, radius_m=900,
                                                      notes=NOTE.format(300, 600) + "\n" + NOTE.format(600, 900))
        self._ingest_all()

    def everything(self):
        return (list(Leg.objects.order_by("pk").values_list("pk", "mission_id", *LEG)),
                list(Mission.objects.order_by("pk").values()), list(Site.objects.order_by("pk").values()),
                list(Aircraft.objects.order_by("pk").values()))

    def run_preview(self, needed=3):
        lines = []
        with mock.patch.object(preview, "LANDINGS_NEEDED", needed), mock.patch.object(preview, "HEXES_PER_CALL", 1):
            while preview.run_preview(lines.append):
                pass
        return lines

    def test_saves_nothing_and_says_so(self):
        before = self.everything()
        lines = self.run_preview()
        self.assertEqual(self.everything(), before)
        self.assertIn("preview: departures that would get another site or none: {'on the ground': 2}", lines)
        self.assertIn("preview: control: aircraft whose base differs from the rule before #73: 0", lines)
        self.assertIn("preview: done; stored figures unchanged: True", lines)
        self.assertIn("preview: control, nothing reset: missions gone, new, different from stored (0, 0, 0)", lines)
        # Two arrivals and the two departures that follow them.
        self.assertTrue(any(line.endswith("legs classified, 0 not as stored; 4 would change, 4 of them of tracked aircraft")
                            for line in lines), lines)

    def test_same_as_a_real_reset(self):
        with mock.patch.object(preview, "LANDINGS_NEEDED", 3):
            radii, by_hand = preview.weak_sites("adsblol")
        self.assertEqual((radii, by_hand), ({self.hosp_a.pk: 300}, 0))
        now = pipeline.site_index()
        Site.objects.filter(pk=self.hosp_a.pk).update(radius_m=300)
        then = pipeline.site_index()
        Site.objects.filter(pk=self.hosp_a.pk).update(radius_m=900)
        legs = {}
        for hexid in (tp.MED, tp.OTHER):
            legs.update(preview.changed_legs("adsblol", hexid, now, then)[0])
        predicted = preview.trial("adsblol", radii, legs)
        was = preview._missions("adsblol")

        Site.objects.filter(pk=self.hosp_a.pk).update(radius_m=300)
        with mock.patch("tracker.resolution.auto_expand_radii", return_value=[]):
            pipeline.rebuild("adsblol")
        self.assertEqual(predicted["missions"], preview._missions("adsblol"))
        self.assertNotEqual(predicted["missions"], was)
        self.assertEqual(predicted["bases"], preview._bases())

    def test_which_sites(self):
        with mock.patch.object(preview, "LANDINGS_NEEDED", 2):
            self.assertEqual(preview.weak_sites("adsblol"), ({}, 0))  # two observed landings in the ring
        Site.objects.filter(pk=self.hosp_a.pk).update(radius_m=800)
        with mock.patch.object(preview, "LANDINGS_NEEDED", 3):
            self.assertEqual(preview.weak_sites("adsblol"), ({}, 1))  # an admin has changed it since

    def test_a_failure_ends_it(self):
        lines = []
        with mock.patch.object(preview, "weak_sites", side_effect=ValueError("x")):
            self.assertTrue(preview.run_preview(lines.append))
        self.assertFalse(preview.run_preview(lines.append))
        self.assertEqual(lines[-1], "preview failed: ValueError: x")


for _name in [n for n in dir(tp.PipelineTests) if n.startswith("test_")]:
    if _name not in PreviewTests.__dict__:
        setattr(PreviewTests, _name, None)
