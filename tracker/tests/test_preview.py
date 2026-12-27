"""The base-stay split, and the temporary read-only preview (tracker/preview.py)."""
from datetime import datetime, timedelta, timezone
from unittest import mock

from django.test import TestCase

from tracker import preview
from tracker.inference import pipeline
from tracker.inference.bases import base_stays, split_stays
from tracker.models import Aircraft, IngestRun, Leg, Mission, Site
from tracker.tests import test_operator

START = datetime(2026, 9, 1, 15, tzinfo=timezone.utc)


class SplitTests(TestCase):
    def split(self, text):
        return split_stays(list(text))

    def test_one_base(self):
        self.assertEqual(self.split(""), [])
        self.assertEqual(self.split("A"), [(0, 1)])
        self.assertEqual(self.split("AABAAACAAAAAABAAAAAAAAAA"), [(0, 24)])

    def test_a_move_and_a_move_back(self):
        self.assertEqual(self.split("A" * 20 + "B" * 12), [(0, 20), (20, 32)])
        self.assertEqual(self.split("A" * 30 + "B" * 15 + "A" * 30), [(0, 30), (30, 45), (45, 75)])

    def test_a_short_deployment_is_not_a_move(self):
        self.assertEqual(self.split("A" * 20 + "B" * 9), [(0, 29)])
        self.assertEqual(self.split("A" * 30 + "B" * 9 + "A" * 30), [(0, 69)])

    def test_mixed_starts_are_not_a_move(self):
        self.assertEqual(self.split("AABAB" * 12), [(0, 60)])


class PreviewTests(TestCase):
    def setUp(self):
        self.one = Site.objects.create(name="Base One", site_type=Site.BASE, lat=40.0, lon=-89.0)
        self.two = Site.objects.create(name="Base Two", site_type=Site.BASE, lat=41.0, lon=-88.0)
        self.hosp = Site.objects.create(name="Hospital A", site_type=Site.HOSPITAL, lat=40.5, lon=-88.5)
        self.a = Aircraft.objects.create(tail_number="N1", icao_hex="a00001", status=Aircraft.CONFIRMED,
                                         operator=test_operator())
        for i in range(40):  # 15 days at base one, then 25 at base two, one scene mission a day
            base, t = self.one if i < 15 else self.two, START + timedelta(days=i)
            for a, b in ((base, None), (None, self.hosp), (self.hosp, base)):
                Leg.objects.create(
                    hex="a00001", aircraft=self.a, source="adsblol", start_ts=t, end_ts=t + timedelta(minutes=20),
                    start_lat=a.lat if a else 40.7, start_lon=a.lon if a else -88.7, start_site=a,
                    end_lat=b.lat if b else 40.7, end_lon=b.lon if b else -88.7, end_site=b,
                    end_state=Leg.LANDED, confidence=1, start_on_ground=True)
                t += timedelta(minutes=30)
            IngestRun.objects.create(day=t.date(), source="adsblol", status=IngestRun.OK)

    def test_stays(self):
        self.assertEqual([(s.ref, s.days, s.matching) for s in base_stays(self.a, "adsblol")],
                         [(self.one.pk, 15, 15), (self.two.pk, 25, 25)])

    def test_preview_shows_both_figures_and_changes_nothing(self):
        pipeline.infer_bases("adsblol")
        pipeline.build_missions("adsblol")

        def snapshot():
            return (list(Mission.objects.order_by("pk").values()), list(Leg.objects.order_by("pk").values()),
                    list(Site.objects.order_by("pk").values()), list(Aircraft.objects.values()))
        before, lines = snapshot(), []
        for step in (preview.usual, preview.radii, preview.moves):
            step(lines.append)
        self.assertEqual(snapshot(), before)
        text = "\n".join(lines)
        self.assertIn("missions 25 -> 40", text)  # the 15 from base one are lost today
        self.assertIn("preview 4: 1 aircraft with an inferred base moved, 0 did not", text)
        self.assertIn("preview 5: 0 legs end just outside a site now", text)

    def test_each_part_runs_once_and_a_failure_is_only_logged(self):
        lines = []
        with mock.patch.dict(preview._done, steps=0):
            with mock.patch("tracker.resolution.diagnose", side_effect=RuntimeError("boom")):
                ran = [preview.run_preview(lines.append) for _ in range(4)]
        self.assertEqual(ran, ["preview: usual", "preview: radii", "preview: moves", None])
        self.assertIn("preview radii failed: RuntimeError: boom", lines)
