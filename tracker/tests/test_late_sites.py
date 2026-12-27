"""Sites added or widened during a rebuild count everywhere in that same rebuild: running it again changes nothing."""
import gzip
import json

from django.test import TestCase

from tracker import rawstore
from tracker.inference import pipeline
from tracker.models import Aircraft, FaaFacility, Leg, Mission, Site

from . import synth, test_operator, test_pipeline as tp

setUpPipeline = tp.PipelineTests.setUp


class LateSiteTests(TestCase):
    _day_points, _ingest, _ingest_all = (tp.PipelineTests._day_points, tp.PipelineTests._ingest,
                                         tp.PipelineTests._ingest_all)

    def setUp(self):
        setUpPipeline(self)

    def figures(self):
        return (list(Leg.objects.order_by("hex", "start_ts").values_list("hex", "start_ts", "start_site", "end_site",
                                                                         "end_state", "confidence")),
                list(Mission.objects.order_by("start_ts").values_list("start_ts", "end_ts", "label", "origin_site",
                                                                      "destination_site", "base", "rule_fired")),
                list(Aircraft.objects.values_list("icao_hex", "inferred_base", "inferred_base_lat")))

    def settled_after_one_rebuild(self):
        pipeline.rebuild("adsblol")
        first = self.figures()
        pipeline.rebuild("adsblol")
        self.assertEqual(first, self.figures())

    def test_a_base_that_becomes_a_site(self):
        self.base.delete()
        self._ingest_all()
        Aircraft.objects.update(status=Aircraft.CONFIRMED, operator=test_operator())
        self.assertIsNone(Aircraft.objects.get().inferred_base)  # a location, not a site
        FaaFacility.objects.create(faa_id="XX01", name="New Heliport", site_type=Site.HOSPITAL, lat=tp.BASE[0],
                                   lon=tp.BASE[1], elevation_ft=600)
        self.settled_after_one_rebuild()
        site = Site.objects.get(faa_id="XX01")
        self.assertEqual(Aircraft.objects.get().inferred_base, site)
        self.assertEqual(Leg.objects.filter(start_site=site).count(), 4)
        self.assertEqual(set(Mission.objects.values_list("base", flat=True)), {site.pk})

    def test_departures_of_other_aircraft_from_a_widened_site(self):
        self._ingest_all()
        # The pin is about 670 m from where one helicopter lands twice. Another one is only seen leaving from there.
        Site.objects.filter(pk=self.hosp_a.pk).update(lat=tp.HOSP_A[0] + 0.006)
        day = self.days[2]
        points, _ = synth.flight([tp.HOSP_A, tp.AIRPORT], tp.T0)
        rawstore.put("adsblol", day, "a7d8e9", gzip.compress(json.dumps(synth.trace_doc("a7d8e9", day, points)).encode()))
        self.settled_after_one_rebuild()
        self.hosp_a.refresh_from_db()
        self.assertGreater(self.hosp_a.radius_m, 670)
        self.assertEqual(Leg.objects.get(hex="a7d8e9").start_site, self.hosp_a)
