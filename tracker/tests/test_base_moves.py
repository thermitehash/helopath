"""An inferred base that moves is kept with its dates, so earlier missions do not change."""
from datetime import date, datetime, timedelta, timezone

from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse

from tracker import periods
from tracker.inference import pipeline
from tracker.inference.bases import split_stays
from tracker.models import Aircraft, EarlierBase, Leg, Mission, ServicePeriod, Site
from tracker.tests import test_operator

START = date(2026, 9, 1)
MOVE = START + timedelta(days=20)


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


class BaseMoveTests(TestCase):
    def setUp(self):
        self.one = Site.objects.create(name="Base One", site_type=Site.BASE, lat=40.0, lon=-89.0)
        self.two = Site.objects.create(name="Base Two", site_type=Site.BASE, lat=41.0, lon=-88.0)
        self.hosp = Site.objects.create(name="Hospital A", site_type=Site.HOSPITAL, lat=40.5, lon=-88.5)
        self.a = Aircraft.objects.create(tail_number="N1", icao_hex="a00001", status=Aircraft.CONFIRMED,
                                         operator=test_operator())

    def fly(self, first, days, base):
        """One scene mission a day from `base` (a Site or a position)."""
        at = lambda p: (p.lat, p.lon) if isinstance(p, Site) else p  # noqa: E731
        for i in range(days):
            t = datetime.combine(first + timedelta(days=i), datetime.min.time(), tzinfo=timezone.utc).replace(hour=15)
            scene = (40.7, -88.7)
            for a, b in ((base, scene), (scene, self.hosp), (self.hosp, base)):
                Leg.objects.create(
                    hex="a00001", aircraft=self.a, source="adsblol", start_ts=t, end_ts=t + timedelta(minutes=20),
                    start_lat=at(a)[0], start_lon=at(a)[1], start_site=a if isinstance(a, Site) else None,
                    end_lat=at(b)[0], end_lon=at(b)[1], end_site=b if isinstance(b, Site) else None,
                    end_state=Leg.LANDED, confidence=1, start_on_ground=True)
                t += timedelta(minutes=30)

    def build(self):
        pipeline.infer_bases("adsblol")
        pipeline.build_missions("adsblol")
        self.a.refresh_from_db()
        return list(Mission.objects.order_by("start_ts").values_list("start_ts", "label", "base__name", "rule_fired"))

    def test_a_move_leaves_earlier_missions_as_they_were(self):
        self.fly(START, 20, self.one)
        before = self.build()
        self.assertEqual((len(before), self.a.inferred_base), (20, self.one))
        self.fly(MOVE, 25, self.two)
        after = self.build()
        self.assertEqual(after[:20], before)
        self.assertEqual([m[1:3] for m in after[20:]], [("scene", "Base Two")] * 25)
        self.assertEqual(self.a.inferred_base, self.two)
        self.assertEqual([(s.start, s.end, s.base) for s in periods.spans(self.a)],
                         [(None, MOVE - timedelta(days=1), self.one), (MOVE, None, self.two)])
        self.assertEqual(self.build(), after)  # and again

    def test_a_location_that_is_not_a_site(self):
        self.fly(START, 20, (39.5, -90.0))
        self.fly(MOVE, 25, self.two)
        self.assertEqual(len(self.build()), 45)
        e = EarlierBase.objects.get()
        self.assertEqual((e.base, round(e.base_lat, 3), round(e.base_lon, 3)), (None, 39.5, -90.0))

    def test_a_base_set_by_an_admin_holds_for_the_whole_period(self):
        self.fly(START, 20, self.one)
        self.fly(MOVE, 25, self.two)
        self.build()
        self.a.base = self.two
        self.a.save()
        self.assertEqual([(s.start, s.base) for s in periods.spans(self.a)], [(None, self.two)])

    def test_accepting_the_base_keeps_the_earlier_one(self):
        self.fly(START, 20, self.one)
        self.fly(MOVE, 25, self.two)
        before = self.build()
        self.client.force_login(User.objects.create_superuser("root", password="x"))
        self.client.post(reverse("review_action", args=[self.a.pk]), {"action": "accept_base"})
        self.assertEqual(self.build(), before)
        self.assertEqual((self.a.base, self.a.active_from), (self.two, MOVE))
        p = ServicePeriod.objects.get()
        self.assertEqual((p.start, p.end, p.base, p.base_inferred), (None, MOVE - timedelta(days=1), self.one, True))

    def test_closing_the_period_keeps_every_base(self):
        self.fly(START, 20, self.one)
        self.fly(MOVE, 25, self.two)
        before = self.build()
        periods.close_period(self.a, MOVE + timedelta(days=24))
        self.assertEqual(list(ServicePeriod.objects.order_by("end").values_list("base__name", flat=True)),
                         ["Base One", "Base Two"])
        self.assertEqual(self.build(), before)

    def test_closing_before_the_move_uses_the_base_of_that_date(self):
        self.fly(START, 20, self.one)
        self.fly(MOVE, 25, self.two)
        before = self.build()
        periods.close_period(self.a, MOVE - timedelta(days=5))
        self.assertEqual(ServicePeriod.objects.get().base, self.one)
        self.assertEqual([m[1:3] for m in self.build()][:16], [m[1:3] for m in before][:16])

    def test_service_history_shows_the_move(self):
        self.fly(START, 20, self.one)
        self.fly(MOVE, 25, self.two)
        self.build()
        self.client.force_login(User.objects.create_superuser("root", password="x"))
        r = self.client.get(reverse("aircraft_detail", args=[self.a.pk]))
        self.assertEqual([(s.base, missions) for s, _, missions in r.context["service_history"]],
                         [(self.two, 25), (self.one, 20)])
        self.assertContains(r, 'Base One</a> <em class="inferred">inferred</em>')
