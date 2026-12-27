"""Each year's adsb.lol repository, and the nightly's catch-up of days missed earlier."""
import io
import logging
import urllib.error
from datetime import date, datetime, timedelta, timezone
from unittest import mock

from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase, override_settings

from tracker.ingest import catch_up_days, missing_days, run_nightly, utc_today
from tracker.models import IngestRun
from tracker.sources.adsblol import AdsbLolAdapter

PART = ("https://github.com/adsblol/globe_history_{repo}/releases/download/v{d:%Y.%m.%d}-planes-readsb-prod-0/"
        "v{d:%Y.%m.%d}-planes-readsb-prod-0.tar.{s}")


class YearTests(SimpleTestCase):
    def _resolve(self, day, indexes, probes=()):
        """resolve_parts with {repo year: [days in its index]}; other repos and URLs give a 404."""
        def fake_open(url, offset=0):
            for year, days in indexes.items():
                if url.endswith(f"globe_history_{year}/main/PREFERRED_RELEASES.txt"):
                    return io.BytesIO("\n".join(PART.format(repo=year, d=d, s="aa") for d in days).encode())
            if url in probes:
                return io.BytesIO(b"")
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO())
        with mock.patch("tracker.sources.adsblol._open", fake_open), self.assertLogs("tracker.ingest"):
            logging.getLogger("tracker.ingest").warning("(so assertLogs always has one)")
            return AdsbLolAdapter().resolve_parts(day)[1]

    def test_new_year_reads_the_new_repository(self):
        day = date(2027, 1, 1)
        self.assertEqual(self._resolve(day, {2026: [date(2026, 12, 31)], 2027: [day]}),
                         [PART.format(repo=2027, d=day, s="aa")])

    def test_days_near_new_year_are_found_in_either_repository(self):
        late, early = date(2025, 12, 20), date(2027, 1, 2)
        self.assertEqual(self._resolve(late, {2026: [late]}), [PART.format(repo=2026, d=late, s="aa")])
        self.assertEqual(self._resolve(early, {2026: [early]}), [PART.format(repo=2026, d=early, s="aa")])
        self.assertEqual(self._resolve(late, {2025: [late], 2026: [late]}), [PART.format(repo=2025, d=late, s="aa")])

    def test_unlisted_day_is_probed_in_the_new_repository(self):
        day = date(2027, 1, 1)
        url = PART.format(repo=2027, d=day, s="aa")
        self.assertEqual(self._resolve(day, {}, probes={url}), [url])

    def test_not_published_yet(self):
        with self.assertRaisesMessage(FileNotFoundError, "2027-01-01 in adsblol/globe_history_2027 or "):
            self._resolve(date(2027, 1, 1), {2026: [date(2026, 12, 31)]})
        with self.assertRaisesMessage(FileNotFoundError, "found for 2026-06-01 in adsblol/globe_history_2026"):
            self._resolve(date(2026, 6, 1), {2027: [date(2026, 6, 1)]})  # mid-year: only its own year


class CatchUpTests(TestCase):
    def setUp(self):
        self.today = utc_today()

    def _run(self, back, status=IngestRun.OK, tried_back=None):
        run = IngestRun.objects.create(day=self.today - timedelta(days=back), source="adsblol", status=status)
        if tried_back is not None:
            at = datetime.combine(self.today - timedelta(days=tried_back), datetime.min.time(), tzinfo=timezone.utc)
            IngestRun.objects.filter(pk=run.pk).update(started_at=at + timedelta(hours=19))

    def _back(self, days):
        return [(self.today - d).days for d in days]

    def test_missing_days_start_at_the_first_ingested_day(self):
        self.assertEqual(missing_days("adsblol"), [])  # nothing ingested yet: that is the first backfill's job
        for back in (12, 11, 8, 5):
            self._run(back)
        self._run(7, IngestRun.FAILED)
        self.assertEqual(self._back(missing_days("adsblol")), [10, 9, 7, 6, 4, 3, 2])
        self._run(200)  # older than the backfill window
        self.assertEqual(max(self._back(missing_days("adsblol"))), 90)

    def test_failed_days_wait_longer_each_time(self):
        self._run(30)
        for back in range(1, 30):
            if back not in (20, 19, 18, 17):
                self._run(back)
        self._run(20, IngestRun.FAILED, tried_back=1)       # one failure, yesterday: due
        for tried in (3, 2, 1):
            self._run(19, IngestRun.FAILED, tried_back=tried)  # three, last yesterday: waits 4 days
        for tried in (9, 8, 7):
            self._run(18, IngestRun.FAILED, tried_back=tried)  # three, last a week ago: due
        for _ in range(5):
            self._run(17, IngestRun.FAILED, tried_back=2)   # one evening's retries count once: due
        self.assertEqual(self._back(catch_up_days("adsblol", self.today)), [20, 18, 17])

    @override_settings(NIGHTLY_CATCH_UP_DAYS=2)
    def test_nightly_fills_older_gaps_after_the_recent_days(self):
        self._run(10)
        seen = []

        def ingest(day, source):
            seen.append((self.today - day).days)
            if len(seen) == 4:
                raise OSError("no release")
            return mock.Mock(candidates_kept=1, duration_s=1)
        lines = []
        with mock.patch("tracker.ingest.ingest_day", ingest):
            self.assertTrue(run_nightly(log=lines.append))  # an old day failing again does not fail the night
        self.assertEqual(seen, [3, 2, 1, 9, 8])
        self.assertTrue(any("missed earlier): FAILED no release" in line for line in lines))

    def test_operations_page_lists_missing_days(self):
        self._run(5)
        self._run(3)
        self.client.force_login(User.objects.create_superuser("root", password="x"))
        r = self.client.get("/operations/")
        self.assertContains(r, "2 missing</span>")
        self.assertContains(r, f"{self.today - timedelta(days=4)}, {self.today - timedelta(days=2)}")

    def test_unexpected_nightly_error_is_retried_like_a_failure(self):
        from tracker.management.commands.run_worker import tick
        evening = datetime(2026, 10, 9, 19, 0, tzinfo=timezone.utc)
        with mock.patch("tracker.management.commands.run_worker.run_nightly", side_effect=RuntimeError("boom")) as n, \
                mock.patch("tracker.management.commands.run_worker.utc_today", return_value=evening.date()):
            self.assertIn("retry 1 at 20:00", tick(now=evening, log=lambda *a: None))
            self.assertEqual(tick(now=evening + timedelta(minutes=1), log=lambda *a: None), "idle")
        n.assert_called_once()
