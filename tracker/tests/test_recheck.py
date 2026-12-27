"""Days saved before imports checked their own size are compared with the release and imported again if short."""
import io
import urllib.error
from datetime import date, timedelta
from unittest import mock

from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase

from tracker import recheck
from tracker.ingest import catch_up_days, missing_days, utc_today
from tracker.models import IngestRun, OpsTask
from tracker.sources.adsblol import release_size

SIZE = 3_165_490_176


class RecheckTests(TestCase):
    def setUp(self):
        self.today = utc_today()
        self.lines = []
        recheck._retry["at"] = None
        self.addCleanup(recheck._retry.update, at=None)

    def _run(self, back, streamed=SIZE, tag="v-planes-readsb-prod-0", **kw):
        return IngestRun.objects.create(day=self.today - timedelta(days=back), source="adsblol", release_used=tag,
                                        status=IngestRun.OK, bytes_streamed=streamed, **kw)

    def _recheck(self, size=SIZE, now=None):
        with mock.patch.object(recheck, "release_size", side_effect=size if callable(size) else lambda *a: size) as m:
            did = recheck.recheck_saved_days(now, log=self.lines.append)
        self.lookups = m.call_count
        return did

    def test_short_day_becomes_missing_and_is_queued_once_all_are_checked(self):
        full, padded, short = self._run(12), self._run(11, SIZE - 1024), self._run(10, SIZE // 3)
        self.assertEqual(self._recheck(), "recheck: 3 checked, 0 left")
        for run, status, check in ((full, "ok", "complete"), (padded, "ok", "complete"), (short, "failed", "short")):
            run.refresh_from_db()
            self.assertEqual((run.status, run.size_check), (status, check))
        self.assertIn(f"of {SIZE:,} bytes", short.error)
        self.assertIn(short.day, missing_days("adsblol"))
        self.assertIn(short.day, catch_up_days("adsblol", self.today + timedelta(days=1)))  # the nightly would too
        self.assertEqual(OpsTask.objects.get().kind, OpsTask.BACKFILL)
        self.assertIsNone(self._recheck())  # each run is checked once
        self.assertEqual((self.lookups, OpsTask.objects.count()), (0, 1))

    def test_the_oldest_day_is_still_listed_when_short(self):
        short = self._run(10, 5)
        self._run(9)
        self._recheck()
        self.assertEqual(missing_days("adsblol")[0], short.day)

    def test_works_through_a_few_at_a_time_and_queues_at_the_end(self):
        for back in range(5, 12):
            self._run(back, SIZE - 2000)
        self.assertEqual(self._recheck(), "recheck: 5 checked, 2 left")
        self.assertFalse(OpsTask.objects.exists())
        self.assertEqual(self._recheck(), "recheck: 2 checked, 0 left")
        self.assertEqual(OpsTask.objects.count(), 1)

    def test_nothing_queued_when_all_days_are_whole_or_already_imported_again(self):
        self._run(9)
        self._run(8, 5)
        self._run(8, size_check=IngestRun.COMPLETE)  # imported again since
        self._recheck()
        self.assertFalse(OpsTask.objects.exists())

    def test_more_bytes_than_the_release_and_mlat_only_are_not_whole_days(self):
        more, mlat = self._run(9, SIZE + 5000), self._run(8, tag="v2026.12.01-planes-readsb-mlatonly-0")
        self._recheck()
        for run in (more, mlat):
            run.refresh_from_db()
            self.assertEqual(run.size_check, IngestRun.SHORT)

    def test_release_gone_leaves_the_day_in_place(self):
        run = self._run(9)
        self._recheck(size=None)
        run.refresh_from_db()
        self.assertEqual((run.status, run.size_check), ("ok", "unknown"))
        self.assertFalse(OpsTask.objects.exists())

    def test_network_error_changes_nothing_and_waits(self):
        run = self._run(9, 5)

        def down(*args):
            raise urllib.error.URLError("down")
        from django.utils import timezone
        now = timezone.now()
        self.assertIsNone(self._recheck(down, now))
        run.refresh_from_db()
        self.assertEqual((run.status, run.size_check), ("ok", ""))
        self.assertIsNone(self._recheck(now=now + timedelta(minutes=30)))
        self.assertEqual(self.lookups, 0)
        self.assertEqual(self._recheck(now=now + timedelta(hours=1)), "recheck: 1 checked, 0 left")

    def test_only_what_a_backfill_can_import_again(self):
        self._run(200, 5)
        self.assertIsNone(self._recheck())

    def test_operations_page_says_how_many_are_left(self):
        self._run(9)
        self._run(8, size_check=IngestRun.UNKNOWN)
        self.client.force_login(User.objects.create_superuser("root", password="x"))
        r = self.client.get("/operations/")
        self.assertContains(r, "1 saved day waiting to be checked for partial downloads")
        self.assertContains(r, "1 saved day can't be checked")

    def test_worker_runs_it_in_spare_time(self):
        from datetime import datetime, timezone
        from tracker.management.commands.run_worker import tick
        self._run(9)
        noon = datetime(2026, 10, 9, 12, 0, tzinfo=timezone.utc)
        with mock.patch.object(recheck, "release_size", return_value=SIZE):
            self.assertEqual(tick(now=noon, log=self.lines.append), "recheck: 1 checked, 0 left")
            self.assertEqual(tick(now=noon, log=self.lines.append), "idle")


class ReleaseSizeTests(SimpleTestCase):
    def _size(self, files, day=date(2026, 10, 6), broken=()):
        def fake(url, offset=0):
            name = url.rsplit("/download/", 1)[0].rsplit("_", 1)[1].split("/")[0] + url.rsplit(".tar", 1)[1]
            if name in files:
                r = io.BytesIO(b"")
                r.headers = {"Content-Length": str(files[name])}
                return r
            raise urllib.error.HTTPError(url, 503 if name in broken else 404, "x", {}, io.BytesIO())
        with mock.patch("tracker.sources.adsblol._open", fake):
            return release_size(day, "v2026.10.06-planes-readsb-prod-0")

    def test_adds_up_the_parts(self):
        self.assertEqual(self._size({"2026.aa": 2000, "2026.ab": 300}), 2300)
        self.assertEqual(self._size({"2026": 700}), 700)
        self.assertEqual(self._size({"2026.aa": 9}, day=date(2025, 12, 20)), 9)
        self.assertIsNone(self._size({}))

    def test_a_server_error_is_not_the_last_part(self):
        with self.assertRaises(urllib.error.HTTPError):
            self._size({"2026.aa": 2000}, broken=("2026.ab",))
