import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from fastapi.testclient import TestClient
    from model import service
except ImportError:  # the service needs requirements-service.txt
    service = None

from model.features import SEVERITIES
from model.models import load_model

COUNT_MODEL = Path(__file__).resolve().parent.parent / "model" / "round4_model.json"


def records_csv(packages=("a",), versions=("1.0.0", "1.1.0"), purl=True, recent="0") -> str:
    rows = []
    for name in packages:
        for version in versions:
            row = {"purl": f"pkg:npm/{name}@{version}"} if purl else {}
            row.update({
                   "package_created_at": "2020-01-01T00:00:00.000Z",
                   "published_at": "2026-01-01T00:00:00.000Z", "dependency_count": "1",
                   "package_downloads_M0": ""})  # empty cell, as in a CSV with NULLs
            for sev in SEVERITIES + ["unknown"]:
                row[f"ghsa_{sev}_count"] = "2"
                for i in range(12):
                    row[f"ghsa_{sev}_count_M{i}"] = recent if i == 0 else "0"
            rows.append(row)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


class FakeResponse:
    status_code = 200
    text = '{"score": 1}'

    def __init__(self, content=b""):
        self.content = content

    def raise_for_status(self):
        pass


@unittest.skipIf(service is None, "fastapi or lightgbm is not installed")
class ServiceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.rounds = Path(tmp.name) / "rounds"
        patch = mock.patch.object(service, "ROUNDS_DIR", self.rounds)
        patch.start()
        self.addCleanup(patch.stop)

    def run_round(self, get):
        """One round with a fake network -> the uploaded CSV as a list of rows."""
        with mock.patch.object(service.requests, "get", side_effect=get), \
                mock.patch.object(service.requests, "post", return_value=FakeResponse()) as post:
            client = TestClient(service.app)
            reply = client.post("/predict", json={"testdata_download_endpoint": "http://x/in",
                                                  "prediction_upload_endpoint": "http://x/out"})
        self.assertEqual(reply.json(), {"status": "prediction started"})
        self.assertEqual(post.call_args.args[0], "http://x/out")
        name, text, kind = post.call_args.kwargs["files"]["predictions"]
        self.assertEqual((name, kind), ("prediction.csv", "text/csv"))
        return list(csv.reader(io.StringIO(text)))

    def check_shape(self, rows):
        self.assertEqual(len(rows), 2)  # header and exactly one record
        self.assertEqual(rows[0], [f"target_ghsa_{s}_count_90d" for s in SEVERITIES + ["unknown"]])
        values = [float(v) for v in rows[1]]
        self.assertTrue(all(v >= 0 for v in values))
        return values

    def test_health(self):
        self.assertEqual(TestClient(service.app).get("/health").json(), {"health": "up"})

    def test_round(self):
        data = ("﻿" + records_csv()).encode("utf-8")  # with a byte order mark
        self.assertEqual(service.MODEL.get("output"), "prob_no_advisory")
        self.check_probabilities(
            self.check_shape(self.run_round(lambda url, timeout: FakeResponse(data))))
        self.assertEqual([p.read_bytes() for p in self.rounds.iterdir()], [data])

    def check_probabilities(self, values):
        """The default model hands in probabilities of no advisory; unknown is always 1."""
        self.assertTrue(all(0 <= v <= 1 for v in values))
        self.assertLess(min(values[:4]), 1)  # the records have advisories in their history
        self.assertEqual(values[4], 1)

    def test_round_with_a_count_model(self):
        data = records_csv().encode("utf-8")
        with mock.patch.object(service, "MODEL", load_model(COUNT_MODEL)):
            values = self.check_shape(self.run_round(lambda url, timeout: FakeResponse(data)))
            self.assertGreater(sum(values[:4]), 0)
            self.assertEqual(values[4], 0)  # unknown
            self.assertEqual(self.check_shape(self.run_round(self.broken)), [0, 0, 0, 0, 0])

    def test_round_works_if_records_cannot_be_saved(self):
        self.rounds.write_text("a file, not a directory")
        data = records_csv().encode("utf-8")
        self.check_probabilities(
            self.check_shape(self.run_round(lambda url, timeout: FakeResponse(data))))

    def test_round_without_purl_column(self):
        data = records_csv(purl=False).encode("utf-8")
        self.check_probabilities(
            self.check_shape(self.run_round(lambda url, timeout: FakeResponse(data))))

    def test_several_packages_still_give_one_record(self):
        data = records_csv(packages=("a", "b")).encode("utf-8")
        self.check_shape(self.run_round(lambda url, timeout: FakeResponse(data)))

    @staticmethod
    def broken(url, timeout):
        raise ConnectionError("no network")

    def test_unreadable_cells_use_the_history_rule(self):
        text = records_csv(recent="1").replace("2026-01-01T00:00:00.000Z", "not a timestamp")
        values = self.check_shape(self.run_round(
            lambda url, timeout: FakeResponse(text.encode("utf-8"))))
        self.check_probabilities(values)  # not all 1: the advisory history is still used
        empty = records_csv().replace(",1,,", ",,,")  # dependency count, downloads M0 empty
        self.assertNotEqual(empty, records_csv())
        clean = self.check_shape(self.run_round(
            lambda url, timeout: FakeResponse(empty.encode("utf-8"))))
        text = empty.replace(",,,", ",nan,inf,")  # non-finite cells count as empty ones
        self.assertEqual(self.check_shape(self.run_round(
            lambda url, timeout: FakeResponse(text.encode("utf-8")))), clean)

    def test_no_second_model(self):
        self.assertFalse(hasattr(service, "GITHUB_MODEL"))

    def test_failures_upload_no_advisories(self):
        for get in (self.broken, lambda url, timeout: FakeResponse(b""),
                    lambda url, timeout: FakeResponse(b"not,a,records,file\n1,2,3,4\n")):
            self.assertEqual(self.check_shape(self.run_round(get)), [1, 1, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
