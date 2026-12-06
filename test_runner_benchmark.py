import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import runner_benchmark as benchmark


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        for name, value in (("OUTPUT", self.folder), ("REPORT", self.folder / "report.json")):
            patcher = patch.object(benchmark, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_memory_and_missing_process(self):
        self.assertGreater(benchmark.memory()["total_bytes"], 0)
        self.assertEqual(benchmark.process_memory(999999999), 0)

    @patch.dict("os.environ", {}, clear=True)
    def test_report_and_summary_round_trip(self):
        summary = self.folder / "summary.md"
        with patch.dict("os.environ", {"GITHUB_STEP_SUMMARY": str(summary)}):
            benchmark.write_report({"status": "pass", "images": []})
        self.assertEqual(benchmark.read_report()["status"], "pass")
        self.assertIn('"status": "pass"', summary.read_text())

    @patch.object(benchmark, "snapshot")
    def test_incomplete_job_is_failure(self, snapshot):
        benchmark.write_report({"status": "running"})
        benchmark.finalize()
        self.assertEqual(benchmark.read_report()["status"], "fail")
        self.assertIn("possible OOM", benchmark.read_report()["error"])
        snapshot.assert_called_once_with("end")

    @patch.object(benchmark, "oom_events", side_effect=[{"oom_kill": 0}, {"oom_kill": 1}])
    @patch.object(benchmark.subprocess, "Popen")
    def test_sigkill_reports_oom_and_exits_nonzero(self, popen, events):
        child = Mock(returncode=-9)
        child.stdout = iter([])
        child.poll.return_value = -9
        popen.return_value = child
        with self.assertRaises(SystemExit) as raised:
            benchmark.run(1)
        self.assertEqual(raised.exception.code, 1)
        data = benchmark.read_report()
        self.assertEqual(data["status"], "fail")
        self.assertTrue(data["oom_confirmed"])
        self.assertEqual(data["error"], "OOM confirmed")

    @patch.dict("os.environ", {"GEMINI_API_KEY": "test-key-not-a-real-secret"}, clear=True)
    @patch.object(benchmark.subprocess, "Popen")
    def test_successful_worker_result_is_preserved(self, popen):
        def launch(*args, **kwargs):
            (self.folder / "worker.json").write_text(json.dumps([
                {"process_peak_rss_bytes": 123, "validation": {"passed": True, "attempts": 1}}
            ]))
            child = Mock(returncode=0)
            child.stdout = iter(["message test-key-not-a-real-secret\n"])
            child.poll.return_value = 0
            return child
        popen.side_effect = launch
        benchmark.run(1)
        self.assertEqual(benchmark.read_report()["status"], "pass")
        self.assertEqual(benchmark.read_report()["process_peak_rss_bytes"], 123)
        self.assertNotIn("test-key-not-a-real-secret", (self.folder / "worker.log").read_text())
        self.assertIn("[REDACTED]", (self.folder / "worker.log").read_text())

    @patch.dict("os.environ", {"GEMINI_API_KEY": "test-key-not-a-real-secret"}, clear=True)
    def test_reports_and_worker_json_redact_key(self):
        value = {"error": "test-key-not-a-real-secret"}
        benchmark.write_report(value)
        benchmark.save_worker([value])
        for filename in ("report.json", "worker.json"):
            text = (self.folder / filename).read_text()
            self.assertNotIn("test-key-not-a-real-secret", text)
            self.assertIn("[REDACTED]", text)

    @patch.dict("os.environ", {}, clear=True)
    def test_full_refresh_uses_real_service_publish_with_stub_images(self):
        import news_service as news
        stories = [{"title_en": f"Story {i}", "summary_en": "RSS summary", "body_en": "Full paragraph.\n\nMore text.",
                    "body_extracted": True, "url": f"https://example.com/{i}", "source": "Test", "topic": "World"}
                   for i in range(5)]
        with patch.object(benchmark, "ROOT", self.folder), patch.object(news, "collect", return_value=stories), \
                patch.object(news, "prepare_stories", return_value=stories):
            benchmark.full_refresh_worker(stub_generator=True)
        edition = json.loads((self.folder / "edition.json").read_text())
        self.assertEqual(len(edition["stories"]), 5)
        self.assertEqual(len(list((self.folder / "edition-images").glob("*.png"))), 5)
        self.assertEqual(edition["benchmark"]["gemini"], "gemini skipped")
        for story in edition["stories"]:
            self.assertIn("sticker_seconds", story)
            self.assertTrue(story["sticker_validation"]["passed"])
            self.assertEqual(story["sticker_validation"]["stray_components"], 0)
        self.assertEqual(list((self.folder / "state").iterdir()), [])

    @patch.dict("os.environ", {}, clear=True)
    def test_failed_full_refresh_exports_no_edition(self):
        import news_service as news
        with patch.object(benchmark, "ROOT", self.folder), patch.object(news, "collect", return_value=[]), \
                patch.object(news, "prepare_stories", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "no complete edition"):
                benchmark.full_refresh_worker(stub_generator=True)
        self.assertFalse((self.folder / "edition.json").exists())

    @patch.object(benchmark.subprocess, "Popen")
    def test_post_publish_abort_is_still_a_failure(self, popen):
        def launch(*args, **kwargs):
            benchmark.save_worker([{"process_peak_rss_bytes": 123, "validation": {"passed": True}} for _ in range(5)])
            child = Mock(returncode=-6)
            child.stdout = iter(["FULL_REFRESH=PASS\nterminate called without an active exception\n"])
            child.poll.return_value = -6
            return child
        popen.side_effect = launch
        with self.assertRaises(SystemExit):
            benchmark.run(5, mode="full_refresh")
        self.assertEqual(benchmark.read_report()["status"], "fail")
        self.assertEqual(benchmark.read_report()["exit_code"], -6)


if __name__ == "__main__":
    unittest.main()
