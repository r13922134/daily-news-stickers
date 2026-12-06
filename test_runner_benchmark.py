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
        child.poll.return_value = -9
        popen.return_value = child
        with self.assertRaises(SystemExit) as raised:
            benchmark.run(1)
        self.assertEqual(raised.exception.code, 1)
        data = benchmark.read_report()
        self.assertEqual(data["status"], "fail")
        self.assertTrue(data["oom_confirmed"])
        self.assertEqual(data["error"], "OOM confirmed")

    @patch.object(benchmark.subprocess, "Popen")
    def test_successful_worker_result_is_preserved(self, popen):
        def launch(*args, **kwargs):
            (self.folder / "worker.json").write_text(json.dumps([
                {"process_peak_rss_bytes": 123, "validation": {"passed": True, "attempts": 1}}
            ]))
            child = Mock(returncode=0)
            child.poll.return_value = 0
            return child
        popen.side_effect = launch
        benchmark.run(1)
        self.assertEqual(benchmark.read_report()["status"], "pass")
        self.assertEqual(benchmark.read_report()["process_peak_rss_bytes"], 123)


if __name__ == "__main__":
    unittest.main()
