import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from PIL import Image

import news_service as news
from web import create_web


def story(i):
    return {"title_en": f"News {i}", "summary_en": f"Summary {i}", "url": f"https://example.com/{i}", "source": "Example", "topic": "World"}


def snapshot(store, tag="a", day=None):
    stage = store.stage()
    stories = []
    for i in range(5):
        name = tag * 15 + str(i) + ".png"
        Image.new("RGB", (8, 8), "teal").save(stage / "images" / name)
        stories.append({**story(i), "image": name})
    (stage / "stories.json").write_text(json.dumps({"date": day or news.today(), "stories": stories}))
    (stage / "topics.json").write_text(json.dumps(["World"]))
    return stage


class FeedTests(unittest.TestCase):
    def test_round_robin_topic_spread(self):
        result = news.select_stories({"World": [story(1), story(2), story(3)], "Science": [story(4), story(5), story(6)]}, ["World", "Science"])
        self.assertEqual([s["topic"] for s in result], ["World", "Science", "World", "Science", "World"])

    def test_url_and_title_deduplication(self):
        duplicate = {**story(1), "url": story(1)["url"] + "?utm_source=rss#fragment"}
        same_title = {**story(1), "url": "https://example.com/another"}
        result = news.select_stories({"World": [story(1), duplicate, same_title, story(2)]}, ["World"])
        self.assertEqual(len(result), 2)

    def test_empty_and_unsafe_urls(self):
        self.assertEqual(news.select_stories({}, ["World"]), [])
        self.assertEqual(news.select_stories({"World": [{**story(1), "url": "javascript:alert(1)"}]}, ["World"]), [])

    def test_taipei_date_boundary_and_feed_fallback(self):
        xml = b'''<rss version="2.0"><channel><title>English</title>
        <item><title>Today</title><link>https://example.com/now</link><pubDate>Sat, 05 Dec 2026 17:00:00 GMT</pubDate></item>
        <item><title>Yesterday</title><link>https://example.com/old</link><pubDate>Sat, 05 Dec 2026 15:00:00 GMT</pubDate></item>
        </channel></rss>'''
        with patch.object(news, "TOPICS", {"World": ["https://bad.test", "https://good.test"]}), patch.object(news.requests, "get", side_effect=[news.requests.RequestException(), Mock(content=xml)]):
            result = news.collect(["World"], "2026-12-06")
        self.assertEqual([s["title_en"] for s in result], ["Today"])


class GeminiTests(unittest.TestCase):
    def payload(self):
        return {"title_zh": "科学新闻", "summary_zh": "新的发现。", "summary_en": "A new discovery.", "subject": "A scientist holding a glowing flask"}

    def test_json_fences_and_traditional_conversion(self):
        result = news.parse_gemini("```json\n" + json.dumps(self.payload()) + "\n```")
        self.assertEqual(result["title_zh"], "科學新聞")

    def test_bad_json_missing_fields_and_non_chinese(self):
        for raw in ("not json", "[]", "{}", json.dumps({**self.payload(), "title_zh": "English"})):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                news.parse_gemini(raw)

    @patch.dict(os.environ, {}, clear=True)
    @patch.object(news.requests, "post")
    def test_no_key_is_local_fallback(self, post):
        result = news.enrich(story(1))
        post.assert_not_called()
        self.assertFalse(result["translated"])
        self.assertEqual(result["subject"], story(1)["title_en"])

    @patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-placeholder"}, clear=True)
    @patch.object(news.requests, "post")
    def test_exactly_one_call_per_story(self, post):
        post.return_value.json.return_value = {"candidates": [{"content": {"parts": [{"text": json.dumps(self.payload())}]}}]}
        result = news.enrich(story(1))
        self.assertTrue(result["translated"])
        self.assertEqual(post.call_count, 1)
        self.assertEqual(result["model"], news.MODEL)

    @patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-placeholder"}, clear=True)
    @patch.object(news.time, "sleep")
    @patch.object(news.requests, "post", side_effect=news.requests.RequestException)
    def test_api_failure_keeps_english(self, post, sleep):
        result = news.enrich(story(1))
        self.assertEqual(result["summary_zh"], story(1)["summary_en"])
        self.assertFalse(result["translated"])
        self.assertEqual(post.call_count, 4)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2, 4])

    @patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-placeholder"}, clear=True)
    @patch.object(news.time, "sleep")
    @patch.object(news.requests, "post")
    def test_transient_http_retries_and_permanent_http_does_not(self, post, sleep):
        good = Mock()
        good.json.return_value = {"candidates": [{"content": {"parts": [{"text": json.dumps(self.payload())}]}}]}
        for status in (429, 503, 400):
            with self.subTest(status=status):
                bad = Mock()
                bad.raise_for_status.side_effect = news.requests.HTTPError(response=Mock(status_code=status))
                post.reset_mock()
                post.side_effect = [bad, good]
                result = news.enrich(story(1))
                self.assertEqual(result["translated"], status != 400)
                self.assertEqual(post.call_count, 1 if status == 400 else 2)

    def test_singleton_json_array(self):
        self.assertEqual(news.parse_gemini(json.dumps([self.payload()]))["title_zh"], "科學新聞")


class StoreTests(unittest.TestCase):
    def setUp(self):
        prepare = patch.object(news, "prepare_stories", side_effect=lambda stories, topics: stories)
        prepare.start()
        self.addCleanup(prepare.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = news.Store(self.temp.name)

    def test_topics_validation_and_persistence(self):
        for topics in ([], ["Unknown"], ["World", "World"]):
            with self.assertRaises(ValueError):
                self.store.save_topics(topics)
        self.store.save_topics(["Science", "World"])
        self.assertEqual(news.Store(self.temp.name).topics(), ["Science", "World"])

    def test_atomic_swap_and_delete_every_previous_image(self):
        first = snapshot(self.store)
        self.store.publish(first)
        second = snapshot(self.store, "b")
        old_images = list(first.glob("images/*"))
        with patch.object(news.os, "replace", side_effect=OSError("swap failed")):
            with self.assertRaises(OSError):
                self.store.publish(second)
        self.assertEqual(self.store.current(), first)
        self.assertTrue(all(p.exists() for p in old_images))
        self.store.publish(second)
        self.assertEqual(self.store.current(), second)
        self.assertFalse(first.exists())
        self.assertEqual(len(list(self.store.root.glob("snapshot-*"))), 1)

    def test_incomplete_snapshot_cannot_replace_previous(self):
        first = snapshot(self.store)
        self.store.publish(first)
        second = snapshot(self.store, "b")
        next((second / "images").iterdir()).unlink()
        with self.assertRaises(ValueError):
            self.store.publish(second)
        self.assertEqual(self.store.current(), first)

    def test_full_bilingual_body_round_trip_and_old_body_deleted(self):
        first = snapshot(self.store)
        data = json.loads((first / "stories.json").read_text())
        data["stories"][0].update(body_en="First paragraph.\n\nSecond paragraph.", body_zh="第一段。\n\n第二段。")
        (first / "stories.json").write_text(json.dumps(data))
        self.store.publish(first)
        self.assertEqual(self.store.read()["stories"][0]["body_zh"], "第一段。\n\n第二段。")
        self.store.publish(snapshot(self.store, "b"))
        self.assertFalse(first.exists())
        self.assertNotIn("body_en", self.store.read()["stories"][0])

    @patch.dict(os.environ, {}, clear=True)
    def test_failed_refresh_retains_old_and_cleans_staging(self):
        first = snapshot(self.store)
        self.store.publish(first)
        generator = Mock(side_effect=RuntimeError("generation error"))
        service = news.RefreshService(self.store, generator=generator)
        service.job.acquire()
        with patch.object(news, "collect", return_value=[story(i) for i in range(5)]):
            service._worker()
        self.assertEqual(self.store.current(), first)
        self.assertFalse(service.get_status()["updating"])
        self.assertIsNotNone(service.get_status()["error"])
        self.assertEqual(len(list(self.store.root.glob("snapshot-*"))), 1)

    @patch.dict(os.environ, {}, clear=True)
    def test_successful_worker_publishes_five_then_deletes_old(self):
        first = snapshot(self.store)
        self.store.publish(first)
        service = news.RefreshService(self.store, generator=Mock(return_value=(Image.new("RGB", (8, 8)), None)))
        service.job.acquire()
        with patch.object(news, "collect", return_value=[story(i) for i in range(5)]):
            service._worker()
        self.assertFalse(first.exists())
        self.assertEqual(len(self.store.read()["stories"]), 5)
        self.assertIsNone(service.get_status()["error"])

    @patch.dict(os.environ, {}, clear=True)
    def test_empty_feed_retains_old(self):
        first = snapshot(self.store)
        self.store.publish(first)
        service = news.RefreshService(self.store)
        service.job.acquire()
        with patch.object(news, "collect", return_value=[]):
            service._worker()
        self.assertEqual(self.store.current(), first)

    @patch.dict(os.environ, {}, clear=True)
    def test_single_background_refresh_and_today_noop(self):
        service = news.RefreshService(self.store)
        with patch.object(news.threading, "Thread") as worker:
            self.assertTrue(service.trigger(force=True))
            self.assertFalse(service.trigger(force=True))
            worker.assert_called_once()
        service.job.release()
        self.store.publish(snapshot(self.store))
        self.assertFalse(service.trigger())

    @patch.dict(os.environ, {}, clear=True)
    def test_renderer_is_closed_before_publish_and_worker_is_joined(self):
        closed = []

        def images(stories):
            try:
                for _ in stories:
                    yield Image.new("RGB", (8, 8)), None
            finally:
                closed.append(True)

        service = news.RefreshService(self.store)
        service.images_for = images
        original_publish = self.store.publish

        def publish(stage):
            self.assertEqual(closed, [True])
            original_publish(stage)

        stories = [story(i) for i in range(5)]
        with patch.object(news, "collect", return_value=stories), patch.object(news, "prepare_stories", return_value=stories), \
                patch.object(self.store, "publish", side_effect=publish):
            self.assertTrue(service.trigger(force=True))
            service.wait()
        self.assertFalse(service.worker.daemon)
        self.assertFalse(service.worker.is_alive())
        self.assertIsNone(service.get_status()["error"])
        self.assertEqual(len(self.store.read()["stories"]), 5)

    def test_wait_handles_idle_and_joins_existing_worker(self):
        service = news.RefreshService(self.store)
        service.wait()
        service.worker = Mock()
        service.wait()
        service.worker.join.assert_called_once_with()

    @patch.dict(os.environ, {}, clear=True)
    def test_renderer_cleanup_failure_retains_old_edition(self):
        first = snapshot(self.store)
        self.store.publish(first)

        def images(stories):
            try:
                for _ in stories:
                    yield Image.new("RGB", (8, 8)), None
            finally:
                raise RuntimeError("cleanup failed")

        service = news.RefreshService(self.store)
        service.images_for = images
        stories = [story(i) for i in range(5)]
        with patch.object(news, "collect", return_value=stories), patch.object(news, "prepare_stories", return_value=stories):
            service.trigger(force=True)
            service.wait()
        self.assertEqual(self.store.current(), first)
        self.assertIsNotNone(service.get_status()["error"])


class MirrorTests(unittest.TestCase):
    setUp = StoreTests.setUp

    def test_no_token_makes_no_network_calls(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(news, "HfApi") as api, patch.object(news, "snapshot_download") as download:
            mirror = news.Mirror()
            mirror.replace(self.store.stage())
            mirror.restore(self.store)
            api.assert_not_called()
            download.assert_not_called()

    def test_replace_deletes_old_files_and_squashes(self):
        with patch.dict(os.environ, {"HF_TOKEN": "unit-test-placeholder"}, clear=True), patch.object(news, "HfApi") as factory:
            api = factory.return_value
            api.repo_info.return_value.private = True
            api.list_repo_files.return_value = [".gitattributes", "images/old.png", "stories.json"]
            mirror = news.Mirror()
            mirror.replace(snapshot(self.store))
            operations = api.create_commit.call_args.kwargs["operations"]
            deleted = [op.path_in_repo for op in operations if isinstance(op, news.CommitOperationDelete)]
            self.assertEqual(deleted, ["images/old.png"])
            api.super_squash_history.assert_called_once()

    def test_refuses_public_dataset(self):
        with patch.dict(os.environ, {"HF_TOKEN": "unit-test-placeholder"}, clear=True), patch.object(news, "HfApi") as factory:
            factory.return_value.repo_info.return_value.private = False
            with self.assertRaises(ValueError):
                news.Mirror().replace(self.store.stage())

    def test_restore_validates_and_publishes(self):
        original = snapshot(self.store)
        with patch.dict(os.environ, {"HF_TOKEN": "unit-test-placeholder"}, clear=True), patch.object(news, "HfApi") as factory, patch.object(news, "snapshot_download") as download:
            factory.return_value.repo_info.return_value.private = True
            def copy(*args, **kwargs):
                import shutil
                shutil.copytree(original, kwargs["local_dir"], dirs_exist_ok=True)
            download.side_effect = copy
            news.Mirror().restore(self.store)
        self.assertEqual(len(self.store.read()["stories"]), 5)
        self.assertEqual(self.store.topics(), ["World"])

    @patch.dict(os.environ, {"HF_TOKEN": "unit-test-placeholder"}, clear=True)
    def test_restore_topics_before_first_edition(self):
        with patch.object(news, "HfApi") as factory, patch.object(news, "snapshot_download") as download:
            factory.return_value.repo_info.return_value.private = True
            def copy(*args, **kwargs):
                (Path(kwargs["local_dir"]) / "topics.json").write_text('["Science"]')
            download.side_effect = copy
            news.Mirror().restore(self.store)
        self.assertEqual(self.store.topics(), ["Science"])
        self.assertEqual(self.store.read()["stories"], [])

    @patch.dict(os.environ, {"HF_TOKEN": "unit-test-placeholder"}, clear=True)
    def test_restore_invalid_topics_keeps_local(self):
        with patch.object(news, "HfApi") as factory, patch.object(news, "snapshot_download") as download:
            factory.return_value.repo_info.return_value.private = True
            def copy(*args, **kwargs):
                (Path(kwargs["local_dir"]) / "topics.json").write_text('{"Science": true}')
            download.side_effect = copy
            with self.assertRaisesRegex(ValueError, "Invalid mirrored topics"):
                news.Mirror().restore(self.store)
        self.assertEqual(self.store.topics(), news.DEFAULT_TOPICS)


class WebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.service = news.RefreshService(news.Store(self.temp.name))
        self.service.trigger = Mock(return_value=True)
        self.client = TestClient(create_web(self.service))

    @patch.dict(os.environ, {}, clear=True)
    def test_refresh_disabled_without_token(self):
        self.assertEqual(self.client.post("/refresh").status_code, 401)

    @patch.dict(os.environ, {"REFRESH_TOKEN": "unit-test-placeholder"}, clear=True)
    def test_refresh_token(self):
        self.assertEqual(self.client.post("/refresh", headers={"Authorization": "Bearer wrong"}).status_code, 401)
        self.assertEqual(self.client.post("/refresh", headers={"Authorization": "Bearer unit-test-placeholder"}).status_code, 202)
        self.assertFalse(news.check_refresh_token("Bearer 非英文字"))

    def test_page_state_and_topics(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/api/state").json()["stories"], [])
        self.assertEqual(self.client.post("/api/topics", json={"topics": []}).status_code, 400)
        self.assertEqual(self.client.post("/api/topics", json={"topics": ["Science"]}).status_code, 200)
        self.assertEqual(self.service.store.topics(), ["Science"])

    def test_runtime_identity_and_memory_telemetry(self):
        first = self.client.get("/api/state").json()["status"]
        second = self.client.get("/api/state").json()["status"]
        self.assertEqual(first["runtime_id"], second["runtime_id"])
        self.assertGreater(first["peak_ram_bytes"], 0)
        self.assertIn("runtime_started_at", first)

    def test_detail_surface_and_nonpersistent_english_default(self):
        html = self.client.get("/").text
        self.assertIn('id="detail"', html)
        self.assertIn('id="detail-translate"', html)
        self.assertIn('blur(76px) saturate(1.7)', html)
        self.assertIn('chinese=false', html)
        self.assertIn("story.body_zh||story.body_en", html)
        self.assertIn("body.append(element('p','',paragraph))", html)
        self.assertNotIn('localStorage', html)

    def test_image_only_from_current_snapshot(self):
        self.service.store.publish(snapshot(self.service.store))
        self.assertEqual(self.client.get("/images/" + "a" * 15 + "0.png").status_code, 200)
        self.assertEqual(self.client.get("/images/" + "b" * 16 + ".png").status_code, 404)
        self.assertEqual(self.client.get("/images/invalid.png").status_code, 404)


if __name__ == "__main__":
    unittest.main()
