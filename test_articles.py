import json
import os
import unittest
from unittest.mock import Mock, patch

import news_service as news


STORY = {"title_en": "News", "summary_en": "RSS summary", "source": "Example", "url": "https://example.org/article", "topic": "World"}


class ArticleTests(unittest.TestCase):
    @patch.object(news.requests, "get")
    @patch.object(news.trafilatura, "extract")
    def test_extract_main_body_and_follow_redirect(self, extract, get):
        get.return_value = Mock(text="<article>story</article>", url="https://example.org/final")
        extract.return_value = "First paragraph. " * 60 + "\nSecond paragraph. " * 60
        result = news.fetch_article(STORY)
        self.assertTrue(result["body_extracted"])
        self.assertIn("\n\n", result["body_en"])
        self.assertEqual(result["url"], "https://example.org/final")
        self.assertTrue(get.call_args.kwargs["allow_redirects"])
        self.assertEqual(get.call_args.kwargs["timeout"], (5, 20))

    @patch.object(news.requests, "get")
    @patch.object(news.trafilatura, "extract")
    def test_empty_paywall_and_network_fall_back(self, extract, get):
        get.return_value = Mock(text="page", url=STORY["url"])
        for body in (None, "short", "Subscribe to continue " + "word " * 120):
            extract.return_value = body
            result = news.fetch_article(STORY)
            self.assertFalse(result["body_extracted"])
            self.assertEqual(result["body_en"], STORY["summary_en"])
        get.side_effect = news.requests.Timeout()
        self.assertFalse(news.fetch_article(STORY)["body_extracted"])

    @patch.object(news, "resolve_google_news", return_value="https://publisher.org/article")
    @patch.object(news.requests, "get")
    @patch.object(news.trafilatura, "extract", return_value="word " * 120)
    def test_google_redirect_resolved_before_extraction(self, extract, get, resolve):
        get.return_value = Mock(text="page", url="https://publisher.org/article")
        result = news.fetch_article({**STORY, "url": "https://news.google.com/rss/articles/token"})
        self.assertTrue(result["body_extracted"])
        self.assertEqual(get.call_args.args[0], "https://publisher.org/article")

    @patch.object(news.requests, "get")
    @patch.object(news.requests, "post")
    def test_google_decoding_has_timeout_and_parses_publisher(self, post, get):
        get.return_value = Mock(url="https://news.google.com/rss/articles/token", text='<div data-n-a-sg="signature" data-n-a-ts="123"></div>')
        post.return_value.text = ")]}'\n\n" + json.dumps([["wrb.fr", "Fbv4je", json.dumps(["garturlres", "https://publisher.org/article"])]])
        self.assertEqual(news.resolve_google_news(get.return_value.url), "https://publisher.org/article")
        self.assertEqual(post.call_args.kwargs["timeout"], (5, 20))

    @patch.object(news, "fetch_article")
    def test_prefer_extracted_but_fill_shortage_with_summary(self, fetch):
        bad = {**STORY, "body_extracted": False}
        good = {**STORY, "title_en": "Other", "url": "https://example.org/other", "body_extracted": True}
        fetch.side_effect = [bad, good]
        self.assertEqual(news.prepare_stories([STORY, good], ["World"], 1), [good])
        fetch.side_effect = [bad, good]
        self.assertEqual(news.prepare_stories([STORY, good], ["World"], 2), [good, bad])
        self.assertEqual(news.prepare_stories([], ["World"]), [])


class BodyTranslationTests(unittest.TestCase):
    def test_chunks_preserve_paragraphs_and_bound_long_input(self):
        paragraphs = ["word " * 20, "other " * 20]
        chunks = news.body_chunks("\n\n".join(paragraphs), limit=150)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(news.body_chunks(""), [])
        self.assertTrue(all(len(p) <= 150 for c in news.body_chunks("x" * 1000, limit=150) for p in c))

    @patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-placeholder"})
    @patch.object(news.time, "sleep")
    @patch.object(news.requests, "post")
    def test_chunked_translation_parsing_and_paragraph_order(self, post, sleep):
        def response(value):
            return Mock(json=Mock(return_value={"candidates": [{"content": {"parts": [{"text": json.dumps(value)}]}}]}))
        post.side_effect = [response({"paragraphs": ["第一段科学。"]}), response({"paragraphs": ["第二段新闻。"]})]
        with patch.object(news, "body_chunks", return_value=[["First."], ["Second."]]):
            self.assertEqual(news.translate_body("First.\n\nSecond."), "第一段科學。\n\n第二段新聞。")
        self.assertEqual(post.call_count, 2)

    def test_malformed_or_incomplete_translation_rejected(self):
        for value in ({}, {"paragraphs": []}, {"paragraphs": ["English"]}, {"paragraphs": ["中文", "額外"]}):
            with self.assertRaises(ValueError):
                news.parse_body_translation(value, 1)

    @patch.object(news.time, "sleep")
    @patch.object(news, "gemini_json", side_effect=[(["第一部分。"], 1), (["第二部分。"], 1)])
    def test_oversized_paragraph_reassembled_without_new_paragraphs(self, gemini, sleep):
        result = news.translate_body("word " * 1100)
        self.assertEqual(result, "第一部分。 第二部分。")
        self.assertEqual(gemini.call_count, 2)

    @patch.object(news, "gemini_json")
    def test_empty_body_needs_no_translation(self, gemini):
        self.assertEqual(news.translate_body(""), "")
        gemini.assert_not_called()

    @patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-placeholder"})
    @patch.object(news.time, "sleep")
    @patch.object(news, "gemini_json", side_effect=ValueError("unavailable"))
    def test_translation_failure_keeps_entire_english_body(self, gemini, sleep):
        body = "First paragraph.\n\nSecond paragraph."
        result = news.enrich({**STORY, "body_en": body})
        self.assertEqual(result["body_zh"], body)
        self.assertFalse(result["body_translated"])


if __name__ == "__main__":
    unittest.main()
