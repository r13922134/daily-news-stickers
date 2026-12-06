"""Update today's existing edition text atomically, reusing its stickers (local only)."""
import json
from pathlib import Path
import shutil
import time
from datetime import datetime

from news_service import Store, TZ, collect, enrich, fetch_article, prepare_stories, today


def main():
    store = Store(Path(__file__).parent / "state")
    data = store.read()
    if len(data["stories"]) != 5:
        raise ValueError("A complete existing edition is required to reuse images")
    stories = data["stories"]
    if data["date"] != today():
        fresh = prepare_stories(collect(store.topics(), today(), count=30), store.topics())
        if len(fresh) != 5:
            raise ValueError("Fewer than five stories available today; previous edition retained")
        stories = [{**story, "image": previous["image"]} for story, previous in zip(fresh, stories)]
    stage = store.stage()
    try:
        shutil.copytree(store.current() / "images", stage / "images", dirs_exist_ok=True)
        updated = []
        for index, story in enumerate(stories):
            if index:
                time.sleep(7)
            article = enrich(fetch_article(story))
            updated.append(article)
            print(f"STORY={index + 1} SOURCE={article['source']} EXTRACTED={article['body_extracted']} "
                  f"EN_WORDS={len(article['body_en'].split())} ZH_TRANSLATED={article['body_translated']}", flush=True)
        data.update(date=today(), stories=updated, refreshed_at=datetime.now(TZ).isoformat(),
                    images_reused_for_text_check=True)
        (stage / "stories.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
        (stage / "topics.json").write_text(json.dumps(store.topics()))
        store.publish(stage)
        print(f"FULL_BODY_TRANSLATED={sum(s['body_translated'] for s in updated)}/5 STICKERS_REGENERATED=0", flush=True)
    finally:
        if stage.exists() and store.current() != stage:
            shutil.rmtree(stage)


if __name__ == "__main__":
    main()
