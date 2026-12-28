"""OpenRouter free-only batch adapter for the existing Horizon profile."""
import argparse
import asyncio
import json
import os
import re
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from rich.console import Console
from src.scrapers.collector import SourceCollector
from scripts.cummins_radar import prepare, validate, MATCH, ANALYSIS, ENRICHMENT

MODEL = "openrouter/free"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
BATCH = 8
MAX_CALLS = 5
MAX_ITEMS = 15


def candidates(items):
    kept, titles, urls = [], [], set()
    for item in sorted(items, key=lambda x: x.published_at, reverse=True):
        title = re.sub(r"[^\w]+", " ", item.title.casefold()).strip()
        if not title or str(item.url) in urls or any(SequenceMatcher(None, title, old).ratio() >= .86 for old in titles):
            continue
        urls.add(str(item.url))
        titles.append(title)
        kept.append(item)
    return sorted(kept, key=lambda x: (bool(re.search(r"cummins|康明斯", x.title, re.I)), x.published_at), reverse=True)[:BATCH * MAX_CALLS]


def payload(batch):
    return {"model": MODEL, "messages": [
        {"role": "system", "content": MATCH + "\n" + ANALYSIS + "\n" + ENRICHMENT +
         "\nNo web tools. Use only the supplied public RSS evidence. State if only a headline is available. "
         "Return a JSON object with items array; each important item score >= 7 has id (input integer), score, facts, analysis, impact, watch and event_key (normalized English event identifier). "
         "Write concise Simplified Chinese retaining English financial terms. Do not invent numbers or sources."},
        {"role": "user", "content": json.dumps([
            {"id": i, "title": item.title[:300], "date": item.published_at.isoformat(),
             "publisher": str(item.metadata.get("source_name") or item.author or "RSS")[:100],
             "evidence": (item.content or "")[:900]} for i, item in enumerate(batch)], ensure_ascii=False)}],
        "response_format": {"type": "json_object"}, "max_tokens": 3500, "temperature": .2}


def decode(data, batch):
    if float((data.get("usage") or {}).get("cost") or 0) > 0:
        raise RuntimeError("Unexpected cost: stopping")
    if data.get("error") or data["choices"][0].get("finish_reason") == "length":
        raise RuntimeError("Model output failed or truncated")
    rows = json.loads(data["choices"][0]["message"]["content"])["items"]
    if not isinstance(rows, list):
        raise ValueError("Expected item array")
    out, seen = [], set()
    for row in rows:
        i, score = row.get("id"), row.get("score")
        if type(i) is not int or i not in range(len(batch)) or i in seen:
            continue
        if type(score) not in (int, float) or not 7 <= score <= 10:
            continue
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("facts", "analysis", "impact", "watch", "event_key")):
            raise ValueError("Incomplete material item")
        seen.add(i)
        item = batch[i]
        out.append(dict(row, title=item.title, source=str(item.metadata.get("source_name") or item.author or "RSS"), url=str(item.url), date=item.published_at.isoformat()))
    return out


def select(rows):
    out, keys = [], set()
    for row in sorted(rows, key=lambda x: x["score"], reverse=True):
        key = re.sub(r"[^\w]+", "", row["event_key"].casefold())
        if key and key not in keys:
            out.append(row)
            keys.add(key)
        if len(out) == MAX_ITEMS:
            break
    return out


async def live(config, root, require_news):
    key = os.environ.get("RADAR_AI_KEY")
    if not key:
        raise RuntimeError("Missing RADAR_AI_KEY")
    collector = SourceCollector(config, Console(), {"warning": "!", "fetch": ">", "detail": "-"})
    report = await collector.fetch(datetime.now(timezone.utc) - timedelta(hours=24))
    if report.all_failed or not report.outcomes:
        raise RuntimeError("All collection sources failed")
    items = candidates(report.items)
    if require_news and not items:
        raise RuntimeError("No live news: cannot validate AI integration")
    rows, calls = [], 0
    async with httpx.AsyncClient(timeout=120, follow_redirects=False) as client:
        for offset in range(0, len(items), BATCH):
            if calls >= MAX_CALLS:
                break
            batch = items[offset:offset+BATCH]
            calls += 1
            # Fixed free router; never pass paid fallbacks or plugins.
            response = await client.post(ENDPOINT, headers={"Authorization": "Bearer " + key}, json=payload(batch))
            if response.status_code != 200:
                raise RuntimeError(f"Free request stopped: HTTP {response.status_code}")
            rows.extend(decode(response.json(), batch))
    selected = select(rows)
    root.mkdir(parents=True, exist_ok=True)
    lines = ["# Cummins Daily Intelligence Brief", f"UTC: {datetime.now(timezone.utc).isoformat()}",
             f"来源状态: {report.status} | 原始: {report.total_fetched} | 候选: {len(items)} | AI 调用: {calls} | 精选: {len(selected)}",
             "仅基于公开 RSS 证据，未独立核实全文；分析与商业影响属于判断。"]
    for n, row in enumerate(selected, 1):
        lines.extend([f"## {n}. {row['title']} ({row['score']}/10)",
                      f"来源: {row['source']} | {row['date']} | {row['url']}",
                      f"**事实 (Facts):** {row['facts']}", f"**分析判断 (Analysis):** {row['analysis']}",
                      f"**潜在商业影响 (Business Impact):** {row['impact']}", f"**跟踪信号 (Watch):** {row['watch']}"])
    if not selected:
        lines.append("今日未筛选出符合重要性标准的信息。")
    (root / "brief.md").write_text("\n\n".join(lines), encoding="utf-8")
    print(f"Collection {report.status}; fetched {report.total_fetched}; free calls {calls}; selected {len(selected)}")


def self_test():
    assert payload([])["model"] == "openrouter/free"
    assert not {"plugins", "models"}.intersection(payload([]))
    assert len(select([{"score": 8, "event_key": str(i)} for i in range(30)])) == 15
    assert len(select([{"score": 8, "event_key": "same"}] * 20)) == 1
    try:
        decode({"usage": {"cost": 0.01}}, [])
    except RuntimeError:
        pass
    else:
        raise AssertionError("Nonzero cost was not rejected")
    print("Free route, report cap, dedup and cost guard validated")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--require-news", action="store_true")
    parser.add_argument("--data-dir", default="data/cummins-radar")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        config = prepare(Path(tmp), "openai", MODEL)
        validate(config)
        self_test()
        if args.live:
            asyncio.run(live(config, Path(args.data_dir), args.require_news))


if __name__ == "__main__":
    main()
