"""Example downstream consumer: subscribe to the feed and act on each new summary.

    pip install websockets
    python examples/ws_client.py ws://127.0.0.1:8000/ws?replay=3
"""

import asyncio
import json
import sys

import websockets


async def main(url: str):
    async for ws in websockets.connect(url):  # reconnects automatically
        try:
            async for raw in ws:
                ev = json.loads(raw)
                if ev["type"] == "summary.created":
                    s = ev["data"]
                    print(f"\n[{s['company']} {s.get('quarter')}] tone={s['sentiment']['label']}")
                    for line in s["tldr"]:
                        print("  -", line["text"])
                else:
                    print(ev["type"], ev.get("data", {}).get("uid", ""))
        except websockets.ConnectionClosed:
            continue


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "ws://127.0.0.1:8000/ws?replay=3"))
