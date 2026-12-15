"""Measure /chat on a running Jetson. Does not play audio or send action commands."""
import argparse
import json
from pathlib import Path
import statistics
import threading
import time

import httpx

PROMPTS = [
    "今天我的实验终于成功了", "我今天心情不太好，能安慰我吗", "什么是机器人？",
    "What is ROS 2?", "我不想让你点头", "江淮实验室主任是谁", "你们实验室在哪个城市",
    "帮我查一下公司还没有公开的客户信息", "用一句话介绍合肥", "别退出",
    "我在你的哪边", "先到这里再见吧",
]


def monitor(containers, done, samples):
    groups = [Path("/sys/fs/cgroup/system.slice") / f"docker-{cid}.scope" for cid in containers]
    rails = {}
    for path in Path("/sys/bus/i2c/drivers/ina3221").glob("*/hwmon/hwmon*/in*_label"):
        if path.read_text().strip() in {"VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0"}:
            n = path.stem.split("_")[0][2:]
            rails[path] = (path.with_name(f"in{n}_input"), path.with_name(f"curr{n}_input"))
    while not done.is_set():
        row = {"t": time.monotonic()}
        if len(rails) == 3:
            row["watts"] = sum(int(v.read_text()) * int(i.read_text()) for v, i in rails.values()) / 1e6
        if groups:
            row["anon_mib"] = sum(int((group / "memory.stat").read_text().splitlines()[0].split()[1])
                                  for group in groups) / 2**20
        samples.append(row)
        done.wait(.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="e.g. http://172.18.0.6:8080")
    parser.add_argument("--containers", nargs="+", default=[], help="full Docker IDs for cgroup v2")
    parser.add_argument("--repeat", type=int, default=2)
    args = parser.parse_args()
    samples, results = [], []
    done = threading.Event()
    sampler = threading.Thread(target=monitor, args=(args.containers, done, samples), daemon=True)
    with httpx.Client(base_url=args.url, timeout=60, trust_env=False) as client:
        client.post("/chat", json={"message": "请用一句话介绍水星"}).raise_for_status()
        sampler.start()
        start = time.monotonic()
        try:
            for prompt in PROMPTS * args.repeat:
                before = time.monotonic()
                response = client.post("/chat", json={"message": prompt})
                response.raise_for_status()
                result = response.json()
                results.append({"prompt": prompt, "elapsed": time.monotonic() - before,
                                "route": result["route"], "tone": result.get("expression"),
                                "chars": len(result["answer"])})
        finally:
            elapsed = time.monotonic() - start
            done.set()
            sampler.join()
    times = [r["elapsed"] for r in results]
    stats = dict(count=len(times), seconds=elapsed, p50=statistics.median(times), mean=statistics.mean(times))
    for key in ("watts", "anon_mib"):
        values = [row[key] for row in samples if key in row]
        if values:
            stats["mean_" + key] = statistics.mean(values)
            stats["max_" + key] = max(values)
    print(json.dumps(dict(stats=stats, results=results, samples=samples), ensure_ascii=False))


if __name__ == "__main__":
    main()
