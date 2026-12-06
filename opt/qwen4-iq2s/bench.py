#!/usr/bin/env python3
"""Noise-controlled benchmark harness for Qwen4-35B-A3B-GSQ-RCO-IQ2_S on Arc 140T.

Runs a single loaded `inkling --serve` instance per config:
- Exclusive GPU lock (/tmp/inference-hillclimb.lock)
- Records power/clock environment before & after (flags env_changed)
- Unified-memory watchdog (DRM resident deduped by drm-client-id + RssAnon), cap 24 GiB
- 1 discarded warmup request + 6 diverse fixed prompts (median decode tok/s, real usage token count)
- 1 ~512-token prompt for XMX prefill tok/s
- Greedy SHA-256 output hash per prompt + loop detector
- Appends structured record to opt/qwen4-iq2s/ledger.jsonl
"""
import argparse, fcntl, glob, hashlib, json, os, re, signal, socket, statistics, subprocess, sys, threading, time, urllib.request

LOCK_PATH = "/tmp/inference-hillclimb.lock"
MODEL_GLOB = os.path.expanduser("~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/*-00001-of-00002.gguf")
BIN = os.path.abspath("target/release/inkling")
LEDGER = os.path.abspath("opt/qwen4-iq2s/ledger.jsonl")

PANEL = [
    ("code_py", "Write a concise Python function implementing a lock-free ring buffer index tracker with wrap-around arithmetic and briefly explain the memory ordering."),
    ("math", "Prove that the square root of 3 is irrational in clear, numbered steps."),
    ("systems", "Explain how Linux io_uring avoids syscall overhead compared to epoll and when O_DIRECT helps NVMe streaming."),
    ("prose", "Describe the engineering tradeoffs between sliding-window attention and full causal attention in long-context language models."),
    ("sql", "Write a PostgreSQL query using a window function to compute a 7-day rolling median revenue per region from table sales(region, day, amount)."),
    ("debug", "A Vulkan compute shader produces correct results for small inputs but corrupts memory on large grids. List the top four root causes and how to isolate each."),
]

PP512_TEXT = (
    "You are reviewing a systems architecture document. Read the notes carefully and answer in one sentence.\n\n"
    + "\n".join(
        f"Section {i}: In sparse Mixture-of-Experts transformers running on unified-memory integrated GPUs, "
        f"decode latency is governed by LPDDR5X read bandwidth across active dense projections, routed expert slices, "
        f"hyper-connection mixers, and sparse attention KV caches, whereas prompt prefill is governed by XMX FP16 "
        f"matrix throughput and workgroup tile efficiency."
        for i in range(1, 13)
    )
    + "\n\nSummarize the two hardware bottlenecks mentioned above in one sentence."
)


def read_file(path, default=""):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def env_state():
    ac = ""
    for p in ("/sys/class/power_supply/AC/online", "/sys/class/power_supply/ACAD/online", "/sys/class/power_supply/ADP0/online", "/sys/class/power_supply/ADP1/online"):
        v = read_file(p)
        if v:
            ac = v
            break
    prof = read_file("/sys/firmware/acpi/platform_profile", "unknown")
    gt_cur = ""
    gt_max = ""
    for g in glob.glob("/sys/class/drm/card*/device/tile0/gt0/freq0/cur_freq") + glob.glob("/sys/class/drm/card*/gt_cur_freq_mhz"):
        gt_cur = read_file(g)
        gt_max = read_file(g.replace("cur_freq", "max_freq"))
        if gt_cur:
            break
    return {"ac_online": ac, "platform_profile": prof, "gt_cur_mhz": gt_cur, "gt_max_mhz": gt_max}


def proc_mem_bytes(pid):
    anon = 0
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    anon = int(line.split()[1]) * 1024
                    break
    except OSError:
        return 0
    gpu = 0
    seen = set()
    fd_dir = f"/proc/{pid}/fdinfo"
    try:
        for fn in os.listdir(fd_dir):
            try:
                txt = open(os.path.join(fd_dir, fn)).read()
            except OSError:
                continue
            cid = None
            res_kb = 0
            for line in txt.splitlines():
                if line.startswith("drm-client-id:"):
                    cid = line.split(":", 1)[1].strip()
                elif line.startswith("drm-resident-"):
                    parts = line.split()
                    if len(parts) >= 2:
                        val = int(parts[1])
                        unit = parts[2] if len(parts) >= 3 else "KiB"
                        if unit.startswith("Mi"):
                            val *= 1024
                        elif unit.startswith("Gi"):
                            val *= 1024 * 1024
                        elif unit == "B":
                            val //= 1024
                        res_kb += val
            if cid is not None and cid not in seen:
                seen.add(cid)
                gpu += res_kb * 1024
    except OSError:
        pass
    return gpu + anon


class MemWatchdog:
    def __init__(self, pid, cap_gib=24.0, interval=0.5):
        self.pid = pid
        self.cap_bytes = int(cap_gib * (1024 ** 3))
        self.interval = interval
        self.peak_bytes = 0
        self.killed = False
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        while not self._stop.is_set():
            b = proc_mem_bytes(self.pid)
            if b > self.peak_bytes:
                self.peak_bytes = b
            if b > self.cap_bytes:
                self.killed = True
                try:
                    os.kill(self.pid, signal.SIGTERM)
                except OSError:
                    pass
                break
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        self._t.join(timeout=2.0)
        return self.peak_bytes / (1024 ** 3), self.killed


def check_looping(text):
    if len(text) < 96:
        return False
    tail = text[-120:]
    for k in (12, 20, 32):
        seg = tail[-k:]
        if tail.count(seg) >= 4:
            return True
    return False


def pick_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url, payload=None, timeout=180):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def http_sse(url, payload, timeout=240):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    content = []
    reasoning = []
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if (c or r) and ttft is None:
                    ttft = time.perf_counter() - t0
                if c:
                    content.append(c)
                if r:
                    reasoning.append(r)
    t_end = time.perf_counter() - t0
    return {
        "ttft_s": ttft if ttft is not None else t_end,
        "total_s": t_end,
        "text": "".join(content) + "".join(reasoning),
        "usage": usage or {},
    }


def parse_server_logs(log_text):
    """Parse inkling server per-request timing lines from stderr."""
    # Example: "chat: prompt 45 tok (cached 0) in 120.3 tok/s, gen 128 tok in 19.4 tok/s (finish=length)"
    rows = []
    for line in log_text.splitlines():
        m = re.search(
            r"prompt\s+(\d+)\s+tok\s+\(cached\s+(\d+)\)\s+([0-9.]+)\s+tok/s.*?gen\s+(\d+)\s+tok\s+([0-9.]+)\s+tok/s",
            line,
        )
        if not m:
            m = re.search(
                r"(\d+)\s+prompt\s+\((\d+)\s+cached\)\s+@\s+([0-9.]+)\s+t/s,\s+(\d+)\s+gen\s+@\s+([0-9.]+)\s+t/s",
                line,
            )
        if m:
            rows.append({
                "prompt_tok": int(m.group(1)),
                "cached_tok": int(m.group(2)),
                "pp_tps": float(m.group(3)),
                "gen_tok": int(m.group(4)),
                "gen_tps": float(m.group(5)),
                "raw": line.strip(),
            })
    return rows


def run_bench(name, extra_args, ctx, max_tokens, cap_gib, bin_path, skip_pp512=False):
    models = sorted(glob.glob(MODEL_GLOB))
    assert models, f"No model found matching {MODEL_GLOB}"
    model = models[0]
    port = pick_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [bin_path, "-m", model, "-c", str(ctx), "--serve", f"127.0.0.1:{port}"] + extra_args

    env_before = env_state()
    t_start = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    wd = MemWatchdog(p.pid, cap_gib)
    log_chunks = []

    def drain():
        if p.stdout:
            for line in p.stdout:
                log_chunks.append(line)

    t_log = threading.Thread(target=drain, daemon=True)
    t_log.start()

    ready_s = None
    try:
        for _ in range(360):
            if p.poll() is not None:
                break
            try:
                h = http_json(f"{base}/health", timeout=2)
                if h.get("status") == "ok":
                    ready_s = time.perf_counter() - t_start
                    break
            except Exception:
                time.sleep(0.25)
        if ready_s is None:
            t_log.join(timeout=2)
            raise RuntimeError("server failed to start:\n" + "".join(log_chunks)[-1200:])

        # 1 discarded warmup request (exercises both short prefill and decode/verify pipelines)
        _ = http_sse(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "[warmup] Say hello in five words."}],
            "reasoning_effort": "none", "temperature": 0, "max_tokens": 16, "stream": True,
            "stream_options": {"include_usage": True},
        })

        samples = []
        for pname, prompt in PANEL:
            r = http_sse(f"{base}/v1/chat/completions", {
                "messages": [{"role": "user", "content": f"[{pname}] {prompt}"}],
                "reasoning_effort": "none", "temperature": 0, "max_tokens": max_tokens, "stream": True,
                "stream_options": {"include_usage": True},
            })
            ctok = int(r["usage"].get("completion_tokens") or 0)
            ptok = int(r["usage"].get("prompt_tokens") or 0)
            gen_s = max(r["total_s"] - r["ttft_s"], 1e-6)
            # token 1 arrived at ttft_s; remaining (ctok - 1) tokens arrived in gen_s
            dec_tps = (ctok - 1) / gen_s if ctok > 1 else 0.0
            samples.append({
                "name": pname,
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "ttft_s": round(r["ttft_s"], 3),
                "total_s": round(r["total_s"], 3),
                "decode_tps": round(dec_tps, 2),
                "sha12": hashlib.sha256(r["text"].encode()).hexdigest()[:12],
                "looping": check_looping(r["text"]),
            })

        pp512 = None
        if not skip_pp512:
            # 1 warmup + 1 measured ~512-tok prefill
            r512 = http_sse(f"{base}/v1/chat/completions", {
                "messages": [{"role": "user", "content": PP512_TEXT}],
                "reasoning_effort": "none", "temperature": 0, "max_tokens": 8, "stream": True,
                "stream_options": {"include_usage": True},
            })
            p512 = int(r512["usage"].get("prompt_tokens") or 0)
            pp512 = {
                "prompt_tokens": p512,
                "ttft_s": round(r512["ttft_s"], 3),
                "pp_tps": round(p512 / max(r512["ttft_s"], 1e-6), 1),
            }
    finally:
        p.terminate()
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=5)
        t_log.join(timeout=2)
        peak_gib, killed = wd.stop()
        # Allow i915/xe DRM driver to release GEM BOs back to MemAvailable before next run.
        time.sleep(1.5)

    env_after = env_state()
    log_text = "".join(log_chunks)
    srv_rows = parse_server_logs(log_text)
    # Match server-reported exact gen_tps if parsed (skip warmup at index 0)
    srv_dec = [r["gen_tps"] for r in srv_rows[1:1 + len(PANEL)]] if len(srv_rows) >= 1 + len(PANEL) else []
    srv_pp512 = srv_rows[1 + len(PANEL)]["pp_tps"] if (not skip_pp512 and len(srv_rows) >= 2 + len(PANEL)) else None
    if pp512 and srv_pp512:
        pp512["srv_pp_tps"] = srv_pp512

    sse_dec = [s["decode_tps"] for s in samples]
    dec_for_med = srv_dec if len(srv_dec) == len(PANEL) else sse_dec
    for i, s in enumerate(samples):
        if i < len(srv_dec):
            s["srv_decode_tps"] = srv_dec[i]

    m_heap = re.search(r"Vulkan heap allocated ([0-9.]+) GiB", log_text)
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "name": name,
        "args": extra_args,
        "ctx": ctx,
        "max_tokens": max_tokens,
        "ready_s": round(ready_s, 2),
        "vulkan_heap_gib": float(m_heap.group(1)) if m_heap else None,
        "peak_gib": round(peak_gib, 3),
        "killed": killed,
        "median_decode_tps": round(statistics.median(dec_for_med), 2),
        "min_decode_tps": round(min(dec_for_med), 2),
        "max_decode_tps": round(max(dec_for_med), 2),
        "median_sse_tps": round(statistics.median(sse_dec), 2),
        "median_ttft_s": round(statistics.median([s["ttft_s"] for s in samples]), 3),
        "pp512": pp512,
        "any_looping": any(s["looping"] for s in samples),
        "hashes": {s["name"]: s["sha12"] for s in samples},
        "samples": samples,
        "env_before": env_before,
        "env_after": env_after,
        "env_changed": (
            env_before["ac_online"] != env_after["ac_online"]
            or env_before["platform_profile"] != env_after["platform_profile"]
        ),
    }
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--cap-gib", type=float, default=24.0)
    ap.add_argument("--bin", default=BIN)
    ap.add_argument("--skip-pp512", action="store_true")
    ap.add_argument("extra", nargs=argparse.REMAINDER)
    ns = ap.parse_args()
    extra = ns.extra
    if extra and extra[0] == "--":
        extra = extra[1:]

    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        rec = run_bench(ns.name, extra, ns.ctx, ns.max_tokens, ns.cap_gib, ns.bin, ns.skip_pp512)

    print(
        f"[{rec['name']}] median={rec['median_decode_tps']:.2f} tok/s "
        f"(min={rec['min_decode_tps']:.2f}, max={rec['max_decode_tps']:.2f}, sse={rec['median_sse_tps']:.2f}) "
        f"ttft={rec['median_ttft_s']:.3f}s "
        f"pp512={rec['pp512']['pp_tps'] if rec['pp512'] else 'skip'} tok/s "
        f"heap={rec['vulkan_heap_gib']} GiB peak={rec['peak_gib']:.2f} GiB "
        f"ready={rec['ready_s']}s env_chg={rec['env_changed']} loop={rec['any_looping']}"
    )
    print("  hashes:", " ".join(f"{k}:{v}" for k, v in rec["hashes"].items()))


if __name__ == "__main__":
    main()
