#!/usr/bin/env python3
"""Controlled benchmark harness for inkling (CLI + HTTP server) on unified-memory Arc 140T.

Enforces inference-optimisation ground rules:
- Exclusive GPU lock (/tmp/inference-hillclimb.lock)
- Records power/clock environment before & after (flags env_changed)
- Unified-memory watchdog (DRM resident deduplicated by drm-client-id + process RssAnon), cap 24 GiB
- Real token counts from server usage stats (never SSE chunk count)
- Fixed seeded 6-prompt natural-text panel + cold/warm TTFT + output sanity check
- Appends structured record to opt/ledger.jsonl
"""
import argparse, fcntl, json, os, re, signal, socket, statistics, subprocess, sys, threading, time, urllib.request

LOCK_PATH = "/tmp/inference-hillclimb.lock"
MODEL_IQ1S = os.path.expanduser("~/.lmstudio/models/AtomicChat/Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ1_S.gguf")
DRAFTER_2DSD = os.path.expanduser("~/.cache/huggingface/hub/models--minseo25--2dsd-inkling-2-mini-varloop-dspark-drafter/snapshots/57f09bbe7bc67a1643f541a7e568de34f65b5762")
BIN = os.path.abspath("target/release/inkling")

PANEL = [
    ("code_py", "Write a concise Python function implementing a lock-free ring buffer index tracker with wrap-around arithmetic and briefly explain the memory ordering."),
    ("math", "Prove that the square root of 3 is irrational in clear, numbered steps."),
    ("systems", "Explain how Linux io_uring avoids syscall overhead compared to epoll and when O_DIRECT helps NVMe streaming."),
    ("prose", "Describe the engineering tradeoffs between sliding-window attention and full causal attention in long-context language models."),
    ("sql", "Write a PostgreSQL query using a window function to compute a 7-day rolling median revenue per region from table sales(region, day, amount)."),
    ("debug", "A Vulkan compute shader produces correct results for small inputs but corrupts memory on large grids. List the top four root causes and how to isolate each."),
]


def read_file(path, default=""):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def env_state():
    ac = (
        read_file("/sys/class/power_supply/ACAD/online")
        or read_file("/sys/class/power_supply/AC/online")
        or read_file("/sys/class/power_supply/ADP1/online")
        or read_file("/sys/class/power_supply/AC0/online")
        or "?"
    )
    prof = read_file("/sys/firmware/acpi/platform_profile", "?")
    gt_cur = read_file("/sys/class/drm/card1/gt_cur_freq_mhz", "?")
    gt_max = read_file("/sys/class/drm/card1/gt_max_freq_mhz", "?")
    return {"ac_online": ac, "platform_profile": prof, "gt_cur_mhz": gt_cur, "gt_max_mhz": gt_max}


def proc_mem_bytes(pid):
    """Unified memory footprint: DRM resident (deduped by drm-client-id) + RssAnon."""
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
    """Flag degenerate repeating 24-char shingles."""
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


def http_sse(url, payload, timeout=180):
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


def run_cli_bench(extra_args, pp, tg, ctx, cap_gib):
    cmd = [BIN, "-m", MODEL_IQ1S, "-c", str(ctx), "--bench", "--pp", str(pp), "--tg", str(tg)] + extra_args
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    wd = MemWatchdog(p.pid, cap_gib)
    out, _ = p.communicate(timeout=300)
    peak_gib, killed = wd.stop()
    wall = time.perf_counter() - t0
    res = {"rc": p.returncode, "wall_s": round(wall, 3), "peak_gib": round(peak_gib, 3), "killed": killed}
    m_load = re.search(r"loaded in ([0-9.]+) s", out)
    if m_load:
        res["load_s"] = float(m_load.group(1))
    m_pp = re.search(r"pp\d+:\s+([0-9.]+)\s+tok/s", out)
    if m_pp:
        res["pp_tps"] = float(m_pp.group(1))
    m_tg = re.search(r"tg\d+:\s+([0-9.]+)\s+tok/s\s+\(([0-9.]+)\s+ms/token", out)
    if m_tg:
        res["tg_tps"] = float(m_tg.group(1))
        res["tg_ms"] = float(m_tg.group(2))
    m_2dsd = re.search(r"2dsd\([^)]*\):\s+([0-9.]+)\s+tok/s\s+\(([0-9.]+)\s+ms/token,\s+S=([0-9.]+)x,\s+([0-9.]+)\s+cells/call", out)
    if m_2dsd:
        res["tg_tps"] = float(m_2dsd.group(1))
        res["tg_ms"] = float(m_2dsd.group(2))
        res["S"] = float(m_2dsd.group(3))
        res["cells_per_call"] = float(m_2dsd.group(4))

    m_brk = re.search(r"per token:\s+(.+)", out)
    if m_brk:
        res["breakdown"] = m_brk.group(1).strip()
    m_2brk = re.search(r"time:\s+(.+)", out)
    if m_2brk:
        res["twodsd_time"] = m_2brk.group(1).strip()
    if p.returncode != 0:
        res["tail"] = out[-600:]
    return res

def run_cli_panel(extra_args, ctx, max_tokens, cap_gib):
    """Run the 6 natural-text prompts via CLI (for modes like --2dsd not yet wired to --serve)."""
    samples = []
    peak_max = 0.0
    any_killed = False
    for name, prompt in PANEL:
        cmd = [
            BIN, "-m", MODEL_IQ1S, "-c", str(ctx),
            "-p", prompt, "--effort", "0", "--temp", "0", "-n", str(max_tokens),
        ] + extra_args
        t0 = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        wd = MemWatchdog(p.pid, cap_gib)
        out, _ = p.communicate(timeout=240)
        peak_gib, killed = wd.stop()
        peak_max = max(peak_max, peak_gib)
        any_killed = any_killed or killed
        m = re.search(
            r"\[prompt (\d+) tok, ([0-9.]+) tok/s \| gen (\d+) tok, ([0-9.]+) tok/s(?: \(([^)]+)\))?\]",
            out,
        )
        dec_tps = float(m.group(4)) if m else 0.0
        pp_tps = float(m.group(2)) if m else 0.0
        ctok = int(m.group(3)) if m else 0
        ptok = int(m.group(1)) if m else 0
        extra_info = m.group(5) if (m and m.group(5)) else ""
        m_s = re.search(r"S=([0-9.]+)x", extra_info)
        m_c = re.search(r"([0-9.]+) cells/call", extra_info)
        gen_text = ""
        idx = out.find("<|message_model|>")
        if idx >= 0:
            end = out.find("\n[prompt ", idx)
            gen_text = out[idx:end if end >= 0 else None]
        samples.append({
            "name": name,
            "rc": p.returncode,
            "prompt_tokens": ptok,
            "pp_tps": pp_tps,
            "completion_tokens": ctok,
            "decode_tps": dec_tps,
            "S": float(m_s.group(1)) if m_s else None,
            "cells_per_call": float(m_c.group(1)) if m_c else None,
            "info": extra_info,
            "looping": check_looping(gen_text),
            "wall_s": round(time.perf_counter() - t0, 2),
        })
    dec_list = [s["decode_tps"] for s in samples if s["decode_tps"] > 0]
    s_list = [s["S"] for s in samples if s["S"] is not None]
    c_list = [s["cells_per_call"] for s in samples if s["cells_per_call"] is not None]
    return {
        "peak_gib": round(peak_max, 3),
        "killed": any_killed,
        "median_decode_tps": round(statistics.median(dec_list), 2) if dec_list else 0.0,
        "min_decode_tps": round(min(dec_list), 2) if dec_list else 0.0,
        "max_decode_tps": round(max(dec_list), 2) if dec_list else 0.0,
        "median_S": round(statistics.median(s_list), 2) if s_list else None,
        "median_cells_per_call": round(statistics.median(c_list), 2) if c_list else None,
        "any_looping": any(s["looping"] for s in samples),
        "samples": samples,
    }

def run_server_panel(extra_args, ctx, max_tokens, cap_gib, run_tag):
    port = pick_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [BIN, "-m", MODEL_IQ1S, "-c", str(ctx), "--serve", f"127.0.0.1:{port}"] + extra_args
    t_start = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    wd = MemWatchdog(p.pid, cap_gib)
    ready_s = None
    try:
        for _ in range(240):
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
            out = p.stdout.read() if p.stdout else ""
            raise RuntimeError(f"server failed to start: {out[-600:]}")

        samples = []
        # 1 warm-up discarded request (cold JIT/first-request exclusion)
        _ = http_sse(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": f"[{run_tag}-warm] Say hello in five words."}],
            "reasoning_effort": "none", "temperature": 0, "max_tokens": 16, "stream": True,
            "stream_options": {"include_usage": True},
        })

        for name, prompt in PANEL:
            # Unique prefix so prefix cache never hits during cold panel
            unique_prompt = f"[run={run_tag}:{name}] {prompt}"
            r = http_sse(f"{base}/v1/chat/completions", {
                "messages": [{"role": "user", "content": unique_prompt}],
                "reasoning_effort": "none", "temperature": 0, "max_tokens": max_tokens, "stream": True,
                "stream_options": {"include_usage": True},
            })
            u = r["usage"]
            ctok = u.get("completion_tokens", 0)
            ptok = u.get("prompt_tokens", 0)
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            dec_s = max(r["total_s"] - r["ttft_s"], 1e-6)
            dec_tps = (ctok - 1) / dec_s if ctok > 1 else 0.0
            samples.append({
                "name": name,
                "prompt_tokens": ptok,
                "cached_tokens": cached,
                "completion_tokens": ctok,
                "ttft_ms": round(r["ttft_s"] * 1000, 1),
                "decode_tps": round(dec_tps, 2),
                "looping": check_looping(r["text"]),
                "sample_head": r["text"][:80],
            })

        # Warm prefix-cache check: resend prompt 0 with a tiny follow-up
        cache_prompt = f"[run={run_tag}:cache] " + ("Systems engineering context block for prefix cache verification. " * 40)
        r_cold = http_sse(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": cache_prompt + "Summarize in one sentence."}],
            "reasoning_effort": "none", "temperature": 0, "max_tokens": 24, "stream": True,
            "stream_options": {"include_usage": True},
        })
        r_warm = http_sse(f"{base}/v1/chat/completions", {
            "messages": [
                {"role": "user", "content": cache_prompt + "Summarize in one sentence."},
                {"role": "assistant", "content": r_cold["text"][:80] or "OK."},
                {"role": "user", "content": "Give one keyword."},
            ],
            "reasoning_effort": "none", "temperature": 0, "max_tokens": 12, "stream": True,
            "stream_options": {"include_usage": True},
        })
        cold_cached = ((r_cold["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        warm_cached = ((r_warm["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    finally:
        # Clean graceful shutdown (never force-kill mid-batch)
        p.send_signal(signal.SIGINT)
        try:
            out, _ = p.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            p.terminate()
            out, _ = p.communicate(timeout=5)
        peak_gib, killed = wd.stop()

    dec_list = [s["decode_tps"] for s in samples if s["completion_tokens"] > 1]
    ttft_list = [s["ttft_ms"] for s in samples]
    load_s = None
    m_load = re.search(r"loaded in ([0-9.]+) s", out)
    if m_load:
        load_s = float(m_load.group(1))
    warm_s = None
    m_warm = re.search(r"warming up\.\.\.\s*done in ([0-9.]+) s", out)
    if m_warm:
        warm_s = float(m_warm.group(1))

    return {
        "ready_s": round(ready_s, 3),
        "load_s": load_s,
        "warmup_s": warm_s,
        "peak_gib": round(peak_gib, 3),
        "killed": killed,
        "median_decode_tps": round(statistics.median(dec_list), 2) if dec_list else 0.0,
        "min_decode_tps": round(min(dec_list), 2) if dec_list else 0.0,
        "max_decode_tps": round(max(dec_list), 2) if dec_list else 0.0,
        "median_ttft_ms": round(statistics.median(ttft_list), 1) if ttft_list else 0.0,
        "any_looping": any(s["looping"] for s in samples),
        "cache_cold_ttft_ms": round(r_cold["ttft_s"] * 1000, 1),
        "cache_warm_ttft_ms": round(r_warm["ttft_s"] * 1000, 1),
        "cache_cold_tokens": cold_cached,
        "cache_warm_tokens": warm_cached,
        "samples": samples,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="Path to JSON config")
    ap.add_argument("--ledger", default="opt/ledger.jsonl")
    args = ap.parse_args()

    cfg = json.load(open(args.config))
    os.makedirs(os.path.dirname(args.ledger), exist_ok=True)

    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        env0 = env_state()
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "name": cfg["name"],
            "config": cfg,
            "env_before": env0,
        }
        ctx = cfg.get("ctx", 32000)
        cap = cfg.get("mem_cap_gib", 24.0)
        extra = [str(x).replace("$DRAFTER_2DSD", DRAFTER_2DSD) for x in cfg.get("args", [])]

        if cfg.get("bench_pp"):
            record["bench"] = {}
            for pp in cfg["bench_pp"]:
                tg = cfg.get("bench_tg", 32)
                record["bench"][f"pp{pp}"] = run_cli_bench(extra, pp, tg, ctx, cap)

        if cfg.get("server_panel", False):
            record["server"] = run_server_panel(
                extra, ctx, cfg.get("max_tokens", 96), cap, f"{cfg['name']}-{int(time.time())}"
            )

        if cfg.get("cli_panel", False):
            record["cli_panel"] = run_cli_panel(extra, ctx, cfg.get("max_tokens", 96), cap)
        env1 = env_state()
        record["env_after"] = env1
        record["env_changed"] = (
            env0["ac_online"] != env1["ac_online"]
            or env0["platform_profile"] != env1["platform_profile"]
        )

        with open(args.ledger, "a") as f:
            f.write(json.dumps(record) + "\n")

        print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
