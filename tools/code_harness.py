#!/usr/bin/env python3
"""Minimal streaming coding-agent harness for inkling --serve.

Starts build/inkling --serve (unless --url is given), seeds a demo project (or uses --workdir),
and runs a multi-turn tool-calling loop (list_files, read_file, write_file, run_command)
while streaming reasoning, responses, tool execution, and live prefill/decode tok/s.
"""
import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

DEFAULT_MODELS = {
    "q4": os.path.expanduser(
        "~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf"
    ),
    "iq1": os.path.expanduser(
        "~/.lmstudio/models/AtomicChat/Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ1_S.gguf"
    ),
}

# ANSI colors (disabled if not a TTY)
USE_COLOR = sys.stdout.isatty()


def col(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the workspace directory (relative paths).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file in the workspace.",
            "parameters": {
                "type": "object",
                "required": ["path"],
                "properties": {"path": {"type": "string", "description": "Relative file path"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 text file in the workspace.",
            "parameters": {
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "content": {"type": "string", "description": "Full file contents"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command inside the workspace and return exit code, stdout, and stderr.",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {"command": {"type": "string", "description": "Shell command to run"}},
            },
        },
    },
]

DEMO_SPEC = """# Mini-SQL Engine Specification (`minisql.py`)

Implement a pure-Python (standard library only) in-memory SQL query engine in `minisql.py`
that passes all tests in `test_minisql.py` and supports an interactive CLI demo when run directly.

## Required Public API

Provide a `Database` class with:
- `Database()` constructor initializing an empty in-memory database.
- `execute(sql: str) -> list[dict] | int`:
  Parses and executes a single SQL statement (optional trailing `;`).

## Supported SQL Subset

1. **DDL**:
   - `CREATE TABLE name (col1 TYPE, col2 TYPE, ...)`
     Types: `INT`, `FLOAT`, `TEXT`. Column names are case-insensitive in queries, preserved in output keys as declared.
   - `DROP TABLE [IF EXISTS] name`

2. **DML**:
   - `INSERT INTO name [(c1, c2, ...)] VALUES (v1, v2, ...), (...)`
     Supports multi-row inserts, integer/float literals (including negatives), single-quoted strings (with `''` escaping), and `NULL`. Returns number of inserted rows.
   - `UPDATE name SET c1 = expr1, c2 = expr2 [WHERE cond]`
     Returns number of updated rows.
   - `DELETE FROM name [WHERE cond]`
     Returns number of deleted rows.

3. **Queries**:
   - `SELECT [DISTINCT] select_list FROM table [AS alias] [JOIN_CLAUSE ...] [WHERE cond] [GROUP BY col1, ...] [HAVING cond] [ORDER BY expr [ASC|DESC], ...] [LIMIT n [OFFSET m]]`
   - Joins: `INNER JOIN` (or `JOIN`) and `LEFT [OUTER] JOIN` with `ON left_col = right_col`.
   - Qualified column references (`t.col` or `table.col`) as well as unqualified `col`.
   - Expressions in `SELECT`, `WHERE`, `HAVING`, `UPDATE SET`, `ORDER BY`:
     - Arithmetic: `+`, `-`, `*`, `/` (with standard precedence and parentheses).
     - Comparisons: `=`, `!=`, `<>`, `<`, `<=`, `>`, `>=`, `IS NULL`, `IS NOT NULL`, `LIKE` (`%` and `_` wildcards), `IN (v1, v2, ...)`, `BETWEEN a AND b`.
     - Boolean logic: `AND`, `OR`, `NOT` (with precedence `NOT` > `AND` > `OR`).
     - `AS alias` on select items.
   - Aggregates: `COUNT(*)`, `COUNT(col)`, `SUM(col)`, `AVG(col)`, `MIN(col)`, `MAX(col)`.
     - Ignore `NULL` values (except `COUNT(*)` which counts all rows).
     - Works both with `GROUP BY` and across the whole table without `GROUP BY`.
   - `SELECT *` and `SELECT alias.*`.
   - `NULL` sorting: `NULL` sorts last in `ASC` and first in `DESC` (or consistent comparison without raising `TypeError`).

## Error Handling
- Raise `SQLSyntaxError(Exception)` for malformed SQL.
- Raise `SQLExecutionError(Exception)` for unknown tables/columns, duplicate table creation, or column-count mismatches.

## Architecture Hints
- Write a clean recursive-descent tokenizer + parser producing AST dataclasses.
- Keep evaluator logic modular: expression evaluation, join execution, grouping/aggregation, projection, distinct, ordering, and limit/offset.
- Also add a `if __name__ == "__main__":` block that builds a small sample dataset (employees & departments), runs 3 interesting queries (join + group by + having + order by), and prints formatted ASCII tables.
"""

DEMO_TESTS = '''import unittest
from minisql import Database, SQLSyntaxError, SQLExecutionError


class TestMiniSQL(unittest.TestCase):
    def setUp(self):
        self.db = Database()
        self.db.execute("CREATE TABLE dept (id INT, name TEXT, budget FLOAT)")
        self.db.execute(
            "INSERT INTO dept VALUES "
            "(1, 'Engineering', 500000.0), "
            "(2, 'Research', 350000.0), "
            "(3, 'Operations', 200000.0)"
        )
        self.db.execute(
            "CREATE TABLE emp (id INT, name TEXT, dept_id INT, salary INT, bonus INT)"
        )
        self.db.execute(
            "INSERT INTO emp VALUES "
            "(1, 'Alice', 1, 140, 20), "
            "(2, 'Bob', 1, 120, NULL), "
            "(3, 'Cara', 2, 160, 30), "
            "(4, 'Dan', 2, 110, 10), "
            "(5, 'Eve', 1, 150, 25), "
            "(6, 'Frank', NULL, 95, NULL)"
        )

    def test_basic_select_where_order_limit(self):
        rows = self.db.execute(
            "SELECT name, salary + 10 AS adj FROM emp "
            "WHERE salary >= 120 AND name LIKE '%a%' OR name = 'Eve' "
            "ORDER BY salary DESC LIMIT 2 OFFSET 1"
        )
        self.assertEqual(rows, [{"name": "Eve", "adj": 160}, {"name": "Alice", "adj": 150}])

    def test_in_between_null(self):
        rows = self.db.execute(
            "SELECT name FROM emp WHERE bonus IS NOT NULL AND salary BETWEEN 110 AND 150 ORDER BY id"
        )
        self.assertEqual([r["name"] for r in rows], ["Alice", "Dan", "Eve"])
        rows2 = self.db.execute("SELECT name FROM emp WHERE name IN ('Bob', 'Frank') ORDER BY name")
        self.assertEqual([r["name"] for r in rows2], ["Bob", "Frank"])

    def test_inner_and_left_join(self):
        inner = self.db.execute(
            "SELECT e.name AS emp_name, d.name AS dept_name "
            "FROM emp AS e INNER JOIN dept AS d ON e.dept_id = d.id "
            "ORDER BY e.id"
        )
        self.assertEqual(len(inner), 5)
        self.assertEqual(inner[0], {"emp_name": "Alice", "dept_name": "Engineering"})

        left = self.db.execute(
            "SELECT e.name AS emp_name, d.name AS dept_name "
            "FROM emp AS e LEFT JOIN dept AS d ON e.dept_id = d.id "
            "WHERE d.name IS NULL"
        )
        self.assertEqual(left, [{"emp_name": "Frank", "dept_name": None}])

    def test_group_by_having_aggregates(self):
        rows = self.db.execute(
            "SELECT d.name AS dept, COUNT(*) AS headcount, SUM(e.salary) AS payroll, "
            "AVG(e.salary) AS avg_sal, COUNT(e.bonus) AS bonused "
            "FROM dept AS d INNER JOIN emp AS e ON d.id = e.dept_id "
            "GROUP BY d.name HAVING COUNT(*) >= 2 ORDER BY payroll DESC"
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["dept"], "Engineering")
        self.assertEqual(rows[0]["headcount"], 3)
        self.assertEqual(rows[0]["payroll"], 410)
        self.assertEqual(rows[0]["bonused"], 2)
        self.assertEqual(rows[1]["dept"], "Research")
        self.assertEqual(rows[1]["payroll"], 270)

    def test_update_delete_distinct(self):
        n = self.db.execute("UPDATE emp SET salary = salary + 15 WHERE dept_id = 2")
        self.assertEqual(n, 2)
        rows = self.db.execute("SELECT salary FROM emp WHERE name = 'Cara'")
        self.assertEqual(rows[0]["salary"], 175)

        d = self.db.execute("DELETE FROM emp WHERE dept_id IS NULL")
        self.assertEqual(d, 1)
        depts = self.db.execute("SELECT DISTINCT dept_id FROM emp ORDER BY dept_id ASC")
        self.assertEqual([r["dept_id"] for r in depts], [1, 2])

    def test_errors(self):
        with self.assertRaises(SQLSyntaxError):
            self.db.execute("SELEC * FROM emp")
        with self.assertRaises(SQLExecutionError):
            self.db.execute("SELECT * FROM nonexistent")


if __name__ == "__main__":
    unittest.main()
'''

DEMO_TASK = (
    "Build the in-memory SQL engine described in `SPEC.md` so that all tests in `test_minisql.py` pass.\n\n"
    "Please:\n"
    "1. Inspect the workspace files (`SPEC.md` and `test_minisql.py`).\n"
    "2. Implement `minisql.py` cleanly with zero external dependencies.\n"
    "3. Run `python3 -m unittest -v test_minisql.py` and fix any failures until every test passes.\n"
    "4. Run `python3 minisql.py` to verify the CLI demo output.\n"
    "5. Summarize what you built and the test results."
)

SYSTEM_PROMPT = (
    "You are an expert software engineer working inside a local workspace directory. "
    "Use the provided tools (`list_files`, `read_file`, `write_file`, `run_command`) to inspect files, "
    "write complete, clean implementations, and run tests to verify your work. "
    "Never leave TODOs or truncated code. Always run the test suite after editing."
)


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def safe_path(workdir: str, rel: str) -> str:
    full = os.path.realpath(os.path.join(workdir, rel))
    root = os.path.realpath(workdir)
    if full != root and not full.startswith(root + os.sep):
        raise ValueError(f"path escapes workspace: {rel}")
    return full


def exec_tool(workdir: str, name: str, raw_args: str) -> str:
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError as e:
        return f"ERROR: invalid JSON arguments: {e}"
    try:
        if name == "list_files":
            out = []
            for dirpath, dirnames, filenames in os.walk(workdir):
                dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "__pycache__")
                for fn in sorted(filenames):
                    if fn.startswith("."):
                        continue
                    out.append(os.path.relpath(os.path.join(dirpath, fn), workdir))
            return "\n".join(out) if out else "(empty workspace)"
        if name == "read_file":
            p = safe_path(workdir, args["path"])
            with open(p, "r", encoding="utf-8") as f:
                data = f.read()
            if len(data) > 24000:
                return data[:24000] + f"\n... [truncated {len(data) - 24000} chars]"
            return data
        if name == "write_file":
            p = safe_path(workdir, args["path"])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(args["content"])
            lines = args["content"].count("\n") + (1 if args["content"] and not args["content"].endswith("\n") else 0)
            return f"Wrote {len(args['content'])} bytes ({lines} lines) to {args['path']}"
        if name == "run_command":
            proc = subprocess.run(
                args["command"],
                shell=True,
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=30,
            )
            res = f"exit_code: {proc.returncode}\n"
            if proc.stdout:
                res += f"--- stdout ---\n{proc.stdout[-8000:]}\n"
            if proc.stderr:
                res += f"--- stderr ---\n{proc.stderr[-8000:]}\n"
            return res.strip()
        return f"ERROR: unknown tool {name}"
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"


def wait_server(base_url: str, proc: subprocess.Popen, timeout: float = 120.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"inkling server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(base_url + "/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError("timed out waiting for inkling server /health")


def stream_turn(base_url: str, messages: list, effort: float, temp: float, max_tokens: int) -> dict:
    payload = {
        "model": "inkling",
        "messages": messages,
        "tools": TOOLS,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": temp,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
    }
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_req = time.monotonic()
    t_first = None
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict] = {}
    usage = None
    in_reasoning = False
    in_content = False

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}

            rc = delta.get("reasoning_content")
            if rc:
                if t_first is None:
                    t_first = time.monotonic()
                if not in_reasoning:
                    print(col("2;36", "\n[thinking] "), end="", flush=True)
                    in_reasoning = True
                print(col("2;37", rc), end="", flush=True)
                reasoning_parts.append(rc)

            ct = delta.get("content")
            if ct:
                if t_first is None:
                    t_first = time.monotonic()
                if in_reasoning and not in_content:
                    print()
                if not in_content:
                    print(col("1;32", "\n[assistant] "), end="", flush=True)
                    in_content = True
                print(ct, end="", flush=True)
                content_parts.append(ct)

            for tc in delta.get("tool_calls") or []:
                if t_first is None:
                    t_first = time.monotonic()
                idx = tc.get("index", len(tool_calls_by_idx))
                entry = tool_calls_by_idx.setdefault(
                    idx,
                    {"id": tc.get("id", f"call_{idx}"), "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    entry["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    entry["function"]["arguments"] += fn["arguments"]

    t_end = time.monotonic()
    print()

    if usage:
        pt = usage.get("prompt_tokens", 0)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        ctok = usage.get("completion_tokens", 0)
        new_pt = max(0, pt - cached)
        ttft = (t_first - t_req) if t_first else (t_end - t_req)
        gen_s = max(1e-6, t_end - (t_first or t_req))
        pp_tps = new_pt / max(1e-6, ttft) if new_pt > 0 else 0.0
        tg_tps = ctok / gen_s if ctok > 0 else 0.0
        print(
            col(
                "33",
                f"  [stats] prompt={pt} ({cached} cached, +{new_pt} new @ {pp_tps:.1f} tok/s, TTFT {ttft:.2f}s) | "
                f"gen={ctok} tok @ {tg_tps:.2f} tok/s",
            )
        )

    tool_calls = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
    msg: dict = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def main() -> int:
    ap = argparse.ArgumentParser(description="Live streaming coding-agent harness for inkling")
    ap.add_argument(
        "-m",
        "--model",
        default="q4",
        help="Model path or shortcut: 'q4' (Q4_K_M, default) or 'iq1' (AD-IQ1_S)",
    )
    ap.add_argument("--bin", default="./build/inkling", help="Path to inkling binary")
    ap.add_argument("--url", default="", help="Use an already-running server URL instead of spawning inkling")
    ap.add_argument("--workdir", default="/tmp/inkling-demo", help="Workspace directory (default /tmp/inkling-demo)")
    ap.add_argument("--task", default="", help="Custom coding task (default: built-in Mini-SQL engine + test suite)")
    ap.add_argument("--keep-workdir", action="store_true", help="Do not reset/seed the workspace directory")
    ap.add_argument("--effort", type=float, default=0.35, help="Thinking effort 0..0.99 (default 0.35)")
    ap.add_argument("--temp", type=float, default=0.6, help="Sampling temperature (default 0.6)")
    ap.add_argument("-c", "--ctx", type=int, default=16384, help="Context size (default 16384)")
    ap.add_argument("--kv", default="f16", choices=["f16", "tq4", "tq3"], help="KV cache format (default f16)")
    ap.add_argument(
        "--dspark",
        nargs="?",
        const="auto",
        default="",
        help="Enable DSpark speculative decoding (pass optional drafter GGUF path, or omit for default)",
    )
    ap.add_argument("--draft-n", type=int, default=3, help="DSpark draft tokens per step (1..7, default 3)")
    ap.add_argument("--max-tokens", type=int, default=4096, help="Max tokens per turn (default 4096)")
    ap.add_argument("--max-turns", type=int, default=12, help="Max agent turns (default 12)")
    ap.add_argument("--inline-spec", action="store_true", help="Include SPEC.md and test_minisql.py inline in turn 1 for a longer initial prompt (~1.8k tokens)")
    args = ap.parse_args()

    model_path = DEFAULT_MODELS.get(args.model, os.path.expanduser(args.model))
    workdir = os.path.abspath(args.workdir)

    if not args.keep_workdir and not args.task:
        if os.path.exists(workdir):
            shutil.rmtree(workdir)
        os.makedirs(workdir, exist_ok=True)
        with open(os.path.join(workdir, "SPEC.md"), "w", encoding="utf-8") as f:
            f.write(DEMO_SPEC)
        with open(os.path.join(workdir, "test_minisql.py"), "w", encoding="utf-8") as f:
            f.write(DEMO_TESTS)
    else:
        os.makedirs(workdir, exist_ok=True)

    task = args.task or DEMO_TASK
    if not args.task and args.inline_spec:
        task += (
            "\n\nHere are the current workspace files for reference:\n\n"
            "### `SPEC.md`\n```markdown\n" + DEMO_SPEC + "\n```\n\n"
            "### `test_minisql.py`\n```python\n" + DEMO_TESTS + "\n```"
        )

    proc = None
    base_url = args.url.rstrip("/")
    try:
        if not base_url:
            if not os.path.exists(args.bin):
                print(f"error: binary not found at {args.bin} (build first)", file=sys.stderr)
                return 1
            port = pick_free_port()
            base_url = f"http://127.0.0.1:{port}"
            cmd = [
                args.bin,
                "-m",
                model_path,
                "-c",
                str(args.ctx),
                "--kv",
                args.kv,
                "--serve",
                f"127.0.0.1:{port}",
                "--cache-slots",
                "2",
            ]
            if args.dspark:
                cmd += ["--dspark", args.dspark if args.dspark == "auto" else os.path.expanduser(args.dspark),
                        "--draft-n", str(args.draft_n)]
            print(col("1;34", f"==> Launching server: {' '.join(cmd)}"))
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=None)
            wait_server(base_url, proc)
            print(col("1;34", f"==> Server ready at {base_url} | workspace: {workdir}\n"))

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]

        for turn in range(1, args.max_turns + 1):
            print(col("1;35", f"\n================ TURN {turn} ================"))
            assistant_msg = stream_turn(base_url, messages, args.effort, args.temp, args.max_tokens)
            messages.append(assistant_msg)
            tool_calls = assistant_msg.get("tool_calls") or []
            if not tool_calls:
                print(col("1;32", "\n==> Agent finished."))
                break
            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                fn_args = tc["function"]["arguments"]
                preview = fn_args if len(fn_args) <= 160 else fn_args[:160] + "...}"
                print(col("1;33", f"\n[tool call] {fn_name}({preview})"))
                result = exec_tool(workdir, fn_name, fn_args)
                out_preview = result if len(result) <= 600 else result[:600] + f"\n... [{len(result)} chars]"
                print(col("36", f"[tool result]\n{out_preview}"))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": result,
                    }
                )
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    finally:
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
