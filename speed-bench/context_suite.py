#!/usr/bin/env python3
"""Run a full context/prompt-length suite over several GGUFs, unattended.

One job is one fresh ds4-bench or ds4 process, run strictly one at a time.
Results are appended to results.jsonl as soon as a job ends, so an interrupted
suite keeps what it measured and a rerun with the same --out skips finished
jobs. Jobs run in priority order; none starts after --deadline-min.

  sweep    one session grown to 128K, measuring each newly added interval
  cold     fresh process and session, whole prompt in one go
  text     cold 8K prompts of different kinds (code, English)
  recall   three codes hidden in a long text, asked for at the end
  mtp      real chat replies with and without the built-in predictor
  variant  shorter sweeps of the other quantizations on disk
"""

import argparse
import csv
import io
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PROSE = REPO / "speed-bench/promessi_sposi.txt"
CTX_MAX = 131072
CTX_ALLOC = CTX_MAX + 512
COLD = [128, 512, 1024, 2048, 4096, 8192, 16384, 32768, 49152, 65536, 98304, 131072]

MODELS = {
    "qwen4": {
        "file": "Qwen4-35B-A3B-Q4_K-Routed-Q8-Dense.gguf",
        "args": [], "mtp": True,
    },
    "nemochonk": {
        "file": "NemoChonk-Nano-95B-A7B-Preview-Q4K-MXFP4.gguf",
        "args": ["--ssd-streaming"], "mtp": True,
    },
    "nemochonk-flash": {
        "file": "NemoChonk-Flash-422B-A24B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf",
        "args": ["--ssd-streaming"], "mtp": True,
    },
    "deepseek": {
        "file": "DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf",
        "args": ["--ssd-streaming"], "mtp": False,
    },
}

VARIANTS = [
    ("nemochonk-q2k-ram", "NemoChonk-Nano-95B-A7B-Preview-Q8_0-Q2K.gguf", []),
    ("nemochonk-q2k-ssd", "NemoChonk-Nano-95B-A7B-Preview-Q8_0-Q2K.gguf", ["--ssd-streaming"]),
    ("nemochonk-mxfp4-ssd", "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf", ["--ssd-streaming"]),
    ("nemochonk-mxfp4-q2k-ssd", "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-Q2_K.gguf", ["--ssd-streaming"]),
    ("qwen4-bf16dense-ram", "Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf", []),
]

NEEDLES = [(0.10, "Aldo", "47291"), (0.50, "Berta", "80536"), (0.90, "Carlo", "16874")]
QUESTION = ("\n\nNel testo qui sopra sono nascosti tre codici di magazzino, uno per Aldo, uno per "
            "Berta e uno per Carlo. Scrivi solo tre righe nel formato Nome=codice.\n")
CHAT = {
    "spiegazione": "In tre paragrafi, spiega perché un B-tree riduce il numero di letture da disco. "
                   "Includi un esempio numerico.",
    "codice": "Write a C function that parses an IPv4 address string into a uint32_t, rejecting "
              "malformed input, followed by a small test main.",
}


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def machine_state():
    swap = re.search(r"used = ([\d.]+)M", sh("sysctl", "-n", "vm.swapusage"))
    free = re.search(r"free percentage: (\d+)", sh("memory_pressure", "-Q"))
    therm = sh("pmset", "-g", "therm")
    return {
        "swap_mb": float(swap.group(1)) if swap else None,
        "mem_free_pct": int(free.group(1)) if free else None,
        "load1": os.getloadavg()[0],
        "thermal": re.findall(r"(\w+_Limit)\s*=\s*(\d+)", therm),
        "on_ac": "AC Power" in sh("pmset", "-g", "batt"),
    }


def bench(bins, model, args, start, end, gen, step, *, prompt=PROSE, alloc=None, env=None):
    cmd = [str(bins / "ds4-bench"), "-m", str(model), *args, "--prompt-file", str(prompt),
           "--ctx-start", str(start), "--ctx-max", str(end), *step,
           "--ctx-alloc", str(alloc or CTX_ALLOC), "--gen-tokens", str(gen)]
    return {"tool": "bench", "cmd": cmd, "env": env or {}, "bins": str(bins)}


def chat(bins, model, args, prompt, n, ctx):
    cmd = [str(bins / "ds4"), "-m", str(model), *args, "--ctx", str(ctx), "--nothink", "--temp", "0",
           "--presence-penalty", "0", "-n", str(n), "--prompt-file", str(prompt)]
    return {"tool": "chat", "cmd": cmd, "env": {}, "bins": str(bins)}


def recall_prompt(path, chars):
    text = PROSE.read_text(encoding="utf-8")[:chars]
    out, last = [], 0
    for depth, name, code in NEEDLES:
        at = text.find("\n", int(len(text) * depth))
        out += [text[last:at], f"\n\nIl codice di magazzino di {name} è {code}.\n"]
        last = at
    path.write_text("".join(out + [text[last:], QUESTION]), encoding="utf-8")


def build_jobs(names, gguf_dir, out, builds):
    core, extra, last = [], [], []
    env = {"DS4_BENCH_FORCE_SNAPSHOT": "1"}  # replaying 128K prefixes would take hours
    prompts = out / "prompts"
    prompts.mkdir(exist_ok=True)
    for key, text in CHAT.items():
        (prompts / f"chat-{key}.txt").write_text(text, encoding="utf-8")
    for name in names:
        m = MODELS[name]
        path, args = gguf_dir / m["file"], m["args"]
        bins = builds.get(name, REPO)

        def add(where, kind, tag, job, **meta):
            where.append({"id": f"{name}/{kind}/{tag}", "model": name, "gguf": path.name,
                          "kind": kind, "streaming": "--ssd-streaming" in args, **meta, **job})

        # The last frontier needs no restore, so a single cold length never snapshots.
        for n in COLD:
            if name == "deepseek" and n in (49152, 98304, 131072):
                continue  # the sweep and the recall runs cover these lengths
            add(core, "cold", f"{n}-r1", bench(bins, path, args, n, n, 128, [], env=env), length=n)
        add(core, "sweep", "8k", bench(bins, path, args, 8192, CTX_MAX, 128,
                                       ["--step-incr", "8192"], env=env))
        for tokens in (8192, 32768, 65536, 124000):
            f = prompts / f"recall-{name}-{tokens}.txt"
            chars = tokens * 3
            for _ in range(4):  # prose density varies, so converge on the real count
                recall_prompt(f, chars)
                actual = count_tokens(bins, path, f)
                chars = int(chars * tokens / actual)
            add(core, "recall", str(tokens), chat(bins, path, args, f, 400, CTX_ALLOC), length=actual)
        for tag, src in (("code", REPO / "ds4_server.c"),
                         ("english", REPO / "tests/long_context_story_prompt.txt")):
            add(core, "text", tag, bench(bins, path, args, 8192, 8192, 128, [], prompt=src, env=env), length=8192)
        if m["mtp"]:
            for key in CHAT:
                for mode, flag in (("plain", []), ("mtp", ["--mtp", "--mtp-timing"])):
                    add(core, "mtp", f"{key}-{mode}",
                        chat(bins, path, args + flag, prompts / f"chat-{key}.txt", 256, 8192))
        for rep in (2, 3):
            for n in (128, 512, 1024, 2048, 4096, 8192):
                add(extra, "cold", f"{n}-r{rep}", bench(bins, path, args, n, n, 128, [], env=env), length=n)
    for tag, file, args in VARIANTS:
        family = tag.split("-")[0]
        if family not in names:
            continue
        last.append({"id": f"{tag}/variant/sweep", "model": tag, "gguf": file, "kind": "variant",
                     "streaming": "--ssd-streaming" in args,
                     **bench(builds.get(family, REPO), gguf_dir / file, args, 2048, 32768, 128, ["--step-mul", "2"],
                             alloc=33000, env=env)})
    return core + last + extra


def count_tokens(bins, model, prompt):
    r = subprocess.run([str(bins / "ds4"), "-m", str(model), "--dump-tokens", "--raw-prompt",
                        "--prompt-file", str(prompt)], capture_output=True, text=True, errors="replace")
    ids = re.match(r"\[([\d,\s]+)\]", r.stdout)
    if not ids:
        raise SystemExit(f"{model}: cannot count prompt tokens: {r.stderr[-400:]}")
    return ids.group(1).count(",") + 1


def run(job, logs, timeout):
    log = logs / (job["id"].replace("/", "_") + ".log")
    before, t0 = machine_state(), time.time()
    with open(log, "wb") as err:
        p = subprocess.Popen(job["cmd"], stdout=subprocess.PIPE, stderr=err, cwd=job["bins"],  # shaders load from cwd
                             env={**os.environ, **job["env"]}, start_new_session=True)
        try:
            stdout = p.communicate(timeout=timeout)[0].decode("utf-8", "replace")
            status = "ok" if p.returncode == 0 else f"exit {p.returncode}"
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            stdout, status = p.communicate()[0].decode("utf-8", "replace"), "timeout"
    text = log.read_text(encoding="utf-8", errors="replace")
    res = {k: v for k, v in job.items() if k != "env"}
    res.update(status=status, seconds=round(time.time() - t0, 1), started=t0, before=before,
               after=machine_state(), log=log.name)
    if job["tool"] == "bench":
        res["rows"] = [{k: float(v) for k, v in r.items()}
                       for r in csv.DictReader(io.StringIO(stdout)) if r.get("kvcache_bytes")]
        if status == "ok" and not res["rows"]:
            res["status"] = "no data"
    else:
        res["output"] = stdout
        t = re.search(r"prefill: ([\d.]+) t/s, generation: ([\d.]+) t/s", text)
        if t:
            res["prefill_tps"], res["gen_tps"] = map(float, t.groups())
        elif status == "ok":
            res["status"] = "no timing"
        if job["kind"] == "recall":
            # Mistral reasons briefly even with --nothink: grade the reply only.
            reply = re.split(r"\[/THINK\]|</think>", stdout)[-1]
            res["found"] = [name for _, name, code in NEEDLES
                            if re.search(rf"{name}\W+{code}\b", reply)]
        res["mtp_lines"] = [l for l in text.splitlines() if "mtp" in l.lower()][-3:]
    if status != "ok":
        res["error_tail"] = text[-800:]
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", default="qwen4,nemochonk,deepseek")
    ap.add_argument("--build", action="append", default=[], metavar="MODEL=DIR",
                    help="checkout whose binaries run MODEL (default: this one)")
    ap.add_argument("--deadline-min", type=float, default=0, help="start no job after this many minutes")
    ap.add_argument("--job-timeout-min", type=float, default=45)
    ap.add_argument("--only", default="", help="regular expression on job ids")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    names = a.models.split(",")
    builds = {k: Path(v).resolve() for k, v in (b.split("=", 1) for b in a.build)}
    a.gguf_dir, a.out = a.gguf_dir.resolve(), a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    logs = a.out / "logs"
    logs.mkdir(exist_ok=True)
    jobs = [j for j in build_jobs(names, a.gguf_dir, a.out, builds) if re.search(a.only, j["id"])]
    if a.list:
        print("\n".join(j["id"] for j in jobs))
        return
    results = a.out / "results.jsonl"
    done = set()
    if results.exists():
        done = {r["id"] for r in map(json.loads, results.read_text().splitlines()) if r["status"] == "ok"}
    (a.out / "machine.json").write_text(json.dumps({
        "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"), "model": sh("sysctl", "-n", "hw.model"),
        "ram_bytes": int(sh("sysctl", "-n", "hw.memsize")), "macos": sh("sw_vers", "-productVersion"),
        "commits": {n: sh("git", "-C", str(builds.get(n, REPO)), "describe", "--always", "--all", "--long", "--dirty")
                    for n in names},
        "started": time.strftime("%Y-%m-%d %H:%M:%S %z")}, indent=1))
    awake = subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())])
    t0 = time.time()
    try:
        for i, job in enumerate(jobs, 1):
            if job["id"] in done:
                continue
            if a.deadline_min and time.time() - t0 > a.deadline_min * 60:
                print(f"deadline: {len(jobs) - i + 1} jobs not started, from {job['id']}", flush=True)
                break
            r = run(job, logs, a.job_timeout_min * 60)
            with open(results, "a") as fp:
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")
            row = r.get("rows") or [{}]
            print(f"[{(time.time() - t0) / 60:5.1f}m {i}/{len(jobs)}] {r['id']}: {r['status']} {r['seconds']}s "
                  f"prefill {row[-1].get('prefill_tps', r.get('prefill_tps'))} "
                  f"gen {row[-1].get('gen_steady_tps', r.get('gen_tps'))} "
                  f"{r.get('found', '')} swap {r['after']['swap_mb']}M", flush=True)
    finally:
        awake.terminate()
    print("suite finished", flush=True)


if __name__ == "__main__":
    main()
