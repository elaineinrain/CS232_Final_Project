"""
Ask the LLMs to predict the case outcome, the decision direction and the vote margin of each case.

Run:    python run_models/run_llm.py --model gpt gemini              50 pilot cases, both models at the same time
        python run_models/run_llm.py --model gpt gemini --recent     only the cases decided after the training data of GPT ends
        python run_models/run_llm.py --model gpt gemini --all        every case
        python run_models/run_llm.py --model gpt --recent --input facts    without the citations
        python run_models/run_llm.py --model gpt --recent --input text     with the text of the shared citations (fetch_texts.py)
        python run_models/run_llm.py --model gpt gemini --recent --input text --effort high    with more reasoning
        python run_models/run_llm.py --model gpt --limit 3 --out test_run    a quick try-out that leaves the saved results alone
        python run_models/run_llm.py --model qwen                    needs a vLLM server, see qwen_hpc.sh
Keys:   OPENAI_API_KEY and GEMINI_API_KEY, as environment variables
Input:  data/llm_inputs.jsonl (from llm_prompt.py), data/llm_inputs_text.jsonl (from fetch_texts.py) for --input text
Output: predictions.nosync/<model>_<effort>.jsonl          (or <model>_<effort>_facts, _text) one line per answered case, keyed by case id
        predictions.nosync/<model>_<effort>_errors.jsonl   cases without an answer; the next run tries them again
        predictions.nosync/runs.jsonl                      settings, tokens, cost and time of every run

Every answer is saved as soon as it arrives. Run the same command again to continue after a stop: answered
cases are skipped, so the full run also reuses the pilot. No tools are sent, so no model can search the web.
"""
import argparse, asyncio, datetime, fcntl, hashlib, json, os, random, subprocess, sys, time
import httpx
from llm_prompt import CHANGES, SCHEMA, check, load_cases, system_prompt

OUT = "predictions.nosync"
# The same settings for all models. "low" is a short reasoning step, "high" a long one, "off" is none (Gemini cannot
# switch it off completely, "minimal" is its lowest level). MAX_TOKENS includes the reasoning
EFFORT = {"high": {"gpt": "high", "gemini": "high", "qwen": "xhigh"},     # Qwen has no "high", xhigh is its highest level
          "low": {"gpt": "low", "gemini": "low", "qwen": "low"}, "off": {"gpt": "none", "gemini": "minimal", "qwen": None}}
MAX_TOKENS = {"high": 32768, "low": 8192, "off": 2048}
SEED = 232      # only vLLM accepts a seed
TRIES, INVALID_TRIES = 8, 3     # tries per case in total, and tries after answers in a wrong format


class Fatal(Exception):     # wrong key, no credit, wrong model name: retrying cannot help
    pass


class GPT:
    """OpenAI Responses API. Each model class has request(), which builds one request, and parse(), which reads the reply."""
    name, key, most = "gpt-5.6-luna", "OPENAI_API_KEY", 200
    timeout = 120
    prices = (0.2, 0.02, 1.2)        # dollars per million tokens: input, cached input, output

    def request(self, prompt, effort, system):
        url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/responses"
        return url, {"Authorization": "Bearer " + os.environ.get(self.key, "")}, {
            "model": self.name, "instructions": system, "input": prompt, "store": False,
            "reasoning": {"effort": EFFORT[effort]["gpt"]}, "max_output_tokens": MAX_TOKENS[effort],
            "text": {"format": {"type": "json_schema", "name": "prediction", "strict": True, "schema": SCHEMA}}}

    def parse(self, r):
        text = "".join(c.get("text", "") for o in r["output"] if o["type"] == "message" for c in o["content"])
        u = r["usage"]
        return {"text": text, "version": r["model"], "stop": (r.get("incomplete_details") or {}).get("reason") or r["status"],
                "input": u["input_tokens"], "cached": (u.get("input_tokens_details") or {}).get("cached_tokens", 0),
                "output": u["output_tokens"], "reasoning": (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)}


class Gemini:
    """Google Gemini API."""
    name, key, most = "gemini-3.6-flash", "GEMINI_API_KEY", 200
    timeout = 120
    # half price until the end of 2026
    prices = (0.75, 0.075, 3.75) if datetime.date.today() < datetime.date(2027, 1, 1) else (1.5, 0.15, 7.5)

    def request(self, prompt, effort, system):
        url = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta") + f"/models/{self.name}:generateContent"
        return url, {"x-goog-api-key": os.environ.get(self.key, "")}, {
            "systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": MAX_TOKENS[effort], "thinkingConfig": {"thinkingLevel": EFFORT[effort]["gemini"]},
                                 "responseMimeType": "application/json", "responseJsonSchema": SCHEMA}}

    def parse(self, r):
        c, u = (r.get("candidates") or [{}])[0], r.get("usageMetadata", {})
        text = "".join(p.get("text", "") for p in (c.get("content") or {}).get("parts", []) if not p.get("thought"))
        thought = u.get("thoughtsTokenCount", 0)
        return {"text": text, "version": r.get("modelVersion", ""), "input": u.get("promptTokenCount", 0), "cached": u.get("cachedContentTokenCount", 0),
                "stop": c.get("finishReason") or (r.get("promptFeedback") or {}).get("blockReason", "no answer"),
                "output": u.get("candidatesTokenCount", 0) + thought, "reasoning": thought}


class Qwen:
    """Our own vLLM server on the HPC, which understands the OpenAI chat format."""
    name, key, most = "Qwen/Qwen3.8-27B", None, 128
    timeout = 3600      # seconds; requests also wait inside the vLLM server
    prices = (0, 0, 0)

    def request(self, prompt, effort, system):
        url = os.environ.get("QWEN_BASE_URL", "http://localhost:8000/v1") + "/chat/completions"
        level = EFFORT[effort]["qwen"]
        return url, {}, {
            "model": self.name, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "max_tokens": 65536 if effort == "high" else MAX_TOKENS[effort], "seed": SEED, "temperature": 1.0, "top_p": 0.95, "top_k": 20,    # the model's own defaults
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": level} if level else {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "prediction", "strict": True, "schema": SCHEMA}}}

    def parse(self, r):
        c, u = r["choices"][0], r["usage"]
        return {"text": c["message"].get("content") or "", "version": os.environ.get("QWEN_VERSION", r["model"]), "stop": c["finish_reason"],
                "input": u["prompt_tokens"], "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
                "output": u["completion_tokens"], "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens")}


MODELS = {"gpt": GPT, "gemini": Gemini, "qwen": Qwen}


class Limiter:
    """Number of requests at the same time: grows while answers come back, halves when the service says slow down."""
    def __init__(self, start, most):
        self.limit, self.most, self.active, self.peak = float(min(start, most)), most, 0, 0
        self.slowed, self.resume, self.last_cut = 0, 0.0, 0.0

    async def enter(self):
        """Wait until there is room for one more request."""
        while self.active >= int(self.limit) or time.monotonic() < self.resume:
            await asyncio.sleep(0.05)
        self.active += 1
        self.peak = max(self.peak, self.active)

    def leave(self):
        """A request is finished."""
        self.active -= 1

    def good(self):
        """An answer came back: allow more requests."""
        self.limit = min(self.most, self.limit + (1 / self.limit if self.slowed else 1))

    def slow_down(self, wait):
        """The service is busy: halve the number of requests and pause."""
        now = time.monotonic()
        self.resume = max(self.resume, now + wait)
        if now - self.last_cut > 5:     # requests sent together fail together: count them once
            self.limit, self.last_cut = max(1.0, self.limit / 2), now
            self.slowed += 1


def digest(x):
    """A short fingerprint of a text or of settings. It shows whether a prompt or a setting has changed since an answer was saved."""
    return hashlib.sha256((x if isinstance(x, str) else json.dumps(x, sort_keys=True)).encode()).hexdigest()[:12]


def now():
    """The current time in UTC."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def load(path):     # a stop in the middle of a write can leave half a line at the end
    rows = []
    if os.path.exists(path):
        with open(path, "rb") as f:
            data = f.read()
        whole = data[:data.rfind(b"\n") + 1]
        if whole != data:
            with open(path, "r+b") as f:
                f.truncate(len(whole))
        rows = [json.loads(x) for x in whole.decode("utf-8").splitlines() if x.strip()]
    return rows


def append(path, row):
    """Add one line to a file and make sure that it is really on the disk."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def wait_time(response, body, attempt):
    """Seconds to wait before the next try: longer after every failure, or as long as the service asks for."""
    wait = min(60, 2 ** attempt) * random.uniform(0.5, 1)
    try:
        return max(wait, float(response.headers["retry-after"]))
    except (KeyError, ValueError):
        pass
    for d in (body.get("error") or {}).get("details", []) if isinstance(body.get("error"), dict) else []:
        if str(d.get("retryDelay", "")).endswith("s"):      # Gemini: "17s"
            return max(wait, float(d["retryDelay"][:-1]))
    return wait


async def ask(client, model, limiter, prompt, effort, system):
    """Ask until there is a valid answer. Tokens of invalid answers are counted too, because they are billed."""
    url, headers, body = model.request(prompt, effort, system)
    used, invalid, error = dict.fromkeys(("input", "cached", "output", "reasoning"), 0), [], ""
    for attempt in range(TRIES):
        await limiter.enter()
        wait, started = 0, time.monotonic()
        try:
            response = await client.post(url, headers=headers, json=body)
            try:
                reply = response.json()
            except ValueError:
                reply = {}
            code = response.status_code
            if code == 200:
                got = model.parse(reply)
                for k in used:
                    used[k] = None if got[k] is None or used[k] is None else used[k] + got[k]
                limiter.good()
                answer, reason = check(got["text"])
                if answer:
                    return answer, {**got, **used, "seconds": round(time.monotonic() - started, 2), "requests": attempt + 1, "invalid": invalid}
                invalid.append(f"{reason} ({got['stop']})")
                error = "invalid answer: " + invalid[-1]
                if len(invalid) == INVALID_TRIES:
                    break
                continue
            message = json.dumps(reply) if reply else response.text
            error = f"HTTP {code}: {message[:600]}"
            # what went wrong decides whether to give up, wait, or try again
            if code in (401, 403, 404) or any(x in message for x in ("insufficient_quota", "API_KEY_INVALID", "API key not valid", "PerDay")):
                raise Fatal(error)
            if code == 429 or code in (503, 529):
                wait = wait_time(response, reply, attempt)
                limiter.slow_down(wait)
            elif code in (408, 409) or code >= 500:
                wait = wait_time(response, reply, attempt)
            else:
                break       # the request itself was refused
        except httpx.TransportError as e:
            error, wait = f"{type(e).__name__}: {e}", min(60, 2 ** attempt) * random.uniform(0.5, 1)
        except (KeyError, IndexError, TypeError) as e:
            error = f"unexpected reply, {type(e).__name__}: {e}"
        finally:
            limiter.leave()
        await asyncio.sleep(wait)
    return None, {**used, "error": error, "requests": attempt + 1, "invalid": invalid}


def price(model, used):
    """Cost of one case in dollars."""
    fresh, cached, output = model.prices
    return ((used["input"] - used["cached"]) * fresh + used["cached"] * cached + used["output"] * output) / 1e6


async def run(which, cases, args):
    """Ask one model all cases that it has not answered yet. Returns True if everything was answered."""
    model, label = MODELS[which](), f"{which}_{args.effort}" + ("" if args.input == "names" else f"_{args.input}")
    system = system_prompt(args.input)
    path, failed = f"{OUT}/{label}.jsonl", f"{OUT}/{label}_errors.jsonl"
    if model.key and not os.environ.get(model.key):
        print(f"{label}: {model.key} is not set, skipped")
        return False
    # only one run at a time may write to a file
    lock = open(f"{OUT}/{label}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"{label}: another run is already writing to {path}, skipped")
        return False
    except OSError as e:
        print(f"{label}: this disk has no file locks ({e}), so do not start the same model twice")

    # the settings are the request itself, with an empty prompt
    settings = model.request("", args.effort, system)[2]
    config, done = digest(settings), load(path)
    if any(r["config"] != config for r in done):
        print(f"{label}: {path} was made with another prompt or other settings. Rename it to start again, skipped")
        return False
    # skip the cases that are answered, but stop if their prompts have changed since
    known = {r["id"]: r["input_sha"] for r in done}
    changed = [c["id"] for c in cases if known.get(c["id"], digest(c["prompt"])) != digest(c["prompt"])]
    if changed:
        print(f"{label}: the input of {len(changed)} answered cases has changed since, e.g. {changed[0]}. Rename {path} to start again, skipped")
        return False
    todo = [c for c in cases if c["id"] not in known]
    print(f"{label}: {len(cases) - len(todo)} of {len(cases)} cases already answered, {len(todo)} to do")
    if not todo:
        return True

    limiter, started, start_time = Limiter(args.start, args.most or model.most), time.monotonic(), now()
    total = {"answered": 0, "failed": 0, "cost": 0.0, "input": 0, "cached": 0, "output": 0, "invalid_answers": 0}
    versions, stop = set(), []
    queue = iter(todo)

    async def worker(client):
        """Take the next case from the queue until there is none left. Many workers run at the same time."""
        for c in queue:
            if stop:
                return
            try:
                answer, info = await ask(client, model, limiter, c["prompt"], args.effort, system)
            except Fatal as e:
                stop.append(str(e))
                return
            cost = price(model, info)
            total["cost"] += cost
            total["invalid_answers"] += len(info["invalid"])
            for k in ("input", "cached", "output"):
                total[k] += info[k]
            if answer:
                versions.add(info["version"])
                append(path, {"id": c["id"], **answer, "model": info["version"], "effort": args.effort, "input_tokens": info["input"],
                              "cached_tokens": info["cached"], "output_tokens": info["output"], "reasoning_tokens": info["reasoning"],
                              "cost": round(cost, 6), "seconds": info["seconds"], "requests": info["requests"], "invalid": info["invalid"],
                              "config": config, "input_sha": digest(c["prompt"]), "time": now()})
                total["answered"] += 1
            else:
                append(failed, {"id": c["id"], "error": info["error"], "requests": info["requests"], "invalid": info["invalid"], "cost": round(cost, 6), "time": now()})
                total["failed"] += 1
                if total["failed"] >= 5 and not total["answered"]:
                    stop.append("the first 5 cases all failed: " + info["error"])
            n = total["answered"] + total["failed"]
            if n % max(10, len(todo) // 50) == 0 or n == len(todo):
                minutes = (time.monotonic() - started) / 60
                print(f"{label}: {n}/{len(todo)}  {minutes:.1f} min, about {minutes / n * (len(todo) - n):.1f} left  "
                      f"${total['cost']:.2f}  {int(limiter.limit)} at once  {total['failed']} failed", flush=True)
            # cases that are already being asked are still finished and saved
            if total["cost"] >= args.max_cost and not stop:
                stop.append(f"reached --max-cost {args.max_cost}")

    async with httpx.AsyncClient(timeout=httpx.Timeout(max(2 * model.timeout, 900) if args.effort == "high" else model.timeout, connect=20), limits=httpx.Limits(max_connections=None)) as client:
        results = await asyncio.gather(*(worker(client) for _ in range(min(limiter.most, len(todo)))), return_exceptions=True)
    for r in results:
        if isinstance(r, BaseException):
            stop.append(f"{type(r).__name__}: {r}")
    # write down the settings and the result of this run
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:     # no git on this computer
        commit = ""
    append(f"{OUT}/runs.jsonl", {
        "run": label, "model": model.name, "versions": sorted(versions), "effort": args.effort, "input": args.input, "cases": "all" if args.all else "recent" if args.recent else "pilot", "started": start_time,
        "seconds": round(time.monotonic() - started, 1), **{k: round(v, 4) for k, v in total.items()}, "most_at_once": limiter.peak,
        "slowed_down": limiter.slowed, "stopped": stop[:1], "config": config, "settings": settings, "server": os.environ.get("QWEN_SERVER") if which == "qwen" else None,
        "prices_per_million": model.prices, "commit": commit, "python": sys.version.split()[0], "httpx": httpx.__version__})
    print(f"{label}: {total['answered']} answered, {total['failed']} failed, ${total['cost']:.2f}" + (f"\n{label}: STOPPED, {stop[0]}" if stop else ""))
    return not stop and not total["failed"]


async def main():
    """Read the options, choose the cases and run the chosen models at the same time."""
    global OUT
    p = argparse.ArgumentParser()
    p.add_argument("--model", nargs="+", choices=MODELS, required=True)
    p.add_argument("--effort", choices=EFFORT, default="low")
    which = p.add_mutually_exclusive_group()
    which.add_argument("--all", action="store_true", help="every case instead of the 50 pilot cases")
    which.add_argument("--recent", action="store_true", help="only the cases decided after CUTOFF in llm_prompt.py")
    p.add_argument("--input", choices=CHANGES, default="names", help="names: citations by name; facts: no citations; text: with their text")
    p.add_argument("--max-cost", type=float, default=50, help="stop a model at this many dollars in one run")
    p.add_argument("--start", type=int, default=8, help="requests at the same time at the start")
    p.add_argument("--most", type=int, help="highest number of requests at the same time")
    p.add_argument("--limit", type=int, help="only the first so many cases")
    p.add_argument("--out", default=OUT, help="folder for the predictions")
    args = p.parse_args()
    cases = load_cases(args.input)
    if not args.all:
        cases = [c for c in cases if c["recent" if args.recent else "pilot"]]
    cases = cases[:args.limit]
    if not cases:
        raise SystemExit("No cases.")
    OUT = args.out
    os.makedirs(OUT, exist_ok=True)
    good = await asyncio.gather(*(run(m, cases, args) for m in dict.fromkeys(args.model)))
    sys.exit(0 if all(good) else 1)


if __name__ == "__main__":
    asyncio.run(main())
