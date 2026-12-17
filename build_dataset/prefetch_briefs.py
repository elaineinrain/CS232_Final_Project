"""
Download briefs ahead of extract_citations.py, working backward from the last case.

Only adds files to brief_cache.nosync/ and never writes to data/. Files that are already saved are
skipped, so it can be stopped and started again. It can also run beside "extract_citations.py --all".
The choice of which briefs to download is made by the functions in extract_citations.py.

Test:  python build_dataset/prefetch_briefs.py            (5 cases: 3 Internet Archive, 2 supremecourt.gov)
Full:  python build_dataset/prefetch_briefs.py --all      (every case)
"""
import sys
sys.dont_write_bytecode = True
RUN_ALL = "--all" in sys.argv
sys.argv = [sys.argv[0], "--all"]       # extract_citations reads this: use the full case list

import concurrent.futures, json, os, threading, time, urllib.parse
import requests
import extract_citations as ec

ARCHIVE_WORKERS = 2         # supremecourt.gov always gets 1 (pymupdf is not thread-safe)
MAX_SECONDS = 300           # limit for one whole download
MAX_FAILURES = 8            # downloads in a row that may fail before a site is left alone
local = threading.local()
lock = threading.Lock()
counts = {"downloaded": 0, "already saved": 0, "not found": 0, "failed": 0}


class SiteStopped(Exception):
    """Raised when a website failed too often and we leave it alone."""


class Site:
    """Shared by the workers of one website, so that they all slow down together."""
    def __init__(self):
        self.resume_at, self.failures, self.stopped = 0, 0, False

    def wait(self):
        """Pause while the site asked us to slow down."""
        while not self.stopped and time.time() < self.resume_at:
            time.sleep(1)
        if self.stopped:
            raise SiteStopped

    def slow_down(self, seconds):
        """Nobody downloads from this site for so many seconds."""
        with lock:
            self.resume_at = max(self.resume_at, time.time() + seconds)

    def result(self, ok):
        """Note whether a download worked. After MAX_FAILURES failures in a row the site is left alone."""
        with lock:
            self.failures = 0 if ok else self.failures + 1
            if self.failures >= MAX_FAILURES and not self.stopped:
                self.stopped = True
                print(f"   STOPPING this site: {MAX_FAILURES} downloads in a row failed", flush=True)


SITES = {"archive.org": Site(), "www.supremecourt.gov": Site()}


def count(what):
    """Add one to a counter. The lock is needed because several threads count at the same time."""
    with lock:
        counts[what] += 1


def problem(url, path, body):
    """Why a download must not be saved, or None if it looks right."""
    folder = path.split("/")[0]
    if folder == "meta":
        try:
            return None if json.loads(body).get("files") else "no file list"
        except ValueError:
            return "not JSON"
    if folder == "pdf":
        return None if b"%PDF-" in body[:1024] else "not a PDF"
    if folder == "docket":
        return None if b"Proceedings and Orders" in body else "not a docket page"
    rec, name = urllib.parse.unquote(url.split("/download/")[1]).split("/", 1)
    with open(os.path.join(ec.CACHE, "meta", rec + ".json"), encoding="utf-8") as f:
        sizes = {x["name"]: x.get("size") for x in json.load(f)["files"]}
    expected = sizes.get(name)
    return f"{len(body)} bytes, expected {expected}" if expected and int(expected) != len(body) else None


def download(url, site):
    """(status code, headers, content), limited to MAX_SECONDS in total."""
    if not hasattr(local, "session"):
        local.session = requests.Session()
    started, chunks = time.time(), []
    with local.session.get(url, timeout=(20, 60), stream=True) as r:
        if r.status_code == 200:
            for chunk in r.iter_content(65536):
                chunks.append(chunk)
                if time.time() - started > MAX_SECONDS:
                    raise requests.Timeout("download took too long")
        return r.status_code, r.headers, b"".join(chunks)


def fetch(url, path, binary=False):
    """Same job as extract_citations.fetch, but safe to run beside it."""
    full = os.path.join(ec.CACHE, path)
    if os.path.exists(full):
        count("already saved")
    else:
        site = SITES[urllib.parse.urlsplit(url).netloc]
        for attempt in range(3):
            site.wait()
            try:
                status, headers, body = download(url, site)
                time.sleep(ec.DELAY)
                if status == 404:
                    count("not found")
                    site.result(True)
                    return None
                why = problem(url, path, body) if status == 200 else f"HTTP {status}"
                if status in (429, 503):
                    after = headers.get("Retry-After", "")
                    site.slow_down(min(int(after), 900) if after.isdigit() else 60 * (attempt + 1))
            except requests.RequestException as e:
                why = type(e).__name__
            if why is None:
                break
            print(f"   retry ({why}): {url[-70:]}", flush=True)
            time.sleep(8 * (attempt + 1))
        else:
            count("failed")
            print("   GAVE UP (left for the main job):", url, flush=True)
            site.result(False)
            return None
        os.makedirs(os.path.dirname(full), exist_ok=True)
        part = f"{full}.{os.getpid()}.{threading.get_ident()}.part"
        try:
            with open(part, "wb") as f:
                f.write(body)
            os.replace(part, full)      # the final name appears only once the file is complete
        finally:
            if os.path.exists(part):
                os.remove(part)
        count("downloaded")
        site.result(True)
    if binary:
        return full
    with open(full, encoding="utf-8", errors="replace") as f:
        return f.read()


def prefetch(case):
    """Download the briefs of one case. Returns True if nothing went wrong."""
    try:
        if case.term <= 2018:
            briefs, _ = ec.archive_briefs(case, case.archive_ids.split(";"))
        else:
            briefs, _ = ec.court_briefs(case)
        print(f"{case.id}: {len(briefs['P'])} petitioner, {len(briefs['R'])} respondent", flush=True)
        return True
    except SiteStopped:
        return False
    except Exception as e:
        print("   ERROR:", case.id, type(e).__name__, e, flush=True)
        return False


def main():
    """Give each website its own group of threads and download the briefs of all cases."""
    os.makedirs(ec.CACHE, exist_ok=True)
    ec.fetch = fetch
    cases = list(ec.choose_cases().itertuples())[::-1]
    archive = [c for c in cases if c.term <= 2018]
    court = [c for c in cases if c.term >= 2019]
    if not RUN_ALL:         # test on cases with nothing saved yet
        saved = lambda p: os.path.exists(os.path.join(ec.CACHE, p))
        archive = [c for c in archive if not any(saved(f"meta/{r}.json") for r in c.archive_ids.split(";"))][:3]
        court = [c for c in court if not saved(f"docket/{c.docket}.html")][:2]
    print(f"{len(archive)} Internet Archive cases, {len(court)} supremecourt.gov cases", flush=True)
    started = time.time()
    pools = [concurrent.futures.ThreadPoolExecutor(ARCHIVE_WORKERS), concurrent.futures.ThreadPoolExecutor(1)]
    jobs = [pool.submit(prefetch, c) for pool, group in zip(pools, (archive, court)) for c in group]
    try:
        finished = 0
        for n, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            finished += job.result()
            if n % 50 == 0:
                print(f"--- {n}/{len(jobs)} cases, {(time.time() - started) / 60:.0f} min, {counts}", flush=True)
    except KeyboardInterrupt:
        print("Stopping after the current downloads...", flush=True)
        for site in SITES.values():
            site.stopped = True
        for pool in pools:
            pool.shutdown(cancel_futures=True)
        sys.exit(1)
    print(f"Finished {finished}/{len(jobs)} cases in {(time.time() - started) / 60:.1f} min: {counts}", flush=True)


if __name__ == "__main__":
    main()
