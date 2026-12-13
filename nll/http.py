"""Polite HTTP: one session, retries, small delay between calls."""
import time
import requests

UA = {"User-Agent": "Mozilla/5.0 (nll-projections research)"}
_s = requests.Session()
_s.headers.update(UA)
_last = [0.0]


def get(url, params=None, timeout=90, tries=3, delay=0.8):
    for i in range(tries):
        wait = delay - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        try:
            r = _s.get(url, params=params, timeout=timeout)
            _last[0] = time.time()
            if r.status_code == 200:
                return r
        except requests.RequestException:
            _last[0] = time.time()
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"GET failed: {url}")
