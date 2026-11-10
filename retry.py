import time
from google.genai import errors

def call_with_retry(fn, *args, retries=3, wait=20, **kwargs):
    """Call fn(*args, **kwargs); on a temporary API error (429/503), wait and try again."""
    for attempt in range(1, retries + 1):
        try:
            return fn(*args, **kwargs)
        except errors.APIError as e:
            if e.code in (429, 503) and attempt < retries:
                print(f"    {e.code} error, retrying in {wait}s (attempt {attempt}/{retries})")
                time.sleep(wait)
            else:
                raise

if __name__ == "__main__":
    # Mock test: a fake function that fails twice with 503, then succeeds
    attempts = {"n": 0}
    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise errors.APIError(503, {"error": {"code": 503, "message": "fake overload",
                                                  "status": "UNAVAILABLE"}})
        return "success"

    print(call_with_retry(flaky, wait=1))