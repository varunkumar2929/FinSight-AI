"""Run inside the API container with a mounted copy of the frozen benchmark cases."""
import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import jwt


def normalize(text):
    return " ".join(text.split()).casefold()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--base", default="http://localhost:8000")
    args = parser.parse_args()
    now = int(time.time())
    tokens = [jwt.encode(dict(sub=subject, iss="finsight-demo", aud="finsight-api",
                              iat=now, exp=now+7200), os.environ["JWT_SECRET"], algorithm="HS256")
              for subject in ("public-demo", "analyst-a", "analyst-b")]
    rows = [json.loads(line) for line in
            (Path(os.getenv("DATA_DIR", "/data")) / "indexed_chunks.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    chunks = {}
    for row in rows:
        chunks.setdefault((row["source"],row["page"]), []).append(normalize(row["text"]))
    cases = json.loads(args.cases.read_text(encoding="utf-8-sig"))
    with args.results.open("x", encoding="utf-8", buffering=1) as sink:
        for index, case in enumerate(cases):
            token = tokens[index % len(tokens)]
            request = urllib.request.Request(args.base + "/v1/ask",
                data=json.dumps({"question": case["question"]}).encode(),
                headers={"Content-Type":"application/json","Authorization":"Bearer "+token})
            for attempt in range(3):
                start = time.perf_counter()
                try:
                    with urllib.request.urlopen(request,timeout=240) as response:
                        answer = json.load(response)
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code == 429 and attempt < 2:
                        time.sleep(int(exc.headers.get("Retry-After",60))+1)
                        continue
                    answer = {"status":"error","http":exc.code}
                    break
                except (OSError, ValueError) as exc:
                    answer = {"status":"error","reason":type(exc).__name__}
                    break
            citations = answer.get("citations", {})
            refs = set(re.findall(r'\[(C\d+)\]',answer.get("answer","")))
            verbatim = bool(citations) and refs == set(citations) and all(
                normalize(c["quote"]) and any(normalize(c["quote"]) in t for t in chunks.get((c["source"], c["page"]), []))
                for c in citations.values())
            record = {**case, "result":answer, "verbatim_index":verbatim,
                      "latency_s":round(time.perf_counter()-start,3)}
            sink.write(json.dumps(record,ensure_ascii=False)+"\n")
            print(case["id"], answer["status"], "grounded="+str(verbatim), flush=True)


if __name__ == "__main__":
    main()
