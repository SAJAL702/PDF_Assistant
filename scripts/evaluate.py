"""Check retrieval against the bundled sample while the local app is running.

This explicitly loads the fictional sample into the active index. It searches
only that sample, never calls the LLM, and reports page hits rather than answer
accuracy. Run missing-evidence questions manually in the normal-mode UI.
"""

import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

import httpx


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--top-k", type=int, default=3, choices=range(1, 9))
    args = parser.parse_args()
    target = urlparse(args.url)
    if target.scheme != "http" or target.hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("Use the local app URL, for example http://127.0.0.1:8000.")
    fixture = Path(__file__).resolve().parent.parent / "samples" / "evaluation_questions.json"
    questions = json.loads(fixture.read_text(encoding="utf-8"))
    try:
        with httpx.Client(base_url=args.url.rstrip("/"), timeout=300, trust_env=False) as client:
            health = client.get("/api/health")
            health.raise_for_status()
            mode = health.json()["mode"]
            loaded = client.post("/api/demo-document")
            loaded.raise_for_status()
            sample_id = loaded.json()["document"]["id"]
            print(f"Mode: {mode}. This is a small sample retrieval check, not an answer-quality score.")
            hits, first_hits = 0, 0
            for item in questions["answerable"]:
                response = client.post("/api/search", json={"question": item["question"],
                                       "document_ids": [sample_id], "top_k": args.top_k})
                response.raise_for_status()
                pages = [source["page"] for source in response.json()["sources"]]
                hit = item["expected_pdf_page"] in pages
                first = bool(pages) and pages[0] == item["expected_pdf_page"]
                hits += int(hit)
                first_hits += int(first)
                print(f"{'PASS' if hit else 'MISS'} expected page {item['expected_pdf_page']}, retrieved {pages}: {item['question']}")
            count = len(questions["answerable"])
            print(f"\nExpected page in top {args.top_k}: {hits}/{count}")
            print(f"Expected page ranked first: {first_hits}/{count}")
            if mode == "demo":
                print("Demo uses keywords only. These results do not validate MiniLM or Llama 3.2.")
            print("\nManually check that normal-mode answers acknowledge missing evidence:")
            for question in questions["manual_missing_evidence_checks"]:
                print(f"- {question}")
            return 0 if hits == count else 1
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        print(f"Could not finish: {exc}\nStart the app first and inspect its terminal for details.")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
