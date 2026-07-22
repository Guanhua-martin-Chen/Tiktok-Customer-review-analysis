"""Run the full TikTok review analysis pipeline."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

STEPS = [
    [PY, str(ROOT / "scrape" / "scrape_google_play_reviews.py")],
    [PY, str(ROOT / "scrape" / "clean_reviews.py")],
    [PY, str(ROOT / "scrape" / "analyze_reviews.py")],
]


def main() -> None:
    for cmd in STEPS:
        print(">>", " ".join(cmd))
        subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"Done. Open {ROOT / 'review.html'}")


if __name__ == "__main__":
    main()
