"""Rewrites the merged PR block in README.md from GitHub search. Run daily by .github/workflows/daily.yml."""
import re
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import quote_plus

# Friends' repos and my own don't count.
QUERY = "is:pr is:merged author:harshilv17 -user:harshilv17 -user:anshulforyou -user:AalokeCode -user:shreshthasarraf -user:anuragkumart16"


def gh(*args):
    return subprocess.run(["gh", "api", *args], check=True, capture_output=True, text=True).stdout


def block():
    urls = gh("--paginate", "-X", "GET", "search/issues", "-f", f"q={QUERY}", "-f", "per_page=100", "--jq", ".items[].repository_url").split()
    if not urls:
        raise SystemExit("GitHub returned no merged PRs, leaving the README alone")
    repos = Counter(u.split("/repos/")[1] for u in urls)
    mine = quote_plus("is:pr is:merged author:harshilv17")
    links = [
        f"[{repo.split('/')[1]}](https://github.com/{repo}) [({n})](https://github.com/{repo}/pulls?q={mine})"
        for repo, n in sorted(repos.items(), key=lambda x: (-x[1], x[0].lower()))
    ]
    return f"**{len(urls)} merged pull requests. {len(repos)} repositories.**\n\n" + " · ".join(links)


if __name__ == "__main__":
    path = Path(__file__).with_name("README.md")
    text, n = re.subn(r"(?s)(<!-- prs:start -->\n).*?(\n<!-- prs:end -->)", lambda m: m[1] + block() + m[2], path.read_text())
    if n != 1:
        raise SystemExit("README.md needs exactly one prs:start / prs:end pair")
    path.write_text(text)
