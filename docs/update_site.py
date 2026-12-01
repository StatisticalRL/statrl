"""Add one documentation build to the versioned site (the ``gh-pages`` branch).

Usage::

    python docs/update_site.py SITE_DIR VERSION BUILD_DIR [--base-url URL]

``SITE_DIR`` is a checkout of the ``gh-pages`` branch. ``VERSION`` is ``dev`` or
a release number such as ``1.260918``. ``BUILD_DIR`` holds the HTML that
``sphinx-build`` wrote.

The script:

- replaces ``SITE_DIR/VERSION`` with ``BUILD_DIR``;
- copies the newest release to ``SITE_DIR/stable``;
- rewrites ``switcher.json``, the list the theme's version dropdown reads;
- writes ``index.html`` (a redirect to ``stable/``, or to ``dev/`` before the
  first release) and ``.nojekyll``.

Other folders stay as they are, so past versions need no rebuild.
"""

import argparse
import json
import re
import shutil
from pathlib import Path

DEFAULT_BASE_URL = "https://statisticalrl.github.io/statrl/"
RELEASE_RE = re.compile(r"^\d+(\.\d+)*$")

REDIRECT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>statrl documentation</title>
<meta http-equiv="refresh" content="0; url={target}/">
<link rel="canonical" href="{target}/">
</head>
<body>
<p>The documentation is at <a href="{target}/">{target}/</a>.</p>
</body>
</html>
"""


def release_key(name):
    """Sort key for a release folder name: ``"1.260911.13"`` -> ``(1, 260911, 13)``."""
    return tuple(int(part) for part in name.split("."))


def releases(site):
    """Release folder names in ``site``, newest first."""
    names = [p.name for p in site.iterdir() if p.is_dir() and RELEASE_RE.match(p.name)]
    return sorted(names, key=release_key, reverse=True)


def replace_dir(src, dst):
    """Make ``dst`` an exact copy of ``src``."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def switcher_entries(site, base_url):
    """Build the switcher.json list: dev first, then releases newest first."""
    entries = []
    if (site / "dev").is_dir():
        entries.append({"name": "dev", "version": "dev", "url": f"{base_url}dev/"})
    for i, name in enumerate(releases(site)):
        if i == 0:
            entries.append(
                {
                    "name": f"{name} (stable)",
                    "version": name,
                    "url": f"{base_url}stable/",
                    "preferred": True,
                }
            )
        else:
            entries.append({"name": name, "version": name, "url": f"{base_url}{name}/"})
    return entries


def update_site(site, version, build, base_url=DEFAULT_BASE_URL):
    """Add ``build`` to ``site`` as ``version`` and refresh the shared files."""
    if version != "dev" and not RELEASE_RE.match(version):
        raise ValueError(f"version must be 'dev' or a release number, got {version!r}")
    if not (build / "index.html").is_file():
        raise FileNotFoundError(f"{build} has no index.html; is it a Sphinx HTML build?")
    if not base_url.endswith("/"):
        base_url += "/"

    site.mkdir(parents=True, exist_ok=True)
    replace_dir(build, site / version)

    # stable/ mirrors the newest release. Refresh it when this build is that
    # release, or when it is missing (for example after a backfill).
    names = releases(site)
    if names and (version == names[0] or not (site / "stable").is_dir()):
        replace_dir(site / names[0], site / "stable")

    entries = switcher_entries(site, base_url)
    (site / "switcher.json").write_text(json.dumps(entries, indent=2) + "\n")

    target = "stable" if names else "dev"
    (site / "index.html").write_text(REDIRECT_HTML.format(target=target))
    # Without .nojekyll, GitHub Pages drops folders that start with "_",
    # such as Sphinx's _static/.
    (site / ".nojekyll").touch()


def main():
    parser = argparse.ArgumentParser(
        description="Add one documentation build to the versioned site."
    )
    parser.add_argument("site", type=Path, help="checkout of the gh-pages branch")
    parser.add_argument("version", help="'dev' or a release number such as 1.260918")
    parser.add_argument("build", type=Path, help="Sphinx HTML output folder")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()
    update_site(args.site, args.version, args.build, args.base_url)


if __name__ == "__main__":
    main()
