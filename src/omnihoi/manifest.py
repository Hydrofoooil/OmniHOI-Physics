"""Read samples.json -- the one sample list every numbered stage iterates.

Stage 0 writes the manifest for the sampled video frames.
Each row carries ``key`` (``real/<frame>``),
``gen_png``, ``record_json``, ``exclude``/``exclude_reason`` and ``flags``.
"""

from __future__ import annotations

import json


def sample_keys_from_arg(sample_key: str | None) -> list[str] | None:
    """Expand a ``--sample`` argument into explicit manifest keys.

    ``None``/empty means the whole batch.  A plain value is one key.
    ``@<path>`` names a text file with one key per line (blank lines and
    ``#`` comments ignored): a *shard* that lets one runner process, with its
    models loaded once, exactly the samples a GPU worker was given.  Keys may
    contain spaces, ampersands and Unicode characters. Keep each key on its own line.
    """
    if not sample_key:
        return None
    if sample_key.startswith("@"):
        path = sample_key[1:]
        with open(path) as stream:
            keys = [line.strip() for line in stream if line.strip() and not line.lstrip().startswith("#")]
        if not keys:
            raise ValueError(f"sample shard file {path} lists no keys")
        return list(dict.fromkeys(keys))
    return [sample_key]


def load_manifest(
    manifest_path: str, sample_key: str | None = None, include_excluded: bool = False
) -> list[dict]:
    """Every stage runs the full batch; --sample is the only narrowing knob.

    ``sample_key`` is one key or ``@<shard file>`` (see
    ``sample_keys_from_arg``); the selected samples keep manifest order.

    """
    with open(manifest_path) as f:
        samples = json.load(f)
    keys = sample_keys_from_arg(sample_key)
    if keys:
        wanted = set(keys)
        samples = [s for s in samples if s["key"] in wanted]
        missing = wanted - {s["key"] for s in samples}
        if missing:
            raise KeyError(f"sample(s) {sorted(missing)} not in manifest")
        return samples  # explicit request wins over exclusion
    if not include_excluded:
        samples = [s for s in samples if not s["exclude"]]
    return samples
