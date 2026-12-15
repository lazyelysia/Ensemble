"""LoRA packs: saved LoRA chains, loaded back as a chain preset.

Each pack is one TOML file in the packs folder (``[LORA] packs_dir`` in the config, else
``lora-packs/`` next to the config file), so the CLI (``--lora-pack``) and the GUI share
them::

    lora-packs/ink-style.toml

``ink-style.toml``::

    name = "Ink style"
    description = "lineart + flat colour"
    loras = ["my-lora:0.6", "!my-other-lora:0.4"]   # "!": switched off, kept but not applied

The file name is the pack's id: a slug of its name when it's created, kept when it's
renamed. Using a pack replaces the chain; its switched-off LoRAs are skipped.
"""

from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from .characters import new_id, toml_str
from .settings import PROJECT_DIR, ChainEntry, Lora, Settings, format_chain_items, parse_chain_items

SUFFIX = ".toml"


@dataclass
class Pack:
    id: str
    name: str
    description: str = ""
    chain: List[ChainEntry] = field(default_factory=list)  # (name, strength, enabled), in order
    path: Optional[Path] = None  # its file, once saved or loaded

    @property
    def loras(self) -> List[Lora]:
        """The LoRAs it applies, in order."""
        return [(n, w) for n, w, on in self.chain if on]


def packs_dir(settings: Settings) -> Path:
    if settings.lora_packs_dir:
        return Path(settings.lora_packs_dir).expanduser()
    base = Path(settings.source).resolve().parent if settings.source else PROJECT_DIR
    return base / "lora-packs"


def load(path: Path) -> Pack:
    """Read a pack file (its stem is the id)."""
    path = Path(path)
    with open(path, "rb") as f:
        data = tomllib.load(f)

    def text(key: str) -> str:
        v = data.get(key, "")
        return v.strip() if isinstance(v, str) else ""

    items = data.get("loras", [])
    if isinstance(items, str):
        items = [items]
    if not isinstance(items, list):
        raise ValueError(f"{path}: loras: expected a list of \"name:strength\"")
    try:
        chain = parse_chain_items(i for i in items if isinstance(i, str))
    except ValueError as e:
        raise ValueError(f"{path}: loras: {e}") from None
    return Pack(id=path.stem, name=text("name") or path.stem, description=text("description"), chain=chain,
                path=path)


def load_all(folder: Path) -> Tuple[List[Pack], List[str]]:
    """Every pack in ``folder``, sorted by name, and an error message per file that couldn't be read."""
    packs, errors = [], []
    folder = Path(folder)
    if folder.is_dir():
        for p in sorted(folder.glob(f"*{SUFFIX}")):
            if p.name.startswith("."):
                continue
            try:
                packs.append(load(p))
            except (OSError, ValueError, tomllib.TOMLDecodeError) as e:
                errors.append(f"{p.name}: {e}")
    packs.sort(key=lambda p: p.name.lower())
    return packs, errors


def find(name: str, folder: Path) -> Pack:
    """A pack by id or name (case-insensitive, unique prefix allowed)."""
    packs, errors = load_all(folder)
    low = name.strip().lower()
    for key in (lambda p: p.id, lambda p: p.name.lower()):
        hits = [p for p in packs if key(p) == low]
        if len(hits) == 1:
            return hits[0]
    hits = [p for p in packs if p.id.startswith(low) or p.name.lower().startswith(low)]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise ValueError(f"LoRA pack {name!r} is ambiguous: {', '.join(p.name for p in hits)}")
    known = ", ".join(p.id for p in packs) or "none"
    extra = f" ({len(errors)} file(s) couldn't be read)" if errors else ""
    raise ValueError(f"no LoRA pack {name!r} in {folder} (known: {known}){extra}")


def save(pack: Pack, folder: Path) -> Pack:
    """Write ``pack`` to ``folder/<id>.toml`` (atomically); a pack without an id gets one from its
    name. Returns it with ``id`` and ``path`` set."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if not pack.id:
        pack = dataclasses.replace(pack, id=new_id(folder, pack.name, "pack"))
    lines = [f"name = {toml_str(pack.name)}"]
    if pack.description:
        lines.append(f"description = {toml_str(pack.description)}")
    lines.append(f"loras = [{', '.join(toml_str(i) for i in format_chain_items(pack.chain))}]")
    path = folder / f"{pack.id}{SUFFIX}"
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, path)
    return dataclasses.replace(pack, path=path)


def delete(pack: Pack) -> None:
    if pack.path:
        pack.path.unlink(missing_ok=True)


def describe(pack: Pack) -> str:
    """One line for listings: id, name and LoRAs ("!": switched off)."""
    return f"{pack.id:<20} {pack.name}  [{', '.join(format_chain_items(pack.chain)) or 'no LoRAs'}]"
