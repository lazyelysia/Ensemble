"""Characters: a named base prompt (plus negative additions and LoRAs) to generate with.

Each character is a folder in the characters folder (``[CHARACTERS] dir`` in the config,
else ``characters/`` next to the config file), so the CLI (``--character``), the GUI and
anything else that reads the folder share them::

    characters/nyx/character.toml   the character (below)
    characters/nyx/cover.jpg        its cover, if it has one
    characters/nyx/output/          images generated with it

``character.toml``::

    name = "Nyx"
    description = "Night-shift courier"
    tags = ["original", "courier"]
    prompt = "1girl, nyx, silver hair, red eyes, black bomber jacket"
    negative = "blonde hair"
    loras = ["nyx-lora:0.8", "!other-lora:0.5"]   # "!": switched off, kept but not applied
    cover = "cover.jpg"
    notes = '''
    Works best at 0.7-0.85.'''

The folder name is the character's id. It is set when the character is created and kept
when it is renamed, because images record it (PNG text chunk ``character``) to link back
to their character. The older layout, ``<id>.toml`` and ``<id>.jpg`` directly in the
characters folder, is moved into folders when the folder is loaded (``migrate``).

Generating with a character (``compose``): the prompt is the character's prompt, then
the scene prompt, then the config's quality template; its negative is added to the
negative; its LoRAs go first in the LoRA chain.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from .settings import (PROJECT_DIR, DisabledLora, Lora, Settings, format_chain_items, format_loras, merge_chain,
                       parse_chain_items, split_chain)

PNG_KEY = "character"     # PNG text chunk holding the character id
FILE = "character.toml"   # in the character's folder
COVER = "cover"           # stored cover: cover.jpg (or .png / .webp) in the character's folder
OUTPUT = "output"         # images generated with the character
COVER_SIZE = 768          # covers are stored at most this many pixels on the long side
_COVER_SUFFIXES = (".jpg", ".png", ".webp")


@dataclass
class Character:
    id: str
    name: str
    prompt: str = ""
    negative: str = ""
    loras: List[Lora] = field(default_factory=list)  # the applied ones, in order
    disabled_loras: List[DisabledLora] = field(default_factory=list)  # switched off: (position, name, strength)
    description: str = ""
    tags: List[str] = field(default_factory=list)
    notes: str = ""
    cover: Optional[str] = None  # file name in the character's folder, or an absolute path
    path: Optional[Path] = None  # its character.toml, once saved or loaded

    @property
    def folder(self) -> Optional[Path]:
        return self.path.parent if self.path else None

    def output_dir(self) -> Optional[Path]:
        """Where images generated with it go."""
        return self.folder / OUTPUT if self.folder else None

    def cover_path(self) -> Optional[Path]:
        folder = self.folder
        if self.cover:
            p = Path(self.cover).expanduser()
            if not p.is_absolute() and folder:
                p = folder / p
            return p if p.is_file() else None
        for suffix in _COVER_SUFFIXES if folder else ():
            p = folder / f"{COVER}{suffix}"
            if p.is_file():
                return p
        return None

    def stored_cover(self) -> Optional[Path]:
        """The cover, if it is the copy stored in its folder (``set_cover``)."""
        p = self.cover_path()
        return p if p and p.parent == self.folder and p.stem == COVER else None

    def full_prompt(self, template: Optional[str] = None) -> str:
        """The prompt as it is sent with no scene: base prompt + quality template."""
        return join_tags(self.prompt, template)

    def search_text(self) -> str:
        return "\n".join([self.name, self.description, " ".join(self.tags), self.prompt, self.notes]).lower()


# ------------------------------------------------------------------ folder
def characters_dir(settings: Settings) -> Path:
    if settings.characters_dir:
        return Path(settings.characters_dir).expanduser()
    base = Path(settings.source).resolve().parent if settings.source else PROJECT_DIR
    return base / "characters"


def slugify(name: str, fallback: str = "character") -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s[:48].strip("-") or fallback


def new_id(folder: Path, name: str, fallback: str = "character") -> str:
    """A slug of ``name`` that's free in ``folder``, as a ``<id>`` folder or an ``<id>.toml`` file."""
    base = slugify(name, fallback)
    cid, n = base, 2
    while (folder / cid).exists() or (folder / f"{cid}.toml").exists():
        cid, n = f"{base}-{n}", n + 1
    return cid


def output_dir(folder: Path, cid: Optional[str]) -> Optional[Path]:
    """The output folder of character ``cid`` in ``folder``, if that character exists."""
    if not cid or cid != Path(cid).name or cid.startswith("."):  # ids come from images: no paths
        return None
    d = Path(folder) / cid
    return d / OUTPUT if (d / FILE).is_file() else None


def output_dirs(folder: Path) -> List[Path]:
    """Every output folder in the characters folder, including those of deleted characters."""
    return sorted(p for p in Path(folder).glob(f"*/{OUTPUT}") if p.is_dir())


def load(path: Path) -> Character:
    """Read a ``character.toml`` (its folder name is the id)."""
    path = Path(path)
    with open(path, "rb") as f:
        data = tomllib.load(f)

    def text(key: str) -> str:
        v = data.get(key, "")
        return v.strip() if isinstance(v, str) else ""

    loras = data.get("loras", [])
    if isinstance(loras, str):
        loras = [loras]
    try:
        chain, disabled = split_chain(parse_chain_items(item for item in loras if isinstance(item, str)))
    except ValueError as e:
        raise ValueError(f"{path}: loras: {e}") from None
    tags = data.get("tags", [])
    cid = path.parent.name if path.name == FILE else path.stem
    return Character(
        id=cid, name=text("name") or cid, prompt=text("prompt"), negative=text("negative"),
        loras=chain, disabled_loras=disabled, description=text("description"),
        tags=[t.strip() for t in tags if isinstance(t, str) and t.strip()] if isinstance(tags, list) else [],
        notes=text("notes"), cover=text("cover") or None, path=path)


def load_all(folder: Path) -> Tuple[List[Character], List[str]]:
    """Every character in ``folder``, sorted by name, and an error message per file
    that couldn't be read."""
    chars, errors = [], []
    folder = Path(folder)
    if folder.is_dir():
        errors += migrate(folder)
        for p in sorted(folder.glob(f"*/{FILE}")):
            try:
                chars.append(load(p))
            except (OSError, ValueError, tomllib.TOMLDecodeError) as e:
                errors.append(f"{p.name}: {e}")
    chars.sort(key=lambda c: c.name.lower())
    return chars, errors


def find(name: str, folder: Path) -> Character:
    """A character by id or name (case-insensitive, unique prefix allowed)."""
    chars, errors = load_all(folder)
    low = name.strip().lower()
    for key in (lambda c: c.id, lambda c: c.name.lower()):
        hits = [c for c in chars if key(c) == low]
        if len(hits) == 1:
            return hits[0]
    hits = [c for c in chars if c.id.startswith(low) or c.name.lower().startswith(low)]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise ValueError(f"character {name!r} is ambiguous: {', '.join(c.name for c in hits)}")
    known = ", ".join(c.id for c in chars) or "none"
    extra = f" ({len(errors)} file(s) couldn't be read)" if errors else ""
    raise ValueError(f"no character {name!r} in {folder} (known: {known}){extra}")


def toml_str(s: str) -> str:
    s = "".join(ch for ch in s if ch in "\n\t" or ord(ch) >= 32)
    if "\n" in s and "'''" not in s:
        return f"'''\n{s}'''"
    return json.dumps(s, ensure_ascii=False)  # a JSON string is a valid TOML basic string


def migrate(folder: Path) -> List[str]:
    """Move characters stored the old way (``<id>.toml`` and ``<id>.jpg`` in ``folder``) into
    their own folders. Returns an error message per character that couldn't be moved."""
    errors = []
    for old in sorted(Path(folder).glob("*.toml")):
        cid = old.stem
        dest = old.parent / cid
        if (dest / FILE).exists():
            errors.append(f"{old.name}: not moved, {cid}/{FILE} already exists")
            continue
        try:
            char = load(old)
            dest.mkdir(exist_ok=True)
            cover = char.cover_path() if char.cover else next(  # the named cover, else <id>.jpg / ...
                (p for p in (old.parent / f"{cid}{x}" for x in _COVER_SUFFIXES) if p.is_file()), None)
            if cover and cover.parent == old.parent and cover.stem == cid:
                os.replace(cover, dest / f"{COVER}{cover.suffix.lower()}")
                char = dataclasses.replace(char, cover=None)
            elif cover:  # an image elsewhere: keep pointing at it
                char = dataclasses.replace(char, cover=str(cover.resolve()))
            os.replace(old, dest / FILE)
            if char.cover != load(dest / FILE).cover:
                save(char, folder)
        except (OSError, ValueError, tomllib.TOMLDecodeError) as e:
            errors.append(f"{old.name}: not moved to {cid}/: {e}")
    return errors


def save(char: Character, folder: Path) -> Character:
    """Write ``char`` to ``folder/<id>/character.toml`` (atomically). Returns it with ``path`` set."""
    folder = Path(folder) / char.id
    folder.mkdir(parents=True, exist_ok=True)
    lines = [f"name = {toml_str(char.name)}"]
    if char.description:
        lines.append(f"description = {toml_str(char.description)}")
    if char.tags:
        lines.append(f"tags = [{', '.join(toml_str(t) for t in char.tags)}]")
    lines.append(f"prompt = {toml_str(char.prompt)}")
    if char.negative:
        lines.append(f"negative = {toml_str(char.negative)}")
    if char.loras or char.disabled_loras:
        items = format_chain_items(merge_chain(char.loras, char.disabled_loras))
        lines.append(f"loras = [{', '.join(toml_str(i) for i in items)}]")
    if char.cover:
        lines.append(f"cover = {toml_str(char.cover)}")
    if char.notes:
        lines.append(f"notes = {toml_str(char.notes)}")
    path = folder / FILE
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, path)
    return dataclasses.replace(char, path=path)


def delete(char: Character) -> None:
    """Remove the character's file and its stored cover, and its folder if nothing else is in
    it. The images made with it (its output folder) are kept."""
    remove_cover(char)
    if char.path:
        char.path.unlink(missing_ok=True)
        try:
            char.path.parent.rmdir()
        except OSError:
            pass  # not empty: its output folder, or files the user put there


def remove_cover(char: Character) -> Character:
    """Delete the stored cover (not one that points elsewhere) and clear ``cover``."""
    stored = char.stored_cover()
    if stored:
        stored.unlink(missing_ok=True)
    return dataclasses.replace(char, cover=None)


def set_cover(char: Character, image_path: Path, folder: Path) -> Character:
    """Store a downscaled copy of ``image_path`` as ``<id>/cover.jpg`` and point the cover at it."""
    from PIL import Image
    folder = Path(folder) / char.id
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        im.thumbnail((COVER_SIZE, COVER_SIZE), Image.Resampling.LANCZOS)
        dest = folder / f"{COVER}.jpg"
        tmp = folder / f".{COVER}.jpg.tmp"
        im.save(tmp, format="JPEG", quality=92)
        os.replace(tmp, dest)  # the source may be the current cover
    for suffix in _COVER_SUFFIXES:  # a stored cover in another format is replaced by this one
        other = folder / f"{COVER}{suffix}"
        if other != dest:
            other.unlink(missing_ok=True)
    return dataclasses.replace(char, cover=dest.name)


# ------------------------------------------------------------------ generating
def join_tags(*parts: Optional[str]) -> str:
    """Join comma-separated tag strings, skipping empty ones."""
    return ", ".join(p.strip().rstrip(",").strip() for p in parts if p and p.strip().rstrip(",").strip())


def _lora_key(name: str) -> str:
    return os.path.splitext(os.path.basename(name))[0].lower()


def compose(s: Settings, char: Optional[Character], prompt: str, negative: Optional[str],
            workflow_loras: Optional[List[Lora]] = None) -> Tuple[Settings, str, Optional[str]]:
    """Settings, prompt and negative for generating ``prompt`` (the scene) with ``char``.

    ``workflow_loras`` (``workflow.get_loras``) is the chain to add to when ``s.loras`` is
    None (the workflow's own LoRAs). A LoRA in both chains keeps the character's strength.
    """
    if char is None:
        return s, prompt, negative
    prompt = join_tags(char.prompt, prompt)
    if char.negative:
        negative = join_tags(negative if negative is not None else s.neg_template, char.negative)
    if char.loras:
        base = s.loras if s.loras is not None else list(workflow_loras or [])
        mine = {_lora_key(n) for n, _ in char.loras}
        s = dataclasses.replace(s, loras=list(char.loras) + [l for l in base if _lora_key(l[0]) not in mine])
    return s, prompt, negative


def strip_character(prompt: str, loras: Optional[List[Lora]], char: Character) -> Tuple[str, Optional[List[Lora]]]:
    """Undo ``compose`` on a stored prompt and LoRA chain: (scene prompt, other LoRAs)."""
    base = join_tags(char.prompt)
    if base and prompt.startswith(base):
        prompt = prompt[len(base):].lstrip().lstrip(",").lstrip()
    if loras is not None and char.loras:
        mine = {_lora_key(n) for n, _ in char.loras}
        loras = [l for l in loras if _lora_key(l[0]) not in mine]
    return prompt, loras


def describe(char: Character) -> str:
    """One line for listings: id, name and LoRAs."""
    extra = f"  [{format_loras(char.loras)}]" if char.loras else ""
    return f"{char.id:<20} {char.name}{extra}"
