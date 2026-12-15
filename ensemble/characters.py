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
    default_outfit = "courier"       # the outfit it opens on (optional)

    [[outfits]]                      # optional, any number; after every other key
    id = "courier"                   # kept on rename (images record it); slug of the name if missing
    name = "Courier"
    prompt = "black bomber jacket, cargo pants"
    negative = ""
    loras = ["nyx-courier-lora:0.6"]

The folder name is the character's id. It is set when the character is created and kept
when it is renamed, because images record it (PNG text chunk ``character``) to link back
to their character. The older layout, ``<id>.toml`` and ``<id>.jpg`` directly in the
characters folder, is moved into folders when the folder is loaded (``migrate``).

Outfits only add to the base prompt, never replace part of it, so a character with outfits
keeps clothing out of its base prompt. "No outfit" (the base prompt alone) is always a valid
choice. Images record the outfit id (PNG text chunk ``outfit``) beside the character's.

Generating with a character (``compose``): the prompt is the character's prompt, then the
outfit's, then the scene prompt, then the config's quality template; the character's and
then the outfit's negative are added to the negative; the character's and then the outfit's
LoRAs go first in the LoRA chain.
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
OUTFIT_KEY = "outfit"     # PNG text chunk holding the outfit id
NO_OUTFIT = "none"        # never an outfit id: names "no outfit" (CLI --outfit none, GUI settings)
FILE = "character.toml"   # in the character's folder
COVER = "cover"           # stored cover: cover.jpg (or .png / .webp) in the character's folder
OUTPUT = "output"         # images generated with the character
COVER_SIZE = 768          # covers are stored at most this many pixels on the long side
_COVER_SUFFIXES = (".jpg", ".png", ".webp")


@dataclass
class Outfit:
    """Clothing (and anything else) added after the character's base prompt."""
    id: str
    name: str
    prompt: str = ""
    negative: str = ""
    loras: List[Lora] = field(default_factory=list)
    disabled_loras: List[DisabledLora] = field(default_factory=list)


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
    outfits: List[Outfit] = field(default_factory=list)
    default_outfit: Optional[str] = None  # an outfit id
    path: Optional[Path] = None  # its character.toml, once saved or loaded

    def outfit(self, oid: Optional[str]) -> Optional[Outfit]:
        """The outfit with id ``oid`` (None if it has none such)."""
        return next((o for o in self.outfits if o.id == oid), None) if oid else None

    def default(self) -> Optional[Outfit]:
        """The outfit it opens on, if that still exists."""
        return self.outfit(self.default_outfit)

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

    def full_prompt(self, template: Optional[str] = None, outfit: Optional[Outfit] = None) -> str:
        """The prompt as it is sent with no scene: base prompt + outfit + quality template."""
        return join_tags(self.prompt, outfit.prompt if outfit else None, template)

    def search_text(self) -> str:
        outfits = [f"{o.name} {o.prompt}" for o in self.outfits]
        return "\n".join([self.name, self.description, " ".join(self.tags), self.prompt, self.notes,
                          *outfits]).lower()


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

    try:
        chain, disabled = _read_chain(data)
    except ValueError as e:
        raise ValueError(f"{path}: loras: {e}") from None
    tags = data.get("tags", [])
    cid = path.parent.name if path.name == FILE else path.stem
    outfits = []
    raw = data.get("outfits", [])
    for n, o in enumerate(raw if isinstance(raw, list) else [], 1):
        if not isinstance(o, dict):
            continue
        def otext(key: str) -> str:
            v = o.get(key, "")
            return v.strip() if isinstance(v, str) else ""
        name = otext("name") or otext("id") or f"Outfit {n}"
        oid = otext("id")
        if not oid or oid == NO_OUTFIT or any(x.id == oid for x in outfits):
            oid = new_outfit_id(outfits, oid or name)
        try:
            ochain, odisabled = _read_chain(o)
        except ValueError as e:
            raise ValueError(f"{path}: outfit {name!r}: loras: {e}") from None
        outfits.append(Outfit(oid, name, otext("prompt"), otext("negative"), ochain, odisabled))
    default = text("default_outfit")
    return Character(
        id=cid, name=text("name") or cid, prompt=text("prompt"), negative=text("negative"),
        loras=chain, disabled_loras=disabled, description=text("description"),
        tags=[t.strip() for t in tags if isinstance(t, str) and t.strip()] if isinstance(tags, list) else [],
        notes=text("notes"), cover=text("cover") or None, outfits=outfits,
        default_outfit=default if any(o.id == default for o in outfits) else None, path=path)


def _read_chain(data: dict) -> Tuple[List[Lora], List[DisabledLora]]:
    loras = data.get("loras", [])
    if isinstance(loras, str):
        loras = [loras]
    if not isinstance(loras, list):
        return [], []
    return split_chain(parse_chain_items(item for item in loras if isinstance(item, str)))


def new_outfit_id(outfits: List[Outfit], name: str) -> str:
    """A slug of ``name`` that no outfit in ``outfits`` uses (and never ``NO_OUTFIT``)."""
    base = slugify(name, "outfit")
    if base == NO_OUTFIT:
        base = "none-outfit"
    taken = {o.id for o in outfits}
    oid, n = base, 2
    while oid in taken:
        oid, n = f"{base}-{n}", n + 1
    return oid


def find_outfit(char: Character, name: str) -> Optional[Outfit]:
    """An outfit of ``char`` by id or name (case-insensitive, unique prefix allowed);
    None for ``none`` (no outfit). ValueError naming the valid ones if there's no match."""
    low = name.strip().lower()
    if low in (NO_OUTFIT, ""):
        return None
    for key in (lambda o: o.id, lambda o: o.name.lower()):
        hits = [o for o in char.outfits if key(o) == low]
        if len(hits) == 1:
            return hits[0]
    hits = [o for o in char.outfits if o.id.startswith(low) or o.name.lower().startswith(low)]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise ValueError(f"outfit {name!r} of {char.name} is ambiguous: {', '.join(o.id for o in hits)}")
    known = ", ".join(o.id for o in char.outfits)
    raise ValueError(f"{char.name} has no outfit {name!r} " +
                     (f"(known: {known}, or none)" if known else "(it has no outfits)"))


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
    if char.default():
        lines.append(f"default_outfit = {toml_str(char.default_outfit)}")
    for o in char.outfits:  # tables last: every key after them would belong to the table
        lines += ["", "[[outfits]]", f"id = {toml_str(o.id)}", f"name = {toml_str(o.name)}",
                  f"prompt = {toml_str(o.prompt)}"]
        if o.negative:
            lines.append(f"negative = {toml_str(o.negative)}")
        if o.loras or o.disabled_loras:
            items = format_chain_items(merge_chain(o.loras, o.disabled_loras))
            lines.append(f"loras = [{', '.join(toml_str(i) for i in items)}]")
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
            workflow_loras: Optional[List[Lora]] = None,
            outfit: Optional[Outfit] = None) -> Tuple[Settings, str, Optional[str]]:
    """Settings, prompt and negative for generating ``prompt`` (the scene) with ``char``
    wearing ``outfit`` (one of its outfits, or None).

    ``workflow_loras`` (``workflow.get_loras``) is the chain to add to when ``s.loras`` is
    None (the workflow's own LoRAs). A LoRA in both chains keeps the character's (or the
    outfit's) strength; one in both the character's and the outfit's keeps the character's.
    """
    if char is None:
        return s, prompt, negative
    prompt = join_tags(char.prompt, outfit.prompt if outfit else None, prompt)
    extra = join_tags(char.negative, outfit.negative if outfit else None)
    if extra:
        negative = join_tags(negative if negative is not None else s.neg_template, extra)
    front = _own_loras(char, outfit)
    if front:
        base = s.loras if s.loras is not None else list(workflow_loras or [])
        mine = {_lora_key(n) for n, _ in front}
        s = dataclasses.replace(s, loras=front + [l for l in base if _lora_key(l[0]) not in mine])
    return s, prompt, negative


def _own_loras(char: Character, outfit: Optional[Outfit]) -> List[Lora]:
    """The character's LoRAs, then the outfit's that the character doesn't already have."""
    mine = {_lora_key(n) for n, _ in char.loras}
    return list(char.loras) + [l for l in (outfit.loras if outfit else []) if _lora_key(l[0]) not in mine]


def strip_character(prompt: str, loras: Optional[List[Lora]], char: Character,
                    outfit: Optional[Outfit] = None) -> Tuple[str, Optional[List[Lora]]]:
    """Undo ``compose`` on a stored prompt and LoRA chain: (scene prompt, other LoRAs).

    It relies on the prompt starting with the character's (and outfit's) current prompt: if
    the outfit's prompt was edited since, only the character's base prompt is removed."""
    for base in (join_tags(char.prompt, outfit.prompt if outfit else None), join_tags(char.prompt)):
        if base and prompt.startswith(base):
            prompt = prompt[len(base):].lstrip().lstrip(",").lstrip()
            break
    front = _own_loras(char, outfit)
    if loras is not None and front:
        mine = {_lora_key(n) for n, _ in front}
        loras = [l for l in loras if _lora_key(l[0]) not in mine]
    return prompt, loras


def strip_negative(negative: str, char: Character, outfit: Optional[Outfit] = None) -> str:
    """Undo ``compose`` on a stored negative: what remains without the character's and outfit's additions."""
    for extra in (join_tags(char.negative, outfit.negative if outfit else None), join_tags(char.negative)):
        if extra and negative.endswith(extra):
            return negative[:-len(extra)].rstrip().rstrip(",").rstrip()
    return negative


def png_text(char: Optional[Character], outfit: Optional[Outfit] = None) -> Optional[dict]:
    """The PNG text chunks recording ``char`` and ``outfit`` (None without a character)."""
    if char is None:
        return None
    return {PNG_KEY: char.id, **({OUTFIT_KEY: outfit.id} if outfit else {})}


def describe(char: Character) -> str:
    """Listing lines: id, name and LoRAs, then one indented line per outfit (``*``: default)."""
    extra = f"  [{format_loras(char.loras)}]" if char.loras else ""
    lines = [f"{char.id:<20} {char.name}{extra}"]
    for o in char.outfits:
        mark = "*" if o.id == char.default_outfit else " "
        loras = f"  [{format_loras(o.loras)}]" if o.loras else ""
        lines.append(f"  {mark} {o.id:<17} {o.name}{loras}")
    return "\n".join(lines)
