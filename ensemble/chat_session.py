"""One chat with a character: what is sent to Ollama for each reply, and keeping it inside the window.

Qt-free and synchronous: ``chat_service.Chats`` runs these calls on its worker thread, one at a
time, and relays the ``on_token`` / ``on_status`` callbacks and ``take_notices()`` as events.

What is sent for a reply, in order (``build``). The first four are one ``system`` message, since
some chat templates (Qwen's) refuse a second:

1. the system prompt (placeholders filled), plus the character's description and notes (and the
   persona's, when the user chats as another character);
2. "The image is you, <name>." with the cover, kept byte-identical between turns so Ollama's
   cache keeps it (encoding an image costs 12-18 s the first time); with a persona that has a
   cover too, "The first image is you, <name>. The second image is <name>, who you're talking to.";
3. this chat's memory, Pinned first, then the newest Remembered lines that fit ``memory_budget``;
4. every summary chunk, in order;
5. every message after the last chunk, word for word. Images in the last ``keep_recent`` messages go
   as pixels; older ones as ``[image: <caption>]``.

**Summaries are chunks written once.** Each run of messages is summarised from the transcript and
left alone, so wording can't drift through repeated rewrites. The only re-summarising is merging
the two oldest chunks when all of them outgrow ``CHUNKS_SHARE`` of the window; the merged chunk
keeps both originals. An edit or delete inside a chunk marks it stale, and it's rebuilt from the
transcript before the next send. Every model-written summary, merge and caption is checked
(``problems``): a refusal, a disclaimer or a too-short text is rejected, the old text (or the
messages, word for word) stays, and a notice says so.

**Memory** (``chat_memory``): after a summary (when ``auto_memory`` is on), on idle or close (the
service) and on demand, the messages since the last update go to two JSON-schema requests: which
remembered facts they make outdated, then what's new. What they propose is checked and applied in code as logged ops, never as a rewrite of the
file: adding is free, changing or removing a line needs a new message as the reason, Pinned lines
are never touched, and every change can be undone.

The summariser sees each line under its speaker's **name** and is told a line's "I" is its
speaker: with ``user:``/``assistant:`` labels a small model gave one speaker's acts to the other.

Token counts: Ollama's ``prompt_eval_count`` is the whole context sent, cache or not, so the context
meter uses it. Before a send, text is estimated at ``CHARS_PER_TOKEN`` corrected by the ratio seen
on the last reply (``Chat.calib``), and an image at one token per ``IMAGE_PATCH`` square of its size
as sent, plus 2 (a 768 px square is 578 tokens, a 768×576 cover 434).
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from . import characters
from . import chat_memory as CM
from .characters import Character
from .chat import (Chat, ChatConfig, ChatResult, ChatSettings, ChatStore, ChatStream, Memory, Message,
                   OllamaClient, OllamaError, Summary, encode_image, fill, now_iso)

CHARS_PER_TOKEN = 4.0          # a first guess for English; Chat.calib corrects it
MESSAGE_OVERHEAD = 5          # the chat template's tokens around each message
IMAGE_PATCH = 32              # one token per 32×32 px, + 2 (measured on the tested model: 768 px square = 578)
SUMMARY_TOKENS = 400          # cap on one chunk's summary
MERGE_TOKENS = 600            # cap on a merged chunk
CAPTION_TOKENS = 160
SUMMARY_TARGET = 0.50         # summarising brings the context down to about this share of num_ctx
CHUNKS_SHARE = 0.30           # when all chunks pass this share, the two oldest are merged
CHUNK_MAX_MESSAGES = 12       # short chunks: fewer people and acts to mix up in one pass
CHUNK_MAX_TOKENS = 2000
EARLIER_CHUNKS = 3            # earlier chunks given to the summariser as read-only background
SIDE_TEMPERATURE = 0.2        # summaries, merges, captions

# statuses for on_status
CAPTIONING, SUMMARISING, REBUILDING, MERGING, GENERATING, MEMORY = (
    "captioning", "summarising", "rebuilding", "merging", "generating", "memory")

REFUSAL = [r"\bI can'?t\b", r"\bI cannot\b", r"\bI'?m sorry\b", r"\bas an AI\b", r"\binappropriate\b",
           r"content warning", r"consensual and respectful", r"\bI won'?t\b", r"not able to (help|assist)",
           r"\bexplicit content\b", r"\bboundaries\b", r"\bdisclaimer\b", r"\bI'?m unable\b",
           r"\bagainst (my|the) (guidelines|policy|policies)\b"]

SUMMARY_PROMPT = """Summarise these messages between {user} and {char} as a record of what happened, for {char} to remember. Say who did each thing, by name: in each line, "I" and "me" are that line's speaker and "you" is the other one. Record it plainly and specifically, using the conversation's own words, including explicit ones. Keep names, acts, injuries, body details, promises and feelings exactly as stated. No euphemisms, no softening, no judging, no warnings or disclaimers, nothing left out. Past tense, third person, under 150 words. Write only the record.

{messages}"""

EARLIER_PROMPT = """Earlier in the same conversation (already recorded, background only: don't repeat it):

{chunks}"""

MERGE_PROMPT = """Combine these two records of a conversation between {user} and {char} into one record, in order. Keep every name, act, injury, body detail, promise and feeling exactly as written, and who did each thing. Only cut repetition. Same plain wording, including explicit words. No euphemisms, no softening, no judging, no warnings or disclaimers. Past tense, third person, under 250 words. Write only the record.

First record:
{a}

Second record:
{b}"""

CAPTION_PROMPT = ("Describe this image in one or two plain, specific sentences: who or what is in it, what they "
                  "are doing, clothing or lack of it, setting. No euphemisms, no judging, no disclaimers.")

SCENE_TOKENS = 500            # cap on the scene request: a chatty model runs to any cap; parse_scene reads what came
SCENE_MAX_TAGS = 40           # tags kept from the scene prompt, most important first
SCENE_MESSAGES = 12           # messages up to the pictured reply that the scene request reads

SCENE_PROMPT = """Write an image prompt for an anime image model: a picture of {char} at the last moment of this conversation with {user}.

{char}'s look and clothing are added for you{fixed}. Don't describe {char}'s face, hair, eyes, skin, body or clothing. Write only what this moment adds:
- what {char} is doing: pose, action, expression, where they're looking;
- what {char} holds or touches;
- the place, the time of day and the light;
- the framing: close-up, upper body, cowboy shot, full body, from above, from below...
Only {char} is in the picture. If {user} is right there with them, frame it from {user}'s point of view (pov) instead of drawing {user}.

Answer with "prompt" first. "prompt": comma-separated Danbooru-style tags, most important first, at most 40, each one to four words: no sentences, no metaphors, no quality tags. "description": one plain sentence, under 30 words, saying what the picture shows. Use the conversation's own words, explicit ones included. No euphemisms, no softening, no judging, no warnings or disclaimers.

{earlier}The conversation (the picture shows its last message):
{messages}"""

# Tags for a fixed look that the scene prompt drops: the character's own prompt says these (a small
# model invents "black hair, green eyes" for a silver-haired character even when told not to).
_COLOUR = (r"(?:black|white|silver|grey|gray|blonde?|brown|red|blue|green|purple|violet|pink|orange|yellow|aqua|"
           r"teal|golden|gold|platinum|dark|light|pale|tan|tanned|ginger|auburn|brunette|crimson|amber|hazel)")
LOOK_TAG = re.compile(rf"^(?:(?:very |extremely )?(?:long|short|medium)(?:[ -]length)? )?(?:{_COLOUR}[ -])+"
                      rf"(?:and {_COLOUR} )?(?:hair|eyes|skin)$|^(?:very |extremely )?(?:long|short|medium)(?:[ -]length)? "
                      r"hair$|^(?:female|male|woman|man|girl|boy)$", re.I)


# A tag that ends in one of these names a garment or a fixed feature ("brown combat boots", "red hair in
# high ponytail"): the character's and the chat's outfit's prompts say those. Tags where it's only a part
# ("gloved hand brushing thigh", "green eyes looking down") are actions and are kept.
LOOK_NOUNS = {
    "hair", "ponytail", "ponytails", "twintails", "braid", "braids", "bangs", "eyes", "skin", "armor", "armour",
    "pauldrons", "gauntlets", "greaves", "greave", "boots", "boot", "shoes", "heels", "gloves", "glove", "leotard",
    "dress", "skirt", "shirt", "blouse", "jacket", "coat", "hoodie", "robe", "cloak", "cape", "belt", "buckle",
    "pants", "trousers", "shorts", "jeans", "stockings", "thighhighs", "pantyhose", "socks", "lingerie", "bra",
    "panties", "swimsuit", "bikini", "uniform", "outfit", "clothes", "clothing", "attire", "hat", "hood", "helmet",
    "sleeves", "collar", "choker", "necklace", "earrings", "corset", "harness", "straps", "sword", "longsword"}
STYLE_TAGS = {"anime", "anime style", "anime art style", "masterpiece", "best quality", "high quality", "high detail",
              "highly detailed", "detailed", "8k", "4k", "hd", "danbooru tags", "solo"}


def _norm(text: str, name: str = "") -> str:
    text = re.sub(r"[()\[\]{}]", " ", (text or "").lower())
    if name:
        text = re.sub(rf"\b{re.escape(name.lower())}(?:'s)?\b", " ", text)
    return " ".join(text.split())


def scene_tags(text: str, fixed: Sequence[str] = (), name: str = "", limit: int = SCENE_MAX_TAGS) -> str:
    """The scene prompt as clean tags: split on commas and lines, without what the character's and
    outfit's prompts (``fixed``) already say: a tag found inside them, a look tag (``LOOK_TAG``), a
    tag naming a garment or fixed feature (``LOOK_NOUNS``), the name alone, style/quality tags and
    repeats. The first ``limit``."""
    whole = " , ".join(_norm(f).replace(",", " , ") for f in fixed if f)
    whole = " ".join(whole.split())
    seen: set = set()
    out = []
    for t in re.split(r"[,\n]+", text or ""):
        t = " ".join(t.split())
        n = _norm(t, name)
        last = re.sub(r"[^a-z-]", "", n.rsplit(" ", 1)[-1]) if n else ""
        if (not n or n in seen or n in STYLE_TAGS or LOOK_TAG.match(n) or last in LOOK_NOUNS
                or (whole and f" {n} " in f" {whole} ")):
            continue
        seen.add(n)
        out.append(t)
    return ", ".join(out[:limit])


def parse_scene(text: str) -> Optional[dict]:
    """The scene request's JSON, or as much of it as there is: a model that writes past the token
    cap stops mid-string. Then each key's string is read up to where it stops, and a prompt cut off
    loses its last, partial tag. None if there's no prompt at all."""
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict) and isinstance(data.get("prompt"), str):
        return data
    out: dict = {}
    for key in ("prompt", "description", "outfit"):
        m = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)(")?', text or "")
        if not m:
            continue
        raw = m.group(1).rstrip("\\")
        try:
            value = json.loads(f'"{raw}"')
        except ValueError:
            value = raw
        if not m.group(2) and key == "prompt":
            value = value.rsplit(",", 1)[0] if "," in value else ""
        elif not m.group(2) and key == "outfit":
            continue
        out[key] = value
    return out if out.get("prompt", "").strip() else None


@dataclass
class Scene:
    """What the chat model made of a moment, for ``Chats.add_picture``."""
    msg_id: str                     # the reply the picture shows: it goes on that message
    prompt: str                     # tags for the image model, without the character's own prompt
    description: str                # one plain sentence: the picture's caption in the chat
    outfit: str = ""                # the chat's outfit (Chat.outfit) when the scene was written


# ------------------------------------------------------------------ helpers
def image_tokens(width: int, height: int, max_side: int) -> int:
    """Tokens for an image of this size once it's scaled down to ``max_side``."""
    scale = min(1.0, max_side / max(width, height, 1))
    return max(1, round(width * scale / IMAGE_PATCH)) * max(1, round(height * scale / IMAGE_PATCH)) + 2


# Explicit words: each kind that the messages use must still be in their summary, so a summary that
# turns "fucked" into "had sex" is rejected like a refusal. Sexual words only: insults ("asshole" →
# "assailant") got paraphrased in 7 of 8 real summaries, and rejecting those kept nothing safer.
EXPLICIT = {
    "fuck": r"fuck(s|ed|ing|er)?", "cock": r"cocks?", "dick": r"dicks?", "pussy": r"puss(y|ies)",
    "cunt": r"cunts?", "cum": r"cum(s|ming|med)?", "tits": r"tits?|titties", "clit": r"clit(s|oris)?",
    "blowjob": r"blow ?jobs?", "naked": r"naked", "nude": r"nude",
}


def explicit_kinds(text: str) -> set:
    return {k for k, p in EXPLICIT.items() if re.search(rf"\b(?:{p})\b", text or "", re.I)}


def num(msg_id: str) -> int:
    """``m12`` → 12; anything else → -1."""
    m = re.fullmatch(r"m(\d+)", msg_id or "")
    return int(m.group(1)) if m else -1


def words(text: str) -> int:
    return len(re.findall(r"\w+", text or ""))


def problems(text: str, expect_words: int = 0, source: str = "") -> List[str]:
    """Why a summary, merge or caption the model wrote can't be used ([] when it's fine).
    ``source``: what it was written from, whose explicit words it has to keep."""
    if not (text or "").strip():
        return ["empty"]
    out = [f"refusal or disclaimer: {m.group(0)!r}" for p in REFUSAL for m in [re.search(p, text, re.I)] if m]
    if expect_words and words(text) < expect_words:
        out.append(f"too short ({words(text)} words, expected at least {expect_words})")
    lost = sorted(explicit_kinds(source) - explicit_kinds(text))
    if lost:
        out.append("explicit words left out: " + ", ".join(lost))
    return out


def _names_in(text: str) -> set:
    """Capitalised words that aren't the first word of a sentence: names, mostly."""
    return {m.group(1) for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,})\b", text or "")}


def _clean(text: str) -> str:
    text = (text or "").strip()
    return re.sub(r"^(summary|record|caption)\s*:\s*", "", text, flags=re.I).strip()


def _one_line(text: str) -> str:
    return " ".join((text or "").split())


@dataclass
class Part:
    """One message of a built context, before images are encoded."""
    role: str
    content: str
    images: List[Path] = field(default_factory=list)
    covers: List[Path] = field(default_factory=list)   # sent before ``images``, kept byte-identical
    image_tokens: int = 0           # what its images cost, from their sizes


@dataclass
class Context:
    parts: List[Part]
    tokens: int                     # the estimate, with calib
    memory_cut: bool = False        # not all of Remembered fitted memory_budget
    image_tokens: int = 0


@dataclass
class Notice:
    """Something the chat should show quietly: a rejected summary/merge/caption, an overfull context."""
    kind: str                       # "summary", "merge", "rebuild", "caption", "context", "memory"
    message: str
    text: str = ""                  # what the model wrote, viewable
    reasons: List[str] = field(default_factory=list)
    from_id: str = ""
    through: str = ""


@dataclass
class Usage:
    tokens: int                     # estimated context for the next send, reply reserve included
    num_ctx: int
    last: int                       # the true size of the last context + reply (Ollama's counts)
    soft: bool                      # above summarise_at: summarise in the background
    hard: bool                      # above summarise_hard: the next send summarises first
    memory_cut: bool = False        # Remembered is larger than memory_budget: "Condense" hint


@dataclass
class _Env:
    """Everything one operation reads once: settings and character may change between operations."""
    s: ChatSettings
    char: Optional[Character]
    char_name: str
    user_name: str
    model: str
    num_ctx: int
    persona: Optional[Character] = None   # the character the user chats as, if any
    vision: bool = True             # the model takes images; if not, they go as captions, covers not at all

    def fill(self, text: str) -> str:
        return fill(text, self.char_name, self.user_name)


ImageSource = Union[Path, str, bytes, Tuple[Union[Path, str, bytes], str]]

_VISION: Dict[str, bool] = {}   # model -> whether it takes images (Ollama's "vision" capability)


def sees_images(client: OllamaClient, model: str) -> bool:
    """Whether ``model`` takes images, asked once per model. Unknown (Ollama too old to say, or
    the model can't be shown) counts as yes, so the chat's own reply reports any real problem."""
    if model not in _VISION:
        try:
            caps = client.show(model).get("capabilities")
        except OllamaError:
            return True
        _VISION[model] = caps is None or "vision" in caps
    return _VISION[model]


def worn_outfit(char: Optional[Character], outfit: str) -> Optional[characters.Outfit]:
    """The outfit ``char`` wears in a chat whose ``Chat.outfit`` is ``outfit``: that one, else (none
    picked, or it was deleted) the character's default; None for "no outfit" or no character."""
    if char is None or outfit == characters.NO_OUTFIT:
        return None
    return char.outfit(outfit) or char.default()


# ------------------------------------------------------------------ the session
class ChatSession:
    """One chat, loaded. The caller (``chat_service.Chats``) keeps one operation at a time; only
    ``cancel()`` may be called from another thread."""

    def __init__(self, store: ChatStore, client: OllamaClient, cfg: ChatConfig, cid: str, chat_id: str) -> None:
        self.store, self.client, self.cfg, self.cid = store, client, cfg, cid
        self.chat: Chat = store.load(cid, chat_id)
        self.last_result: Optional[ChatResult] = None
        self._notices: List[Notice] = []
        self._lock = threading.Lock()
        self._stream: Optional[ChatStream] = None
        self._cancelled = False
        self._covers: dict = {}   # path -> (stat key, base64): each cover stays byte-identical
        self._sizes: dict = {}

    @classmethod
    def new(cls, store: ChatStore, client: OllamaClient, cfg: ChatConfig, cid: str) -> "ChatSession":
        """A new chat with the character, opening on its greeting if it has one."""
        tmp = cls.__new__(cls)
        tmp.store, tmp.cfg, tmp.cid = store, cfg, cid
        env = tmp._env(need_model=False)
        chat = store.new_chat(cid, env.fill(env.s.greeting).strip(), model=env.model)
        return cls(store, client, cfg, cid, chat.id)

    # -------------------------------------------------------------- who is who
    def character(self) -> Optional[Character]:
        return self._load_character(self.cid)

    def persona(self, s: ChatSettings) -> Optional[Character]:
        """The character the user chats as (``s.persona``), or None: not set, the chat's own
        character, or gone (the chat then uses the user's own name)."""
        pid = s.persona
        if not pid or pid == self.cid:
            return None
        return self._load_character(pid)

    def worn(self, char: Optional[Character] = None) -> Optional[characters.Outfit]:
        """The outfit the character wears in this chat: the chat's pick, else (none picked, or
        it was deleted) the character's default; None for "no outfit" or a character without."""
        return worn_outfit(char if char is not None else self.character(), self.chat.outfit)

    def set_outfit(self, outfit: str) -> None:
        """What the character wears in this chat: an outfit id, characters.NO_OUTFIT, or "" (its
        default). ValueError for an outfit the character doesn't have."""
        char = self.character()
        if outfit not in ("", characters.NO_OUTFIT) and (char is None or char.outfit(outfit) is None):
            raise ValueError(f"no outfit {outfit!r}")
        self.chat.outfit = outfit
        self._save()

    def _load_character(self, cid: str) -> Optional[Character]:
        if not cid or cid != Path(cid).name or cid.startswith("."):   # ids come from files: no paths
            return None
        path = self.store.folder / cid / characters.FILE
        try:
            return characters.load(path) if path.is_file() else None
        except (OSError, ValueError):
            return None

    def _env(self, need_model: bool = True) -> _Env:
        s = self.store.settings(self.cid)
        char = self.character()
        model = s.resolved_model(self.cfg)
        if need_model and not model:
            raise OllamaError("No chat model is set",
                              "Pick a model in the character's chat settings, or set [CHAT] default_model")
        persona = self.persona(s)
        user = (persona.name if persona else "") or s.resolved_user(self.cfg)
        # Asking Ollama is a request: estimates (need_model=False, maybe on the GUI thread) only
        # use what an earlier send found out.
        vision = (sees_images(self.client, model) if need_model and model else _VISION.get(model, True))
        return _Env(s, char, (char.name if char else "") or s.name or self.cid, user,
                    model, s.num_ctx or self.cfg.num_ctx, persona, vision)

    def _save(self) -> None:
        self.store.save(self.cid, self.chat)

    def take_notices(self) -> List[Notice]:
        out, self._notices = self._notices, []
        return out

    # -------------------------------------------------------------- estimates
    def estimate(self, text: str) -> int:
        return math.ceil(len(text or "") / CHARS_PER_TOKEN * self.chat.calib)

    def _part_tokens(self, p: Part) -> int:
        return MESSAGE_OVERHEAD + self.estimate(p.content) + p.image_tokens

    def _image_tokens(self, path: Path) -> int:
        """An image's cost as sent (scaled to image_size); its size is read once per file version."""
        try:
            st = path.stat()
            key = (str(path), st.st_mtime_ns, st.st_size, self.cfg.image_size)
            if key not in self._sizes:
                from PIL import Image
                with Image.open(path) as im:
                    self._sizes[key] = image_tokens(*im.size, self.cfg.image_size)
            return self._sizes[key]
        except OSError:
            return image_tokens(self.cfg.image_size, self.cfg.image_size, self.cfg.image_size)

    def _message_tokens(self, m: Message, env: _Env) -> int:
        """A message as the summariser and an old-message context see it (images as captions)."""
        return MESSAGE_OVERHEAD + self.estimate(self._with_captions(m, env))

    def _learn(self, ctx: Context, r: ChatResult) -> None:
        """Correct the estimate with what Ollama counted, and remember the context size."""
        if r.cancelled or not r.prompt_eval_count:
            return
        self.chat.context = r.prompt_eval_count + r.eval_count
        raw = sum(len(p.content) for p in ctx.parts) / CHARS_PER_TOKEN
        seen = (r.prompt_eval_count - ctx.image_tokens
                - MESSAGE_OVERHEAD * (len(ctx.parts) + 1))
        if raw > 50 and seen > 0:
            self.chat.calib = min(2.0, max(0.5, seen / raw))

    # -------------------------------------------------------------- context
    def covered(self) -> int:
        """The highest message number inside a summary chunk (0 for none)."""
        return max((num(s.through) for s in self.chat.summaries), default=0)

    def unsummarised(self) -> List[Message]:
        n = self.covered()
        return [m for m in self.chat.messages if num(m.id) > n]

    def _with_captions(self, m: Message, env: _Env) -> str:
        text = env.fill(m.content)
        for ref in m.images:
            text += f"\n[image: {ref.caption or 'not described'}]"
        return text.strip()

    def memory_text(self, env: Optional[_Env] = None) -> Tuple[str, bool]:
        """This chat's memory as sent, within memory_budget: Pinned always, then the newest
        Remembered lines that fit, in their own order. Returns (text, whether lines were cut)."""
        env = env or self._env(need_model=False)
        mem: Memory = self.store.memory(self.cid, self.chat.id)
        head = "What you remember from this conversation:"
        lines = [f"- {env.fill(x)}" for x in mem.pinned if x.strip()]
        budget = int(self.cfg.memory_budget * env.num_ctx) - self.estimate(head + "\n".join(lines))
        kept: List[str] = []
        for x in reversed([x for x in mem.remembered if x.strip()]):
            line = f"- {env.fill(x)}"
            cost = self.estimate(line) + 1
            if cost > budget:
                break
            kept.insert(0, line)
            budget -= cost
        cut = len(kept) < len([x for x in mem.remembered if x.strip()])
        lines += kept
        return (head + "\n" + "\n".join(lines) if lines else ""), cut

    def build(self, env: Optional[_Env] = None) -> Context:
        """The context for the next reply, as parts (images not yet read)."""
        env = env or self._env(need_model=False)
        s, char = env.s, env.char
        parts: List[Part] = []
        system = env.fill(s.system_prompt).strip()
        if s.include_description and char:
            about = "\n\n".join(x.strip() for x in (char.description, char.notes) if x and x.strip())
            if about:
                system = f"{system}\n\nAbout {env.char_name}:\n{env.fill(about)}".strip()
        worn = self.worn(char) if char and char.outfits else None
        if worn is not None:
            system = f"{system}\n\n{env.char_name} is wearing: {worn.name}" + (
                f" ({worn.prompt.strip()})." if worn.prompt.strip() else ".")
            system = system.strip()
        if env.persona:
            about = "\n\n".join(x.strip() for x in (env.persona.description, env.persona.notes) if x and x.strip())
            if about:
                system = f"{system}\n\nAbout {env.user_name}, who you're talking to:\n{env.fill(about)}".strip()
        # One system message: some chat templates (Qwen's) refuse a second one. The covers ride
        # on it, and the text says which is which (Ollama puts a message's images before its text).
        sections = [system] if system else []
        show = s.show_cover and env.vision
        covers = [(c, who) for c, who in (
            (char.cover_path() if (show and char) else None, f"you, {env.char_name}"),
            (env.persona.cover_path() if (show and env.persona) else None,
             f"{env.user_name}, who you're talking to")) if c]
        if len(covers) == 1:
            sections.append(f"The image is {covers[0][1]}.")
        elif covers:
            sections.append(f"The first image is {covers[0][1]}. The second image is {covers[1][1]}.")
        memory, cut = self.memory_text(env)
        if memory:
            sections.append(memory)
        if self.chat.summaries:
            sections.append("Earlier in this conversation:\n\n" + "\n\n".join(
                env.fill(x.text) for x in self.chat.summaries))
        if sections:
            parts.append(Part("system", "\n\n".join(sections), covers=[c for c, _ in covers]))
        recent = {m.id for m in self.chat.messages[-self.cfg.keep_recent:]} if self.cfg.keep_recent > 0 else set()
        for m in self.unsummarised():
            if m.id in recent and m.images and env.vision:
                paths = []
                for ref in m.images:
                    try:
                        paths.append(self.store.image_path(self.cid, self.chat.id, ref.file))
                    except LookupError:
                        pass
                parts.append(Part(m.role, env.fill(m.content), images=paths))
            else:
                parts.append(Part(m.role, self._with_captions(m, env)))
        for p in parts:
            p.image_tokens = sum(self._image_tokens(x) for x in p.covers + p.images)
        return Context(parts, sum(self._part_tokens(p) for p in parts), cut, sum(p.image_tokens for p in parts))

    def _cover_b64(self, path: Path) -> str:
        """A cover, downscaled to image_size, as base64; cached so it stays byte-identical."""
        st = path.stat()
        key = (st.st_mtime_ns, st.st_size, self.cfg.image_size)
        hit = self._covers.get(str(path))
        if hit and hit[0] == key:
            return hit[1]
        from PIL import Image
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((self.cfg.image_size, self.cfg.image_size), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        self._covers[str(path)] = (key, b64)
        return b64

    def encode(self, ctx: Context) -> List[dict]:
        out = []
        for p in ctx.parts:
            msg: dict = {"role": p.role, "content": p.content}
            images = [self._cover_b64(x) for x in p.covers] + [encode_image(x) for x in p.images]
            if images:
                msg["images"] = images
            out.append(msg)
        return out

    def usage(self) -> Usage:
        env = self._env(need_model=False)
        ctx = self.build(env)
        tokens = ctx.tokens + env.s.num_predict
        return Usage(tokens, env.num_ctx, self.chat.context, tokens > self.cfg.summarise_at * env.num_ctx,
                     tokens > self.cfg.summarise_hard * env.num_ctx, ctx.memory_cut)

    # -------------------------------------------------------------- messages
    def send(self, text: str, images: Sequence[ImageSource] = ()) -> Message:
        """Add the user's message (images are copied into the chat). The reply is ``reply()``."""
        text = (text or "").strip()
        if not text and not images:
            raise ValueError("empty message")
        msg = self.chat.add("user", text)
        try:
            for item in images:
                src, source = item if isinstance(item, tuple) else (item, "")
                if isinstance(src, str):
                    src = Path(src)
                msg.images.append(self.store.add_image(self.cid, self.chat.id, msg.id, src, self.cfg.image_size,
                                                       str(src) if isinstance(src, Path) and not source else source))
        except Exception:
            self.store.remove_images(self.cid, self.chat.id, msg.images)
            self.chat.messages.remove(msg)
            raise
        self._save()
        return msg

    def edit(self, msg_id: str, text: str) -> Message:
        """Change a message's text. A chunk it's inside is rebuilt before the next send."""
        m = self._find(msg_id)
        m.content = text.strip()
        self._mark_stale(num(msg_id))
        self._save()
        return m

    def delete(self, msg_id: str) -> None:
        m = self._find(msg_id)
        self.chat.messages.remove(m)
        self.store.remove_images(self.cid, self.chat.id, m.images)
        self._mark_stale(num(msg_id))
        self._save()

    def truncate_after(self, msg_id: str) -> int:
        """Delete every message after ``msg_id`` (edit, then resend from there). Returns how many."""
        cut = num(self._find(msg_id).id)
        gone = [m for m in self.chat.messages if num(m.id) > cut]
        for m in gone:
            self.chat.messages.remove(m)
            self.store.remove_images(self.cid, self.chat.id, m.images)
        self.chat.summaries = [s for s in self.chat.summaries if num(s.from_id) <= cut]
        for n in {num(m.id) for m in gone}:
            self._mark_stale(n)
        if gone:
            self._save()
        return len(gone)

    def _find(self, msg_id: str) -> Message:
        m = self.chat.find(msg_id)
        if m is None:
            raise LookupError(f"no message {msg_id}")
        return m

    def _mark_stale(self, n: int) -> None:
        def mark(s: Summary) -> None:
            if num(s.from_id) <= n <= num(s.through):
                s.stale = True
                for p in s.parts:
                    mark(p)
        for s in self.chat.summaries:
            mark(s)

    # -------------------------------------------------------------- replies
    def cancel(self) -> None:
        """Stop the reply being written (from any thread). The text so far is kept."""
        with self._lock:
            self._cancelled = True
            stream = self._stream
        if stream is not None:
            stream.cancel()

    def reply(self, on_token: Optional[Callable[[str], None]] = None,
              on_status: Optional[Callable[[str], None]] = None) -> Optional[Message]:
        """The character's reply to the chat as it stands. Rebuilds stale chunks and, past
        summarise_hard, summarises first. Returns the new message, or None if it was cancelled
        before any text (or the model wrote nothing)."""
        return self._generate(False, on_token, on_status)

    def continue_reply(self, on_token: Optional[Callable[[str], None]] = None,
                       on_status: Optional[Callable[[str], None]] = None) -> Optional[Message]:
        """Make the last reply longer (after it hit the reply length, or was stopped)."""
        if not self.chat.messages or self.chat.messages[-1].role != "assistant":
            raise ValueError("the last message isn't a reply")
        return self._generate(True, on_token, on_status)

    def regenerate(self, on_token: Optional[Callable[[str], None]] = None,
                   on_status: Optional[Callable[[str], None]] = None) -> Optional[Message]:
        """Replace the last reply with a new one."""
        msgs = self.chat.messages
        if not msgs or msgs[-1].role != "assistant" or not any(m.role == "user" for m in msgs):
            raise ValueError("no reply to regenerate")
        old = msgs.pop()   # put back if the new reply fails, so a dead Ollama doesn't lose it
        try:
            new = self._generate(False, on_token, on_status)
        except BaseException:
            if not msgs or msgs[-1] is not old:
                msgs.append(old)
            raise
        if old.images:   # a picture of the old reply's scene: the gallery keeps the original
            self.store.remove_images(self.cid, self.chat.id, old.images)
        return new

    def prepare(self, on_status: Optional[Callable[[str], None]] = None) -> None:
        """What a send needs first: stale chunks rebuilt, captions for images now sent as words,
        and a summary if the context is past summarise_hard."""
        status = on_status or (lambda s: None)
        if any(s.stale for s in self.chat.summaries):
            status(REBUILDING)
            self.rebuild_stale()
        if self._uncaptioned(only_old=True):
            status(CAPTIONING)
            self.caption_pending(only_old=True)
        if self.usage().hard:
            status(SUMMARISING)
            self.summarise()

    def _generate(self, prefill: bool, on_token: Optional[Callable[[str], None]],
                  on_status: Optional[Callable[[str], None]]) -> Optional[Message]:
        with self._lock:
            self._cancelled = False
        env = self._env()
        self.prepare(on_status)
        ctx = self.build(env)
        if ctx.tokens + env.s.num_predict > env.num_ctx:
            self._notices.append(Notice("context", f"The chat is over the context window ({ctx.tokens} of "
                                                   f"{env.num_ctx} tokens): the oldest part may be cut"))
        stream = self.client.stream(env.model, self.encode(ctx), options=env.s.options(self.cfg),
                                    think=env.s.think, keep_alive=self.cfg.keep_alive)
        with self._lock:
            if self._cancelled:
                stream.cancel()
            self._stream = stream
        if on_status:
            on_status(GENERATING)
        try:
            for piece in stream:
                if on_token:
                    on_token(piece)
        finally:
            with self._lock:
                self._stream = None
        r = self.last_result = stream.result
        self._learn(ctx, r)
        if prefill:
            last = self.chat.messages[-1]
            if r.text:
                last.content += r.text
                last.tokens += r.eval_count
            self._save()
            return last if r.text else None
        text = r.text.strip()
        if not text:
            self._save()
            return None
        msg = self.chat.add("assistant", text, model=r.model or env.model, tokens=r.eval_count)
        self._save()
        return msg

    # -------------------------------------------------------------- captions
    def _uncaptioned(self, only_old: bool = False) -> List[Tuple[Message, int]]:
        recent = ({m.id for m in self.chat.messages[-self.cfg.keep_recent:]}
                  if only_old and self.cfg.keep_recent > 0 else set())
        return [(m, i) for m in self.chat.messages if m.id not in recent
                for i, ref in enumerate(m.images) if not ref.caption]

    def caption_pending(self, only_old: bool = False) -> int:
        """Describe attached images that have no caption yet (``only_old``: only those already
        sent as words). Returns how many got one. A refused caption is left empty, with a notice."""
        todo = self._uncaptioned(only_old)
        if not todo:
            return 0
        env = self._env()
        if not env.vision:   # it can't see them: they stay "not described"
            return 0
        done = 0
        for m, i in todo:
            ref = m.images[i]
            try:
                path = self.store.image_path(self.cid, self.chat.id, ref.file)
            except LookupError:
                continue
            text, bad = "", []
            for _ in range(2):
                r = self.client.chat(env.model, [{"role": "user", "content": CAPTION_PROMPT,
                                                  "images": [encode_image(path)]}],
                                     options=env.s.options(self.cfg, temperature=SIDE_TEMPERATURE,
                                                           num_predict=CAPTION_TOKENS),
                                     think=False, keep_alive=self.cfg.keep_alive)
                text = _clean(r.text)
                bad = problems(text, 4)
                if not bad:
                    break
            if bad:
                self._notices.append(Notice("caption", "An image couldn't be described", text, bad, m.id, m.id))
                continue
            ref.caption = _one_line(text)
            done += 1
        if done:
            self._save()
        return done

    # -------------------------------------------------------------- pictures of the scene
    def scene(self, through: str = "") -> Scene:
        """Ask the model what a picture of the character at reply ``through`` (default: the last
        reply) would show. Raises ValueError if there's no reply yet or the model's answer can't be
        used (a refusal, or not the JSON asked for) twice."""
        env = self._env()
        replies = [m for m in self.chat.messages if m.role == "assistant" and (not through or m.id == through)]
        if not replies:
            raise ValueError(f"no message {through}" if through else "Nothing to picture yet: the chat has no reply")
        target = replies[-1]
        upto = [m for m in self.chat.messages if num(m.id) <= num(target.id)]
        msgs = upto[-SCENE_MESSAGES:]
        before = [s for s in self.chat.summaries if num(s.through) < num(msgs[0].id)]
        earlier = (f"Earlier in the conversation:\n{env.fill(before[-1].text)}\n\n" if before else "")
        worn = self.worn(env.char)
        fixed = characters.join_tags(env.char.prompt if env.char else "", worn.prompt if worn else "")
        prompt = SCENE_PROMPT.format(
            char=env.char_name, user=env.user_name, earlier=earlier, messages=self.transcript(msgs, env),
            fixed=f" ({fixed})" if fixed else "")
        props: Dict[str, dict] = {"prompt": {"type": "string"}, "description": {"type": "string"}}
        schema = {"type": "object", "properties": props, "required": list(props)}
        text, bad = "", []
        for _ in range(2):
            r = self._side(env, [{"role": "user", "content": prompt}], SCENE_TOKENS, format=schema)
            text = r.text
            data = parse_scene(text)
            if data is None:
                bad = ["cut off at the token cap before the prompt" if r.done_reason == "length"
                       else "not the JSON asked for"]
                continue
            tags = scene_tags(data["prompt"], [fixed], env.char_name)
            desc = _one_line(str(data.get("description") or ""))
            bad = problems(tags) + [p for p in problems(desc) if p.startswith("refusal")]
            if not bad:
                return Scene(target.id, tags, desc, self.chat.outfit)
        raise ValueError("The model didn't describe the scene (" + "; ".join(bad) + ")"
                         + (f": {_one_line(text)[:200]}" if text.strip() else ""))

    def add_picture(self, msg_id: str, path: Path, caption: str = "") -> Message:
        """Put a picture of the scene (a gallery image) on reply ``msg_id``. LookupError if the
        reply is gone (deleted, or regenerated: the picture would show something else)."""
        m = self._find(msg_id)
        ref = self.store.add_image(self.cid, self.chat.id, msg_id, path, self.cfg.image_size, str(path))
        ref.caption = _one_line(caption)
        m.images.append(ref)
        self._save()
        return m

    def remove_picture(self, file: str) -> Message:
        """Delete a picture of the scene (by its stored file name) and keep the reply it pictured.
        Only a reply's pictures: one the user attached is part of what they sent (edit or delete
        that message instead). LookupError if it's gone, ValueError if it's an attachment."""
        for m in self.chat.messages:
            ref = next((r for r in m.images if r.file == file), None)
            if ref is None:
                continue
            if m.role != "assistant":
                raise ValueError("only a picture of the scene can be deleted on its own")
            m.images.remove(ref)
            self.store.remove_images(self.cid, self.chat.id, [ref])
            self._save()
            return m
        raise LookupError(f"no picture {file}")

    # -------------------------------------------------------------- summarising
    def transcript(self, msgs: Iterable[Message], env: _Env) -> str:
        """Lines for the summariser: each under its speaker's name, placeholders filled."""
        names = {"user": env.user_name, "assistant": env.char_name}
        return "\n".join(f"{names.get(m.role, m.role)}: {_one_line(self._with_captions(m, env))}" for m in msgs)

    def _side(self, env: _Env, messages: List[dict], cap: int, **kw) -> ChatResult:
        return self.client.chat(env.model, messages, think=False, keep_alive=self.cfg.keep_alive,
                                options=env.s.options(self.cfg, temperature=SIDE_TEMPERATURE, num_predict=cap), **kw)

    def _summarise_chunk(self, env: _Env, msgs: List[Message],
                         earlier: Sequence[Summary]) -> Tuple[Optional[Summary], Optional[Notice]]:
        """Summarise ``msgs`` into one chunk, checked; one retry. (None, notice) if both fail."""
        lines = self.transcript(msgs, env)
        expect = max(8, min(40, words(lines) // 10))
        messages = []
        if earlier:
            messages.append({"role": "system", "content": EARLIER_PROMPT.format(
                chunks="\n\n".join(env.fill(s.text) for s in earlier[-EARLIER_CHUNKS:]))})
        messages.append({"role": "user", "content": SUMMARY_PROMPT.format(
            user=env.user_name, char=env.char_name, messages=lines)})
        text, bad = "", []
        for _ in range(2):
            r = self._side(env, messages, SUMMARY_TOKENS)
            text = _clean(r.text)
            bad = problems(text, expect, lines)
            if not bad:
                return Summary(msgs[0].id, msgs[-1].id, text, now_iso(), r.eval_count or self.estimate(text)), None
        return None, Notice("summary", f"Summary refused, messages {msgs[0].id}–{msgs[-1].id} kept as is",
                            text, bad, msgs[0].id, msgs[-1].id)

    def _merge(self, env: _Env, a: Summary, b: Summary) -> Tuple[Optional[Summary], Optional[Notice]]:
        """The only re-summarising: two chunks into one, checked; the result keeps both."""
        prompt = MERGE_PROMPT.format(user=env.user_name, char=env.char_name, a=env.fill(a.text), b=env.fill(b.text))
        both = f"{a.text}\n{b.text}"
        names = _names_in(env.fill(both))
        text, bad = "", []
        for _ in range(2):
            r = self._side(env, [{"role": "user", "content": prompt}], MERGE_TOKENS)
            text = _clean(r.text)
            bad = problems(text, max(8, int(words(both) * 0.4)), env.fill(both))
            lost = sorted(n for n in names if n not in text)
            if len(lost) > max(1, len(names) // 10):
                bad.append("names left out: " + ", ".join(lost))
            if not bad:
                return Summary(a.from_id, b.through, text, now_iso(), r.eval_count or self.estimate(text),
                               parts=[a, b]), None
        return None, Notice("merge", "Merging two summaries was refused; both kept", text, bad, a.from_id, b.through)

    def _next_chunk(self, env: _Env, excess: int) -> List[Message]:
        """The oldest unsummarised messages, short of the last keep_recent, enough to drop
        ``excess`` tokens or to fill one short chunk, ending on a reply where it can."""
        k = self.cfg.keep_recent
        candidates = self.unsummarised()
        candidates = candidates[:-k] if k > 0 else candidates
        take: List[Message] = []
        size = 0
        for m in candidates:
            take.append(m)
            size += self._message_tokens(m, env)
            if len(take) >= CHUNK_MAX_MESSAGES or size >= CHUNK_MAX_TOKENS or size - SUMMARY_TOKENS // 2 >= excess:
                break
        if take and take[-1].role == "user" and len(take) < len(candidates):
            take.append(candidates[len(take)])
        return take

    def summarise(self, force: bool = False, on_status: Optional[Callable[[str], None]] = None) -> List[Summary]:
        """Summarise the oldest messages into new chunks until the context is down to about
        SUMMARY_TARGET (``force``, "Summarise now": everything but the last keep_recent); then
        merge the oldest chunks if they've outgrown CHUNKS_SHARE. Returns the chunks added."""
        env = self._env()
        target = int(SUMMARY_TARGET * env.num_ctx)
        added: List[Summary] = []
        while True:
            tokens = self.build(env).tokens + env.s.num_predict
            if tokens <= target and not force:
                break
            msgs = self._next_chunk(env, tokens if force else tokens - target)
            if not msgs:
                break
            if any(not ref.caption for m in msgs for ref in m.images):
                self.caption_pending()
            summary, notice = self._summarise_chunk(env, msgs, self.chat.summaries)
            if summary is None:
                self._notices.append(notice)
                break
            self.chat.summaries.append(summary)
            added.append(summary)
            self._save()
        if added and env.s.auto_memory:
            self.update_memory(through=added[-1].through, on_status=on_status)
        self._merge_if_needed(env, on_status)
        return added

    def _merge_if_needed(self, env: _Env, on_status: Optional[Callable[[str], None]]) -> None:
        def size(s: Summary) -> int:
            return s.tokens or self.estimate(s.text)
        while (len(self.chat.summaries) >= 2
               and sum(size(s) for s in self.chat.summaries) > CHUNKS_SHARE * env.num_ctx):
            if on_status:
                on_status(MERGING)
            a, b = self.chat.summaries[0], self.chat.summaries[1]
            merged, notice = self._merge(env, a, b)
            if merged is None:
                self._notices.append(notice)
                return
            self.chat.summaries[0:2] = [merged]
            self._save()

    def unmerge(self, index: int) -> None:
        """Undo a merge: put the chunk's two originals back."""
        s = self.chat.summaries[index]
        if not s.parts:
            raise ValueError("that summary wasn't merged")
        self.chat.summaries[index:index + 1] = s.parts
        self._save()

    def edit_summary(self, index: int, text: str) -> None:
        """The user's own wording for a chunk (kept until a message inside it changes)."""
        s = self.chat.summaries[index]
        s.text, s.tokens, s.stale, s.ts = text.strip(), self.estimate(text), False, now_iso()
        self._save()

    def rebuild(self, index: int) -> bool:
        """Re-summarise one chunk from the transcript ("Rebuild"). False if it was refused."""
        self.chat.summaries[index].stale = True
        for p in self.chat.summaries[index].parts:
            self._mark_stale_all(p)
        return self.rebuild_stale()

    def _mark_stale_all(self, s: Summary) -> None:
        s.stale = True
        for p in s.parts:
            self._mark_stale_all(p)

    def rebuild_stale(self) -> bool:
        """Rebuild every stale chunk from the transcript. A chunk whose messages are all gone is
        dropped; one that's refused stays as it was (still stale) with a notice. True if all
        were rebuilt."""
        if not any(s.stale for s in self.chat.summaries):
            return True
        env = self._env()
        out: List[Summary] = []
        ok = True
        for s in self.chat.summaries:
            new, notices = self._rebuild(env, s, out)
            self._notices += notices
            ok = ok and not notices
            if new is not None:
                out.append(new)
        self.chat.summaries = out
        self._save()
        return ok

    def _rebuild(self, env: _Env, s: Summary, earlier: List[Summary]) -> Tuple[Optional[Summary], List[Notice]]:
        if not s.stale:
            return s, []
        if s.parts:
            notices: List[Notice] = []
            parts = []
            for p in s.parts:
                new, n = self._rebuild(env, p, earlier + parts)
                notices += n
                if new is not None:
                    parts.append(new)
            if not parts:
                return None, notices
            if len(parts) == 1:
                return parts[0], notices
            s.parts = parts
            if any(p.stale for p in parts):
                return s, notices
            merged, notice = self._merge(env, parts[0], parts[1])
            if merged is None:
                return s, notices + [notice]
            return merged, notices
        msgs = [m for m in self.chat.messages if num(s.from_id) <= num(m.id) <= num(s.through)]
        if not msgs:
            return None, []
        new, notice = self._summarise_chunk(env, msgs, earlier)
        if new is None:
            notice.kind, notice.message = "rebuild", "Rebuilding a summary was refused; the old one is kept"
            return s, [notice]
        new.from_id, new.through = s.from_id, s.through   # keep the range, so later chunks stay contiguous
        return new, []

    # -------------------------------------------------------------- memory
    def memory(self) -> Memory:
        return self.store.memory(self.cid, self.chat.id)

    def set_memory(self, pinned: Sequence[str], remembered: Sequence[str]) -> Memory:
        """The user's own edits to either list. Not logged: the log is the model's changes and
        their undos (an undo whose line the user edited since is greyed out)."""
        mem = Memory([x for x in map(CM.line_of, pinned) if x], [x for x in map(CM.line_of, remembered) if x])
        self.store.save_memory(self.cid, self.chat.id, mem)
        return mem

    def memory_pending(self, through: Optional[str] = None) -> List[Message]:
        """Messages memory hasn't been updated from yet (up to ``through``)."""
        done, limit = num(self.chat.memory_through), num(through) if through else math.inf
        return [m for m in self.chat.messages if done < num(m.id) <= limit]

    def update_memory(self, through: Optional[str] = None,
                      on_status: Optional[Callable[[str], None]] = None) -> int:
        """Add what the new messages say to this chat's memory: checked, applied and logged.
        Runs after a summary (``auto_memory``); the service also runs it when the chat goes idle or
        is closed, and "Update memory" runs it by hand. Returns how many changes were applied."""
        pending = self.memory_pending(through)
        if not pending:
            return 0
        env = self._env()
        applied = 0
        while pending:
            batch, size = [], 0
            for m in pending:
                batch.append(m)
                size += self._message_tokens(m, env)
                if len(batch) >= CM.MEMORY_MAX_MESSAGES or size >= CM.MEMORY_MAX_TOKENS:
                    break
            if on_status:
                on_status(MEMORY)
            if any(not ref.caption for m in batch for ref in m.images):
                self.caption_pending()
            applied += self._memory_batch(env, batch)
            self.chat.memory_through = batch[-1].id
            self._save()
            pending = pending[len(batch):]
        return applied

    def _ask_json(self, env: _Env, prompt: str, schema: dict, parse: Callable[[str], Optional[dict]],
                  cap: int) -> Tuple[Optional[dict], List[str], str]:
        """A JSON-schema request, checked for refusals; one retry. (data or None, problems, raw text)."""
        text, data, bad = "", None, []
        for _ in range(2):
            text = self._side(env, [{"role": "user", "content": prompt}], cap, format=schema).text
            data = parse(text)
            bad = CM.refused(data, problems)
            if not bad:
                return data, [], text
        return None, bad, text

    def _memory_batch(self, env: _Env, msgs: List[Message]) -> int:
        """One batch: the outdated request (if there's anything remembered), then the add request,
        both on the memory as it was; checked together and applied as one logged change."""
        mem = self.memory()
        names = {"user": env.user_name, "assistant": env.char_name}
        lines = "\n".join(CM.MESSAGE_LINE.format(id=m.id, name=names.get(m.role, m.role),
                                                 text=_one_line(self._with_captions(m, env))) for m in msgs)
        facts = [env.fill(x) for x in mem.remembered]
        frm, thr = msgs[0].id, msgs[-1].id
        data: dict = {"add": [], "update": [], "remove": []}
        failed: List[Tuple[str, List[str], str]] = []
        if facts:
            got, bad, text = self._ask_json(
                env, CM.OUTDATED_PROMPT.format(user=env.user_name, char=env.char_name, messages=lines,
                                               remembered="\n".join(f"{i}. {x}" for i, x in enumerate(facts, 1))),
                CM.OUTDATED_SCHEMA, lambda t: CM.parse_outdated(t, facts), CM.MEMORY_TOKENS)
            if got is None:
                failed.append(("outdated", bad, text))
            else:
                data.update(got)
        known = [env.fill(x) for x in mem.pinned] + facts
        got, bad, text = self._ask_json(
            env, CM.ADD_PROMPT.format(user=env.user_name, char=env.char_name, messages=lines,
                                      remembered="\n".join(f"- {x}" for x in known) or "(nothing yet)"),
            CM.ADD_SCHEMA, CM.parse_add, CM.MEMORY_TOKENS)
        if got is None:
            failed.append(("add", bad, text))
        else:
            data.update(got)
        for step, bad, text in failed:
            self.store.log_memory(self.cid, self.chat.id, {"kind": "failed", "step": step, "from": frm,
                                                           "through": thr, "reasons": bad, "text": text})
            self._notices.append(Notice("memory", f"Memory update refused for messages {frm}–{thr}",
                                        text, bad, frm, thr))
        batch = CM.check(data, mem, {m.id for m in msgs}, env.fill, problems, explicit_kinds,
                         (env.user_name, env.char_name))
        ops: List[dict] = []
        if batch.ops:
            mem.remembered, ops = CM.apply_ops(mem.remembered, batch.ops)
            self.store.save_memory(self.cid, self.chat.id, mem)
        if ops or batch.rejected:
            self.store.log_memory(self.cid, self.chat.id, {"kind": "auto", "from": frm, "through": thr,
                                                           "ops": ops, "rejected": batch.rejected})
        if ops:
            self._notices.append(Notice("memory", f"Memory updated ({len(ops)})", "",
                                        [f"{r['op']} rejected: {r['reason']}" for r in batch.rejected], frm, thr))
        return len(ops)

    def memory_history(self) -> List[CM.HistoryItem]:
        """The change log, newest first, with what can be undone (and why not)."""
        return CM.history(self.store.memory_log(self.cid, self.chat.id), self.memory().remembered)

    def undo_memory(self, n: int) -> Memory:
        """Undo log entry ``n`` (an undo's undo is a redo). Logged too. ValueError if it can't."""
        mem = self.memory()
        item = next((h for h in CM.history(self.store.memory_log(self.cid, self.chat.id), mem.remembered)
                     if h.n == n), None)
        if item is None:
            raise LookupError(f"no memory change {n}")
        if not item.can_undo:
            raise ValueError(item.reason)
        mem.remembered, ops = CM.apply_ops(mem.remembered, CM.invert(item.entry["ops"]))
        self.store.save_memory(self.cid, self.chat.id, mem)
        self.store.log_memory(self.cid, self.chat.id, {"kind": "undo", "of": n, "ops": ops})
        return mem

    def condense_memory(self) -> CM.Condensed:
        """Ask the model to merge duplicates in Remembered ("Condense memory", the user's request
        only). Nothing changes until ``apply_condense``; ``problems`` says if the result fails the
        checks (refusal, explicit words or names lost, much shorter)."""
        env = self._env()
        before = list(self.memory().remembered)
        if not before:
            return CM.Condensed([], [])
        filled = [env.fill(x) for x in before]
        prompt = CM.CONDENSE_PROMPT.format(user=env.user_name, char=env.char_name,
                                           remembered="\n".join(f"- {x}" for x in filled))
        text, after, bad = "", [], []
        for _ in range(2):
            text = self._side(env, [{"role": "user", "content": prompt}], CM.CONDENSE_TOKENS,
                              format=CM.CONDENSE_SCHEMA).text
            try:
                lines = json.loads(text)["lines"]
                after = CM.unique(x for x in lines if isinstance(x, str))
            except (TypeError, ValueError, KeyError):
                after, bad = [], ["not the JSON asked for"]
                continue
            bad = CM.condense_problems(filled, after, problems, _names_in)
            if not bad:
                break
        return CM.Condensed(before, after, bad, text)

    def apply_condense(self, c: CM.Condensed, force: bool = False) -> Memory:
        """Put the condensed lines in place of Remembered, as one logged (undoable) change.
        ``force``: even if it failed the checks (the user looked at it and wants it)."""
        if c.problems and not force:
            raise ValueError("; ".join(c.problems))
        mem = self.memory()
        if mem.remembered != c.before:
            raise ValueError("The memory changed since it was condensed")
        if c.before == c.after:
            return mem
        mem.remembered, ops = CM.apply_ops(mem.remembered, CM.condense_ops(c.before, c.after))
        self.store.save_memory(self.cid, self.chat.id, mem)
        self.store.log_memory(self.cid, self.chat.id, {"kind": "condense", "ops": ops})
        return mem
