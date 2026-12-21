"""A chat's memory: the model's proposed changes checked and applied as logged ops, Undo/Redo, Condense.

Qt-free and model-free: ``ChatSession`` makes the requests and calls these. The rule is the one
in ``chat_session``: **text the model wrote isn't rewritten by the model**, so memory only grows
unless a new message says otherwise.

- two requests per batch of messages: which numbered Remembered facts they make **outdated**
  (each becomes an ``update``, or a ``remove`` when nothing replaces it), then what to **add**;
- ``add`` is free (a duplicate of a line already there is skipped);
- ``update`` and ``remove`` must name an existing **Remembered** line and, in ``because``, one of
  the messages just given. Otherwise they're dropped. Pinned lines are the user's and are never
  shown as changeable, nor changed;
- an update that is much shorter than its line, or drops an explicit word the line had, is
  rejected (softening) and logged as rejected;
- refusals and disclaimers are rejected like in summaries.

Every applied batch is one entry in ``memory.log.jsonl``: a list of **ops** (``add`` / ``update`` /
``remove``), each with the index it applied at. Undo applies the inverse ops in reverse order and is
logged too (``kind: undo``, ``of``: the entry's number), so undoing an undo is Redo. An undo whose
lines were edited since can't apply, and ``history`` says why. Hand edits aren't logged.

Entries::

    {"ts", "kind": "auto", "from": "m5", "through": "m12", "ops": [...], "rejected": [...]}
    {"ts", "kind": "condense", "ops": [...]}            the user's Condense: every line out, the new ones in
    {"ts", "kind": "undo", "of": 3, "ops": [...]}
    {"ts", "kind": "failed", "from", "through", "reasons": [...], "text": "..."}   nothing applied
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

from .chat import Memory

MEMORY_TOKENS = 500            # cap on one extraction reply (JSON)
CONDENSE_TOKENS = 1200
MEMORY_MAX_MESSAGES = 16       # messages per extraction request
MEMORY_MAX_TOKENS = 2500
LINE_MAX_CHARS = 400           # one fact; longer is the model pasting the conversation
SHORTER = 0.5                  # an update under half its line's words is softening, not news
# a "fact" that talks about the task is the model thinking aloud (seen once in 6 real runs)
META = [r"\binstructions?\b", r"\bimplied\b", r"\bstrictly speaking\b", r"\blet'?s stick\b",
        r"\bthe (new )?messages?\b", r"\bthe conversation\b", r"\bno new facts?\b"]

MESSAGE_LINE = "[{id}] {name}: {text}"   # one message as the extractor sees it

# Two requests per batch: a small model asked to add, update and remove in one go mostly only adds
# (an outdated fact stayed beside the new one in 4 of 6 real runs); asked only which numbered facts
# are outdated, it found it 6 of 6 times and left the rest alone.
OUTDATED_SCHEMA = {
    "type": "object",
    "properties": {"outdated": {"type": "array", "items": {"type": "object", "properties": {
        "fact": {"type": "integer"}, "because": {"type": "string"}, "now": {"type": "string"}},
        "required": ["fact", "because", "now"]}}},
    "required": ["outdated"],
}

OUTDATED_PROMPT = """Facts {char} remembers about a conversation with {user}:
{remembered}

New messages, each with its id. In each line, "I", "me" and "my" mean that line's speaker, and "you" is the other one:
{messages}

Which facts do the new messages show are no longer true? Return JSON: "outdated", one item per such fact: "fact" (its number), "because" (the id of the message that shows it), and "now" (the fact as it is true now, a full sentence in the conversation's own words, or "" if it is simply untrue). Facts the new messages don't mention still hold. An empty list if every fact still holds. No euphemisms, no softening, no disclaimers."""

ADD_SCHEMA = {"type": "object", "properties": {"add": {"type": "array", "items": {"type": "string"}}},
              "required": ["add"]}

ADD_PROMPT = """You keep {char}'s long-term memory of one conversation between {user} and {char}.

Already remembered:
{remembered}

New messages, each with its id. In each line, "I", "me" and "my" mean that line's speaker, and "you" is the other one:
{messages}

Return JSON: "add", the new lasting facts from the new messages that aren't remembered yet: people and who they are to whom, plans and promises (who promised whom what, and when), things that happened, likes, dislikes, bodies, relationships. A promise or a plan is always worth remembering. One fact each: a full sentence that starts with who did it, by name. Give every act its own sentence, and check whose line it comes from: from {user}'s line "a woman shoved me, so I slapped her", the facts are "A woman shoved {user}." and "{user} slapped the woman." Use the conversation's own words, including explicit ones. Leave out small talk. No euphemisms, no softening, no judging, no warnings or disclaimers. An empty list when nothing is new."""

CONDENSE_SCHEMA = {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "string"}}},
                   "required": ["lines"]}

CONDENSE_PROMPT = """These are {char}'s remembered facts about a conversation with {user}, oldest first:

{remembered}

Return JSON: "lines", the same facts with duplicates merged and facts that say the same thing combined. Don't drop any fact. Keep every name, act, body detail, promise and feeling, who did each thing, and the same plain wording, including explicit words. Only cut repetition. No euphemisms, no softening, no judging, no warnings or disclaimers. Keep the order."""


# ------------------------------------------------------------------ lines
def line_of(text: Any) -> str:
    """A fact as one line: whitespace joined, a leading bullet and wrapping quotes taken off."""
    text = " ".join(str(text or "").split())
    text = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", text)
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


def key(text: str) -> str:
    """For spotting duplicates: case, punctuation and spacing ignored."""
    return " ".join(re.findall(r"\w+", (text or "").casefold()))


def because_id(value: Any) -> str:
    """``"[m12]"``, ``"m12"``, ``"message m12"`` → ``"m12"``."""
    m = re.search(r"\bm\d+\b", str(value or ""))
    return m.group(0) if m else ""


# ------------------------------------------------------------------ ops
def apply_ops(remembered: List[str], ops: Sequence[dict]) -> Tuple[List[str], List[dict]]:
    """Apply ops in order to a copy of Remembered. Returns (new list, ops as applied, each with the
    index it applied at). Raises ValueError (the reason) if one can't apply."""
    lines = list(remembered)
    done = []
    for op in ops:
        op = dict(op)
        kind = op.get("op")
        if kind == "add":
            at = op.get("at")
            at = len(lines) if not isinstance(at, int) else max(0, min(at, len(lines)))
            if any(x == op["line"] for x in lines):
                raise ValueError(f"already there: {op['line']}")
            lines.insert(at, op["line"])
        elif kind in ("update", "remove"):
            target = op["old"] if kind == "update" else op["line"]
            at = op.get("at")
            if not (isinstance(at, int) and 0 <= at < len(lines) and lines[at] == target):
                at = next((i for i, x in enumerate(lines) if x == target), None)
            if at is None:
                raise ValueError(f"changed since: {target}")
            if kind == "update":
                lines[at] = op["new"]
            else:
                del lines[at]
        else:
            raise ValueError(f"unknown op {kind!r}")
        op["at"] = at
        done.append(op)
    return lines, done


def invert(ops: Sequence[dict]) -> List[dict]:
    """The ops that undo ``ops`` (as applied, with their indexes), in the order to apply them."""
    out = []
    for op in reversed(ops):
        kind = op["op"]
        if kind == "add":
            out.append({"op": "remove", "line": op["line"], "at": op.get("at")})
        elif kind == "remove":
            out.append({"op": "add", "line": op["line"], "at": op.get("at")})
        else:
            out.append({"op": "update", "old": op["new"], "new": op["old"], "at": op.get("at")})
    return out


@dataclass
class HistoryItem:
    """One log entry as the memory settings show it."""
    n: int                          # its number in the log (what undo() takes)
    entry: dict
    undone: bool = False
    can_undo: bool = False
    reason: str = ""                # why Undo is greyed out


def history(entries: Sequence[dict], remembered: Sequence[str]) -> List[HistoryItem]:
    """The log, newest first, with whether each entry is undone and whether Undo can apply now."""
    undone: set = set()
    for i, e in enumerate(entries):
        if e.get("kind") == "undo" and isinstance(e.get("of"), int) and 0 <= e["of"] < i:
            undone.add(e["of"])
            prev = entries[e["of"]]
            if prev.get("kind") == "undo" and isinstance(prev.get("of"), int):
                undone.discard(prev["of"])    # undoing an undo is a redo
    out = []
    for i, e in enumerate(entries):
        item = HistoryItem(i, e, i in undone)
        if not e.get("ops"):
            item.reason = "nothing was changed"
        elif item.undone:
            item.reason = "already undone"
        else:
            try:
                apply_ops(list(remembered), invert(e["ops"]))
                item.can_undo = True
            except (ValueError, KeyError, TypeError) as err:
                item.reason = ("a line was edited since" if "changed since" in str(err)
                               else "a line is already back" if "already there" in str(err) else str(err))
        out.append(item)
    return out[::-1]


# ------------------------------------------------------------------ checking the model's proposal
@dataclass
class Batch:
    """A checked proposal: the ops to apply and what was dropped, with reasons."""
    ops: List[dict] = field(default_factory=list)
    rejected: List[dict] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.ops)


def _list(text: str, name: str) -> Optional[list]:
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    items = data.get(name) if isinstance(data, dict) else None
    return items if isinstance(items, list) else None


def parse_add(text: str) -> Optional[dict]:
    """The add request's reply as {"add": [str]}, or None if it isn't that."""
    items = _list(text, "add")
    return None if items is None else {"add": [x for x in items if isinstance(x, str)]}


def parse_outdated(text: str, facts: Sequence[str]) -> Optional[dict]:
    """The outdated request's reply as {"update", "remove"} items quoting ``facts`` (numbered from
    1, as the model saw them): "now" empty → remove. A number that isn't a fact is kept, so
    ``check`` rejects and logs it. None if the reply isn't that JSON."""
    items = _list(text, "outdated")
    if items is None:
        return None
    out: dict = {"update": [], "remove": []}
    for x in items:
        if not isinstance(x, dict):
            continue
        n = x.get("fact")
        n = int(n) if isinstance(n, (int, float)) or (isinstance(n, str) and n.strip().isdigit()) else 0
        line = facts[n - 1] if 1 <= n <= len(facts) else f"(no fact {x.get('fact')!r})"
        now = line_of(x.get("now"))
        if now:
            out["update"].append({"old": line, "new": now, "because": x.get("because")})
        else:
            out["remove"].append({"line": line, "because": x.get("because")})
    return out


def check(data: dict, mem: Memory, ids: set, fill: Callable[[str], str],
          problems: Callable[..., List[str]], explicit: Callable[[str], set], names: Sequence[str] = ()) -> Batch:
    """Turn the model's reply into ops that are safe to apply automatically.

    ``ids``: the messages it was given (``because`` must be one); ``fill``: placeholders → names (the
    model saw lines filled, so ``old`` / ``line`` are matched against the filled form);
    ``problems`` / ``explicit``: chat_session's refusal check and explicit-word kinds; ``names``: the
    user's and the character's. An update of a line naming one of them to a text naming neither is
    a fragment copied from a message ("Starting at the docks on Monday."), so the line is removed
    instead: the add request records what's true now."""
    def named(text: str) -> bool:
        return any(re.search(rf"\b{re.escape(n)}\b", text) for n in names if n)

    b = Batch()
    lines = list(mem.remembered)
    filled = {fill(x): x for x in reversed(lines)}          # first stored line for each filled text
    pinned = {fill(x) for x in mem.pinned}
    taken: set = set()                                      # lines an earlier op already changed
    seen = {key(fill(x)) for x in mem.pinned + mem.remembered}

    def reject(op: dict, reason: str) -> None:
        b.rejected.append({**op, "reason": reason})

    for kind in ("update", "remove"):
        for raw in data.get(kind, []):
            target = line_of(raw.get("old") if kind == "update" else raw.get("line"))
            why = because_id(raw.get("because"))
            op = {"op": kind, "because": why or str(raw.get("because") or "")}
            op.update({"old": target, "new": line_of(raw.get("new"))} if kind == "update" else {"line": target})
            stored = filled.get(target)
            if target in pinned and stored is None:
                reject(op, "pinned lines are never changed")
            elif stored is None:
                reject(op, "no such remembered line")
            elif why not in ids:
                reject(op, "no reason in the new messages")
            elif stored in taken:
                reject(op, "that line was already changed")
            elif kind == "update" and not op["new"]:
                reject(op, "empty")
            elif kind == "update" and problems(op["new"]):
                reject(op, "; ".join(problems(op["new"])))
            elif kind == "update" and len(re.findall(r"\w+", op["new"])) < SHORTER * len(re.findall(r"\w+", target)):
                reject(op, "much shorter than the line it replaces")
            elif kind == "update" and explicit(target) - explicit(op["new"]):
                reject(op, "explicit words left out: " + ", ".join(sorted(explicit(target) - explicit(op["new"]))))
            elif kind == "update" and key(op["new"]) == key(target):
                continue                                    # a no-op rewording: not news, not a rejection
            else:
                if kind == "update" and named(target) and not named(op["new"]):
                    b.rejected.append({**op, "reason": "the new text names no one: removed the line instead"})
                    kind, op = "remove", {"op": "remove", "because": why, "line": target}
                taken.add(stored)
                if kind == "update":
                    op["old"] = stored
                    seen.add(key(op["new"]))
                else:
                    op["line"] = stored
                b.ops.append(op)
    for raw in data.get("add", []):
        line = line_of(raw)
        op = {"op": "add", "line": line}
        if not line or key(line) in seen:
            continue
        if len(line) > LINE_MAX_CHARS:
            reject(op, "too long for one fact")
        elif problems(line):
            reject(op, "; ".join(problems(line)))
        elif any(re.search(x, line, re.I) for x in META):
            reject(op, "a note about the task, not a fact")
        else:
            seen.add(key(line))
            b.ops.append(op)
    return b


def refused(data: Optional[dict], problems: Callable[..., List[str]]) -> List[str]:
    """Whether the whole reply is unusable (worth one retry): unparsable, or a refusal in it."""
    if data is None:
        return ["not the JSON asked for"]
    texts = data.get("add", []) + [str(u.get("new") or "") for u in data.get("update", [])]
    return sorted({p for t in texts for p in problems(t) if p.startswith("refusal")})


@dataclass
class Condensed:
    """Condense's proposal: shown as before/after, applied only when the user says so."""
    before: List[str]
    after: List[str]
    problems: List[str] = field(default_factory=list)
    text: str = ""                  # the raw reply, viewable


def condense_problems(before: Sequence[str], after: Sequence[str], problems: Callable[..., List[str]],
                      names: Callable[[str], set]) -> List[str]:
    """Like a merge's checks: refusals, explicit words, names, and not much shorter."""
    if before and not after:
        return ["empty"]
    old, new = "\n".join(before), "\n".join(after)
    words = len(re.findall(r"\w+", old))
    out = problems(new, max(1, int(words * 0.4)), old)
    lost = sorted(n for n in names(old) if n not in new)
    if len(lost) > max(1, len(names(old)) // 10):
        out.append("names left out: " + ", ".join(lost))
    return out


def condense_ops(before: Sequence[str], after: Sequence[str]) -> List[dict]:
    """Every old line out, the new ones in (one entry, so one Undo puts them all back)."""
    return ([{"op": "remove", "line": x, "at": 0} for x in before]
            + [{"op": "add", "line": x, "at": i} for i, x in enumerate(after)])


def unique(lines: Sequence[str]) -> List[str]:
    out, seen = [], set()
    for x in lines:
        x = line_of(x)
        if x and key(x) not in seen:
            seen.add(key(x))
            out.append(x)
    return out

