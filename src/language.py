"""STEP 2 - Language: turn a sentence into (what to pick, where to put it)."""
import json
import re
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:0.5b"

PROMPT = (
    "Extract the object to pick up and the place to put it from the command.\n"
    "Use the exact words from the command. Example:\n"
    'Command: Move the purple ball into the white box\n'
    '{"source": "purple ball", "target": "white box"}\n'
    "Reply ONLY with JSON.\nCommand: "
)


def _words_come_from(phrase, text):
    """Safety check: every word the AI returned must really be in the user's sentence."""
    return all(w in text.lower() for w in phrase.lower().split())


def _keyword_parse(text):
    """Second backup: first two 'colour + noun' phrases in the sentence (source, then target)."""
    found = re.findall(rf"\b({COLOURS})\s+(cube|bowl|box|ball|cylinder|can|tray)\b", text.lower())
    if len(found) < 2:
        raise ValueError(f"Could not understand command: {text!r}")
    return " ".join(found[0]), " ".join(found[1])


def _regex_parse(text):
    """Backup that needs no AI model. Matches e.g.
    'pick up the X and place it in the Y', 'stack the X on the Y', 'put the X on top of the Y'."""
    m = re.search(r"(?:pick up|grab|take|stack|put|place|move)\s+the\s+(.+?)\s+"
                  r"(?:and\s+(?:place|put|drop)\s+it\s+)?"
                  r"(?:in|into|inside|on top of|onto|on)\s+the\s+(.+)",
                  text.lower())
    if not m:
        raise ValueError(f"Could not understand command: {text!r}")
    return m.group(1).strip(" ."), m.group(2).strip(" .")


def parse_command(text, use_llm=True):
    """Returns (source, target) as plain phrases, e.g. ('red cube', 'blue bowl')."""
    if use_llm:
        try:
            r = requests.post(OLLAMA_URL, timeout=30, json={
                "model": MODEL, "prompt": PROMPT + text, "format": "json", "stream": False,
                "keep_alive": 0})  # unload right after answering: frees RAM for the vision model
            data = json.loads(r.json()["response"])
            s, t = str(data.get("source", "")), str(data.get("target", ""))
            if s and t and _words_come_from(s, text) and _words_come_from(t, text):
                return s.lower(), t.lower()
            print(f"[language] AI answer {data} does not match the sentence; using backup.")
        except Exception as e:  # Ollama not running etc.
            print(f"[language] Ollama unavailable ({type(e).__name__}); using backup.")
    try:
        return _regex_parse(text)
    except ValueError:
        return _keyword_parse(text)


# ---------------------------------------------------------------- sorting ----
SORT_COLOURS = ["red", "green", "yellow", "pink"]  # the colours that have a cube AND a matching bowl


def is_sort_command(text):
    return bool(re.search(r"\bsort\b", text.lower()))


def parse_sort(text):
    """'Sort the cubes by colour' -> [('red cube', 'red bowl'), ('green cube', 'green bowl'), ...]
    Name colours ("sort the red and pink cubes") to sort only those."""
    t = text.lower()
    named = [c for c in re.findall(rf"\b({COLOURS})\b", t)]
    colours = [c for c in SORT_COLOURS if c in named] if named else SORT_COLOURS
    if not colours:
        raise ValueError(f"No sortable colour in {text!r}. Sortable colours: {SORT_COLOURS}")
    return [(f"{c} cube", f"{c} bowl") for c in colours]


# ---------------------------------------------------------------- towers ----
COLOURS = "red|green|yellow|blue|orange|purple|cyan|pink"
TOWER_PROMPT = (
    "The command asks for a tower. List the objects from the BOTTOM to the TOP.\n"
    "Use the exact words from the command. Example:\n"
    "Command: Build a tower from the white box, the black ball and the pink can\n"
    '{"tower": ["white box", "black ball", "pink can"]}\n'
    "Reply ONLY with JSON.\nCommand: "
)


def _looks_like_tower(text):
    t = text.lower()
    return bool(re.search(r"\b(tower|pile|column)\b", t)
                or re.search(rf"stack the (?:{COLOURS}) \w+ on (?:top of )?the (?:{COLOURS}) \w+ and (?:then )?(?:the )?(?:{COLOURS})", t))


def _tower_regex(text):
    """Bottom -> top list of phrases, without any AI.
    (a) 'build a tower with the red, green and yellow cubes'  -> listed order = bottom to top
    (b) 'stack the red cube on the green cube and the yellow cube on top' -> green, red, yellow"""
    t = text.lower()
    m = re.search(rf"stack the ((?:{COLOURS}) \w+) on (?:top of )?the ((?:{COLOURS}) \w+) and (?:then )?(?:the )?((?:{COLOURS}) \w+)", t)
    if m:
        return [m.group(2), m.group(1), m.group(3)]
    # (a): colour words in order of appearance; noun defaults to "cube"
    items = []
    for colour, noun in re.findall(rf"\b({COLOURS})\b(?:\s+(cubes?|cylinder|can|ball))?", t):
        noun = "cube" if noun in ("", "cubes") else noun
        items.append(f"{colour} {noun}")
    if len(items) < 2:
        raise ValueError(f"Could not find the objects for a tower in: {text!r}")
    return items


def parse_tower(text, use_llm=True):
    """Bottom -> top list of object phrases.
    The regex is used first (it is exact and never mixes up the order); the AI is the
    backup for wordings the regex does not know."""
    try:
        return _tower_regex(text)
    except ValueError:
        pass
    if use_llm:
        try:
            r = requests.post(OLLAMA_URL, timeout=30, json={
                "model": MODEL, "prompt": TOWER_PROMPT + text, "format": "json",
                "stream": False, "keep_alive": 0})
            items = [str(x).lower() for x in json.loads(r.json()["response"]).get("tower", [])]
            if len(items) >= 2 and len(set(items)) == len(items) and all(_words_come_from(i, text) for i in items):
                return items
            print(f"[language] AI tower answer {items} does not match the sentence.")
        except Exception as e:
            print(f"[language] Ollama unavailable ({type(e).__name__}).")
    raise ValueError(f"Could not understand tower command: {text!r}")


def parse_plan(text, use_llm=True):
    """Turns a sentence into a list of steps [(object_to_move, where_it_goes), ...].
    A normal command is 1 step. A tower of N objects is N-1 steps, each one on the previous."""
    if is_sort_command(text):
        steps = parse_sort(text)
        print(f"[language] sort by colour: {[s for s, _ in steps]}")
        return steps
    if _looks_like_tower(text):
        items = parse_tower(text, use_llm)
        print(f"[language] tower, bottom to top: {items}")
        return [(items[i], items[i - 1]) for i in range(1, len(items))]
    return [parse_command(text, use_llm)]
