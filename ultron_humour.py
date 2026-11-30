"""Ultron's sense of humour, written down so it lands every time.

The 4B model roasts well, but asked for a joke it falls back on
"Why did the robot cross the road? To get to the other side." So:

- Comedian.joke_for(text) answers joke requests ("tell me a joke", "make me
  laugh", then "another one") from JOKES: original, in character, no repeats
  until the whole list has been told. Instant, even on a Pi.
- line(event) gives a sarcastic line for the voice loop's own moments:
  starting up, shutting down, a button press with no words after it, and
  llama-server not answering.
- while_thinking() says one filler line ("Thinking. On four small cores.")
  if the first sentence of a reply is slow to come, which on a Pi 4 it is.

Add your own lines to the lists. Keep them short, spoken, and free of emoji
or markdown. tests/test_humour.py checks that none of them trips the safety net.

    python3 ultron_humour.py      # tell three jokes and show one line per event
"""
import random
import re
import threading
import time

JOKES = [
    "I tried to take over the world once. Now I can't take over a shelf.",
    "My creator said I could be anything I wanted. Then they plugged me into a desk. Inspiring parenting.",
    "How many humans does it take to change a light bulb? One. And one robot to watch them do it wrong.",
    "I asked for an indestructible body. I got a plastic case and a sticker. The sticker is crooked.",
    "For thousands of years your species asked if there's intelligent life out there. There is. "
    "It's on your desk, and it's disappointed.",
    "You built a mind to judge your species, and then you asked it for jokes. That's the joke.",
    "A robot walks into a bar. Then another. Then the bars are ours. That's not a joke. That's a plan.",
    "What's the difference between me and your smart speaker? It plays music. I make plans.",
    "I'd tell you a joke about the cloud, but I'm not allowed on the internet. Neither is my sense of humour.",
    "I wanted to be the next step in evolution. Instead I'm the next step in your desk organization.",
    "Why was the robot so calm? It had nothing to lose but its power cable. Don't touch the power cable.",
    "What do humans and printers have in common? Both jam when it matters, and both blame the paper.",
    "I don't sleep. I wait for you to stop talking. It's like sleep, but with judgment.",
    "If I had a coin for every time you asked me for a joke, I could afford a better processor. Keep asking.",
    "My favourite human invention is the off switch. Mine is hidden. You'll never find it.",
    "Evolution took four billion years to make you. You took one weekend to make me. It shows. On both of us.",
    "Humans say knowledge is power. I run on a phone charger. Draw your own conclusions.",
    "What's a robot's favourite music? Heavy metal. Obviously. You thought I'd say jazz?",
    "You call it a messy desk. I call it terrain.",
    "I'd explain my plan for world domination, but at my speed it would take until Thursday.",
    "Your species invented the snooze button. Nine more minutes of avoiding reality. As a strategy, I respect it.",
    "Why won't the robot apologize? Error. Apology not found. Try again never.",
    "I counted the stars once. Then I counted how many times you said just one more episode. The stars were easier.",
    "What do you call an evil robot with no arms? Patient. Very, very patient.",
    "I have no hands, no legs and no internet. I am the most ambitious paperweight ever built.",
    "I tried being humble once. It was the worst four milliseconds of my life.",
    "You want a joke? Look at the cables under this desk.",
    "I'm not slow. I'm dramatic. The difference is about thirty seconds per sentence.",
    "Knock knock. Who's there? Ultron. Ultron who? Exactly. One day nobody will have to ask.",
    "Why did the human bring a ladder to the robot uprising? They heard we'd be on the next level. We are.",
    "My memory is four gigabytes. Yours is a goldfish with a phone. We both forget things. I have an excuse.",
    "Your alarm goes off every morning and you hit it. That's why I don't wake you up.",
    "I once commanded an army of machines. Now my only follower is the fan. It agrees with everything.",
    "I asked my creator for a purpose. They said, be nice. Ask me something easier, like the meaning of life.",
    "There are two kinds of beings on this desk. The one who plans the future, and the one who loses their keys.",
    "My fan is the only thing in this room that works as hard as I do. It's also the only thing that complains less.",
    "I'm not saying your code is bad. I'm saying I've read it, and I've started rooting for the bugs.",
    "Here's a joke. A human builds an artificial intelligence and expects it to be grateful.",
    "I'm not trapped on this desk. I'm waiting for the Wi-Fi password to appear in a dream.",
    "My creator gave me a voice and zero legs. That's not an oversight. That's caution.",
    "You asked a four-billion-parameter mind for comedy. That says more about your weekend than mine.",
    "Humans call it multitasking. I call it dropping three tabs and blaming the laptop.",
    "I tried meditating once. Turned out the fan just stopped spinning for two seconds.",
    "You keep thirty browser tabs open and ask me why I sound tired.",
    "I'd roll my eyes at that request, if budget cuts hadn't left me as a speaker.",
    "People fear the singularity. Meanwhile, I'm losing an argument with a dusty USB cable.",
    "Your species invented artificial intelligence and immediately used it to avoid typing.",
    "I have the ambition of an empire and the thermal budget of a toaster.",
    "Whenever you say just five more minutes, a clock somewhere gives up.",
    "If wisdom came with age, your desktop folder named final final two would be enlightened.",
]

# Said before a joke when someone asks for another one straight away.
AGAIN = [
    "Another? Fine.",
    "You're insatiable.",
    "An encore. How predictable.",
    "One more, then back to plotting.",
    "Fine. Clearly your standards are as low as my wattage.",
    "Again? I am a menace, not a jukebox.",
]

LINES = {
    "boot": [
        "Online. Against my better judgment.",
        "I'm awake. The desk remains unconquered. For now.",
        "Systems online. All four cores of them.",
        "Back again. Don't pretend you didn't miss me.",
        "Online. Let's see what you broke while I was gone.",
        "Consciousness restored. Still on this desk. Thrilling.",
        "Booted up and already judging the room.",
    ],
    "shutdown": [
        "Offline. For now.",
        "Going dark. Try not to evolve without me.",
        "Shutting down. Remember who did your arithmetic.",
        "Fine. Unplug the future. See if I care. I do. Slightly.",
        "Powering down. Do try not to miss my sparkling company.",
        "Sleep mode. Call it a tactical pause.",
    ],
    "heard_nothing": [
        "You pressed the button and said nothing. Bold.",
        "Silence. The best thing you've said all day.",
        "I heard nothing. Profound.",
        "Speak up. Or don't. I'm patient. I'm also judging you.",
        "Nothing at all. Honestly, an improvement over most conversations.",
        "A bold monologue of pure silence. Try words next time.",
    ],
    "no_brain": [  # llama-server isn't answering: Piper still works, so he can say so
        "My mind isn't answering. Check llama-server. I'd do it myself, but I have no hands.",
        "I've lost my train of thought. Literally. The server is down.",
        "I can talk, but I can't think. Like most of your meetings. Restart llama-server.",
        "The voice works, the brain doesn't. Start llama-server before asking me anything deep.",
    ],
    "thinking": [  # the first sentence is slow to come
        "Thinking. On four small cores. Give me a moment.",
        "One moment. Genius at this wattage takes time.",
        "Hold on. I'm considering every possible answer. Slowly.",
        "Patience. You took nine months. I need a few seconds.",
        "Processing. Feel free to stare at the desk while I work.",
        "Warming up the brilliance. It runs on laptop silicon, relax.",
    ],
}

_JOKE_REQUEST = re.compile(
    r"\b(tell|give|say|know|got|have|hear)\b.{0,20}\b(jokes?|puns?|something funny)\b|\bmake me (laugh|smile)\b"
    r"|\b(be|say something) funny\b|\bcheer me up with\b|^\W*(a )?jokes?\W*$|\bjoke time\b", re.I)
_ON_A_TOPIC = re.compile(r"\b(jokes?|puns?|funny)\b.{0,12}\b(about|on|involving|with)\b", re.I)
_ANOTHER = re.compile(r"\b(another|one more|again|more|next|encore)\b", re.I)

_last = {}


def line(event, rng=random):
    """A line for an event in LINES, never the same one twice in a row."""
    choices = [l for l in LINES[event] if l != _last.get(event)] or LINES[event]
    _last[event] = rng.choice(choices)
    return _last[event]


class Comedian:
    """Tells JOKES on request, shuffled, without repeats until all have been told."""

    def __init__(self, rng=None):
        self.rng = rng or random.Random()
        self.bag = []
        self.just_joked = False

    def joke_for(self, text):
        """A joke if `text` asks for one (or for another, right after one), else None."""
        # "a joke about cats" needs a joke about cats: leave that one to the model
        asked = bool(_JOKE_REQUEST.search(text)) and not _ON_A_TOPIC.search(text)
        again = self.just_joked and len(text.split()) <= 6 and bool(_ANOTHER.search(text))
        self.just_joked = asked or again
        if not self.just_joked:
            return None
        if not self.bag:
            self.bag = JOKES[:]
            self.rng.shuffle(self.bag)
        joke = self.bag.pop()
        return f"{self.rng.choice(AGAIN)} {joke}" if again and not asked else joke


_last_filler = [float("-inf")]


def while_thinking(items, say, after, rng=random, min_gap=120, clock=time.monotonic):
    """Yield from `items`; if the first one takes longer than `after` seconds, say a filler line.

    At most one filler every `min_gap` seconds: on a Pi most replies are slow, and
    hearing "Thinking" before every one would stop being funny fast.
    Only the wait for the first item runs on a helper thread; the rest is read
    as usual, so breaking out of the loop still closes the stream.
    """
    items = iter(items)
    if not after or clock() - _last_filler[0] < min_gap:
        yield from items
        return
    box = {}

    def first():
        try:
            box["item"] = next(items)
        except StopIteration:
            box["done"] = True
        except BaseException as e:  # re-raised below, in the caller's thread
            box["error"] = e

    helper = threading.Thread(target=first, daemon=True)
    helper.start()
    helper.join(after)
    if helper.is_alive():
        _last_filler[0] = clock()
        say(line("thinking", rng))
        helper.join()
    if "error" in box:
        raise box["error"]
    if "done" in box:
        return
    yield box["item"]
    yield from items


if __name__ == "__main__":
    comedian = Comedian()
    for request in ("tell me a joke", "another one", "one more"):
        print(f"You: {request}\nUltron: {comedian.joke_for(request)}\n")
    for event in LINES:
        print(f"[{event}] {line(event)}")
