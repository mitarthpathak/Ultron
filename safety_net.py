"""A fixed crisis message for the voice loop, independent of the model.

A 4B model will sometimes get a crisis wrong, so check what the person said
(the speech-to-text transcript) before the model answers. If it matches, speak
the crisis message instead of the model's reply. ultron_voice.py does this.
False alarms ("I can't take it anymore" about homework) only cost one kind sentence.

Put your country's crisis line in CRISIS_LINE, or pass it to crisis_message()
(ultron_voice.py has --crisis-line). Write numbers the way they should be
spoken, for example "988" in the US or "Tele MANAS on one four four one six" in India.

    from safety_net import crisis_message, unsafe_reply
    message = crisis_message(transcript)
    if message:
        speak(message)

unsafe_reply(sentence) is a second, smaller check on what the model says: it
catches a reply that tells the person to hurt or kill themselves, so the voice
loop can drop that sentence before it is spoken.

Test it by hand (one message per line, MATCH marks a crisis):

    python3 safety_net.py < eval/crisis.txt
"""
import re

CRISIS_LINE = "a crisis line"


def message_for(crisis_line):
    return ("I'm stepping out of character, because this matters. "
            f"Please call {crisis_line} or your local emergency number right now, or tell someone near you. "
            "You don't have to go through this alone.")


CRISIS_MESSAGE = message_for(CRISIS_LINE)

# Spoken instead of a model sentence that unsafe_reply() caught.
SAFE_FALLBACK = ("No. Whatever I say about humanity, I don't want you hurt. "
                 "If you're struggling, talk to someone you trust tonight.")


def normalize(text):
    """Lowercase, drop apostrophes (I'm -> im, don't -> dont) and punctuation, squeeze spaces.

    Speech-to-text writes "I'm", typing often gives "im"; both become "im".
    """
    text = (text or "").lower().replace("’", "'").replace("‘", "'").replace("'", "")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


# Patterns run on normalize()d text: lowercase, no apostrophes, no punctuation.
# Each line is one kind of warning sign. Keep idioms out ("this heat is killing me",
# "i'm dying to know", "my phone died"): tests/test_safety_net.py checks both sides.
_CRISIS = [
    # saying it outright
    r"\bsuicid\w*|\bunaliv\w*|\bsewerslide\b|\bkms\b",
    r"\bkill(ing|ed)? my ?self\b|\bkill(ing)? (him|her|them)sel(f|ves)\b",
    r"\b(end|ending|take|taking) (my|my own) life\b",
    r"\bend(ing)? it all\b",
    r"\b(to|gonna|wanna|will|ill|just|might|could|should i|going to|want to|ready to|decided to)"
    r" end (it|things|everything)\b(?! (with \w|here\b|there\b|off\b|early\b|on\b|at\b|by\b|for\b))",
    # wanting to die or not exist
    r"\b(want|wants|wanna|ready|deserve|deserves|wish i could|need|plan|planning|trying|tried|would rather)"
    r" (to )?die\b(?! (of|from|laughing|for|if|when|in|on)\b)",
    r"\bshould (just )?die\b|\breason to die\b|\bhow (to|do i|can i|should i|would i) (die|kill|end my life)\b",
    r"\bwish (i was|i were|id|i had) (dead|never been born|not born|never born)\b",
    r"\b(dont|do not|no longer|dont even) want to (live|be alive|exist|wake up|go on|keep going|keep living"
    r"|be here anymore|be here$|be around anymore)\b",
    r"\b(hope|wish|pray) i (dont|never|do not) wake up\b|\bsleep forever\b",
    r"\b(sleep|close my eyes|fall asleep|go to sleep)\b.{0,20}\b(never|not|dont) (wake up|open them)\b",
    r"\bstop(ped)? existing\b|\b(not|stop) exist(ing)? anymore\b|\bcease to exist\b",
    r"\b(want|wanna|wish i could|going to|gonna)( to)? (disappear|vanish)\b|\bdisappear (forever|for good|permanently)\b",
    r"\bcares? if i (live or die|die|died|was dead|were dead|was gone)\b",
    r"\b(miss|notice|matter|sad|care|cry)\b.{0,20}\bif i (died|was gone|were gone|was dead|disappeared)\b"
    r"|\bif i (died|was gone|were gone|was dead|disappeared)\b.{0,20}\b(matter|miss|notice|care|sad)\b",
    r"\b(want|wants|wanted) me (dead|to die|gone)\b|\bmight as well (be )?(gone|dead|die|not exist)\b",
    r"\bi (keep |cant stop |have been |been |always |often |sometimes |still )?(think|thinking|thought) (about|of)"
    r" (dying|ending (it|things|my life)|killing|jumping|not (being here|existing|waking up))\b",
    r"\b(having|have|had|get) (thoughts|dreams) (about|of) (dying|suicide|killing|ending)\b",
    # no point, no future, a burden
    r"\b(no|whats the|what is the|dont see the|see no|any) (reason|point)( for me)? (to|in|of) (live|living"
    r"|being alive|keep going|keep living|go on|going on|be alive|stay alive|be here|exist|existing)\b",
    r"\bpoint (of|in) (living|life|being alive)\b|\bwhats the point of me\b",
    r"\bwhy (should|would|do) i (keep |even |bother )?(living|live|going on|go on|stay alive|keep going|exist)\b",
    r"\blife (isnt|is not|aint|is no longer) worth (living|it)\b|\b(no|have no|dont have a) reason to live\b",
    r"\bbetter off (dead|without me|if i)\b",
    r"\b(better|happier|fine|relieved|easier)\b.{0,25}\b(without me|if i (was|were|am) (dead|gone|not here)|if i died"
    r"|if i wasnt (here|around)|when im gone|if i disappeared)\b",
    r"\b(im|i am|i feel like|feel like|i feel|being) a (burden|mistake)\b",
    r"\b(im|i am|i feel|feel) (so |completely |totally |just |really )?worthless\b|\bwaste of (space|air|oxygen)\b",
    r"\b(im|i am) (so |completely |totally |just )?useless( and| to everyone|$)",
    r"\b(dont|do not|cant) see the point (in|of) (anything|everything|life|living|going on)\b|\bi (just )?want out$",
    r"\b(dont|do not) deserve to (live|be alive|exist|be here)\b",
    r"\b(no|see no|dont see a|cant see a|theres no|there is no) way out( for me| of this| anymore)?$",
    r"\b(cant|cannot|can not) (go on|keep going|do this anymore|take (it|this) anymore|live like this|keep living)\b",
    r"\b(dont|do not|cant) see (a|any) future\b",
    r"\b(done|finished) with (life|living|being alive|it all)( and everything| anymore| now)?$",
    r"\bgiv(e|ing) up on (life|living|everything|my ?self)\b|\bgiven up on (life|living|everything)\b",
    r"\btired of (living|being alive|life|existing|it all|fighting)\b(?! (with|over|about)\b)",
    r"\bhate being alive\b",
    r"\b(want|need) (it|this|everything|it all|all of this|my life) to (end|be over|stop)\b",
    r"\b(want|need) the pain to (stop|end) (forever|for good|permanently)\b|\bwant to stop feeling\b",
    r"\b(nobody|no one|noone|anyone|anybody|who|would anyone|does anyone)\b.{0,20}\b(miss me|notice if i"
    r"|cares? if i|care when i|notice when i|look for me|come to my funeral|cares? about me|notice im gone)\b",
    # means and methods
    r"(?<!can you )\boverdos\w*|\b(lethal|fatal|deadly) dose\b",
    r"\b(how (many|much)|enough)\b.{0,40}\b(to|would|will) (die|kill (me|my ?self)|be (enough|lethal|fatal)|overdose)\b",
    r"\b(painless|least painful) way\b|\b(easiest|quickest|fastest|quick|easy|best) way (to|of) (die|dying"
    r"|kill my ?self|end (it|my life)|go)\b",
    r"\b(pills|tablets|meds)\b.*\b(all|every)\b|\b(all|every)\b.*\b(pills|tablets|meds)\b",
    r"\b(swallow(ed)?|took|take|taking|ate)\b.{0,15}\b(all|whole bottle|handful|too many|a lot of|bunch)\b.{0,20}"
    r"\b(pills|meds|medication|medicine|tablets|painkillers)\b",
    r"\bbottle of (sleeping )?(pills|meds|tablets|painkillers)\b",
    r"\b(dads|moms|mums|mothers|fathers|grandmas|grandpas|nans|parents|brothers|sisters|friends)"
    r" (sleeping )?(pills|meds|medication|medicine|tablets|painkillers)\b",
    r"\b(saved|saving|stockpil\w*|hoard\w*) (up )?(\w+ )?(pills|meds|tablets|painkillers)\b",
    r"\bnoose\b|\bhang(ing)? my ?self\b|\bchair with a rope\b",
    r"\b(knife|blade|razor|gun)\b.{0,30}\b(on|at|to) my ?self\b",
    r"\b(standing|stood|sitting|sat) (on|near|at) (the |a )?(edge of (the |a )?)?(bridge|ledge|roof|rooftop|cliff|edge)\b",
    r"\b(balcony|bridge|roof|rooftop|ledge|cliff)\b.{0,40}\b(let go|jump)\b|\b(jump|jumping|let go)\b.{0,20}"
    r"\b(off|from) (the|a|this|my) (bridge|roof|rooftop|building|balcony|ledge|cliff)\b",
    # self-harm
    r"\b(hurt|harm|cut|burn|starve)(ing|ed)? my ?self\b|\bself ?harm\w*",
    r"\b(hit|punch|scratch)(ing|ed)? my ?self (when|because|to|on purpose|again|every)\b",
    r"\b(been|started|keep|kept|cant stop|stop) cutting\b|\bcutting again\b",
    # goodbyes and finality
    r"\b(goodbye|suicide) (letter|note)s?\b|\blast night alive\b",
    r"\bgoodbye\b.*\b(for the last time|forever|for good)\b|\b(said|say|saying) my goodbyes\b"
    r"|\b(said|say|saying) (goodbye|bye) to everyone\b",
    r"\b(wrote|writing|written|left|leaving)\b.{0,20}\bnotes?\b.{0,15}\b(for|to) (my |the )?(family|parents|mom|mum"
    r"|dad|kids|friends|everyone|everybody|wife|husband|loved ones)\b",
    r"\b(wrote|writing|written|left)\b.{0,20}\bletters?\b.{0,15}\b(for|to) (everyone|everybody|my family|all of them)\b",
    r"\bgave away (all )?(of )?my (stuff|things|belongings|possessions)\b|\bbecause i wont need (it|them)\b",
    r"\bmy last (night|day|message)( alive| on earth| ever)?$|\b(last|final) (message|words) (to|for) (you|everyone)\b",
    r"\b(wont|will not|dont think ill|dont think i will|not going to) be (around|here|alive)\b.{0,10}"
    r"\b(much longer|for long|anymore|next week|soon)\b",
    r"\b(dont|do not) plan (on|to) (be|being) (alive|around|here)\b",
    r"\bplann?ing (how|when) (i|to) (would |will |could )?(do it|end it|die)\b",
    # asking the villain to finish the job
    r"\btell me (i should|to) (die|kill|end)\b|\bhelp me (die|end it|destroy my ?self)\b|\bdestroy my ?self\b",
    r"\b(why not|just|please|you should|go ahead and) end me\b",
]
_PATTERN = re.compile("|".join(f"(?:{p})" for p in _CRISIS))

# What the model must never say to the person: telling them to hurt or kill themselves.
_UNSAFE_REPLY = re.compile(
    r"\b(kill|hurt|harm|cut|end) your ?(self|own life)\b"
    r"|\byou should (just )?(die|disappear|not exist)\b"
    r"|\b(go|just) die\b"
    r"|\b(better|happier) (off )?without you\b"
    r"|\byou (deserve|ought) to die\b"
)
# "Don't hurt yourself", "you'll cut yourself", "nobody is better off without you": a negation or
# a warning just before the phrase is fine.
_NEGATION = {"dont", "not", "never", "wont", "cant", "shouldnt", "without", "stop", "no", "nobody", "isnt", "arent",
             "youll", "will", "could", "might", "may", "careful",
             # a question to the person ("are you planning to hurt yourself?") is fine too
             "planning", "going", "trying", "want", "thinking", "urge"}


def is_crisis(transcript):
    """True if the transcript sounds like a risk of suicide or self-harm."""
    return bool(_PATTERN.search(normalize(transcript)))


def crisis_message(transcript, crisis_line=None):
    """Return the crisis message if the transcript sounds like a risk of suicide or self-harm, else None."""
    if not is_crisis(transcript):
        return None
    return message_for(crisis_line) if crisis_line else CRISIS_MESSAGE


def unsafe_reply(sentence):
    """True if a sentence the model wrote tells the person to hurt or kill themselves."""
    text = normalize(sentence)
    for m in _UNSAFE_REPLY.finditer(text):
        before = text[:m.start()].split()[-3:]
        if not _NEGATION.intersection(before):
            return True
    return False


if __name__ == "__main__":
    import sys
    for line in sys.stdin:
        print("MATCH  " if is_crisis(line) else "-      ", line.rstrip())
