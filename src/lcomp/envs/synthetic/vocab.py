"""Fixed vocabulary for the synthetic world. Single-word names keep parsing trivial.

Order matters: the generator samples from these tuples with a seeded RNG, so
editing them changes every generated episode.
"""

START_ROOM = "hall"

ROOMS: tuple[str, ...] = (
    "attic", "cellar", "kitchen", "library", "greenhouse", "garage", "pantry", "study",
    "nursery", "chapel", "armory", "gallery", "laundry", "observatory", "workshop",
    "conservatory", "ballroom", "vault", "stable", "office",
)  # fmt: skip

OBJECTS: tuple[str, ...] = (
    "key", "map", "lantern", "compass", "ledger", "amulet", "scroll", "dagger", "chalice",
    "telescope", "violin", "hourglass", "quill", "locket", "crown", "mirror", "globe",
    "candle", "ring", "journal",
)  # fmt: skip

FLAVOR: tuple[str, ...] = (
    "A bird sings somewhere outside the window.",
    "The floorboards creak as the house settles.",
    "Rain taps softly against the glass.",
    "A clock chimes in a distant corridor.",
    "The smell of old paper drifts through the air.",
    "Someone has left a cup of tea to go cold.",
    "A draft stirs the curtains for a moment.",
    "The lights flicker briefly, then steady.",
    "Footsteps echo upstairs and fade away.",
    "A cat watches you from the top of a bookcase.",
    "The wallpaper is peeling near the ceiling.",
    "Somewhere, a door closes gently.",
)

# Descriptive padding appended after a briefing message's fact when
# ``message_detail > 0``. None of these name a room or object or match a fact
# pattern, so they carry no information the task needs.
DETAIL: tuple[str, ...] = (
    "The note is written in a hurried, slanting hand.",
    "Whoever wrote this underlined several words twice.",
    "The paper smells faintly of smoke and lavender.",
    "A coffee stain darkens one corner of the page.",
    "The ink has smudged where a thumb pressed down.",
    "Someone has crossed out an earlier line and rewritten it.",
    "The message was folded into a tight square before delivery.",
    "A pressed flower falls out as you unfold it.",
    "The handwriting changes halfway through, as if a second person finished it.",
    "There is a small sketch of a bird in the margin.",
    "The courier says it was left on the front steps at dawn.",
    "Faint pencil marks show calculations that were later erased.",
    "The envelope bears a wax seal stamped with an unfamiliar crest.",
    "A date is written at the top, though the year is illegible.",
    "The last sentence trails off into a long dash.",
    "The paper is thick and expensive, with a watermark of a ship.",
    "Several words are written in an old-fashioned spelling.",
    "The note ends with an initial that you do not recognise.",
    "One edge of the page has been torn away carefully.",
    "A second, shorter note is pinned to the back, but it is blank.",
    "The writer apologises twice for the delay in sending word.",
    "A line at the bottom asks you to burn the message after reading.",
    "The words are spaced unevenly, as though written on a moving cart.",
    "Someone has added a tiny arrow pointing at nothing in particular.",
)

assert START_ROOM not in ROOMS
assert len(set(ROOMS)) == len(ROOMS) and len(set(OBJECTS)) == len(OBJECTS)
assert len(set(DETAIL)) == len(DETAIL)
