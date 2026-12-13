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

assert START_ROOM not in ROOMS
assert len(set(ROOMS)) == len(ROOMS) and len(set(OBJECTS)) == len(OBJECTS)
