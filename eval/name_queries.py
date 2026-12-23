"""Queries with a weak answer key: a model counts as a hit when its file name
says so. Noisy (a "Troll_Shield" is a troll and a shield), so read these as a
difference between two arms over many queries, never as an accuracy."""
import re

NAMED = {
    "dragon": r"\bdragon(?!peak)", "troll": r"\btroll", "knight": r"\bknight",
    "barbarian warrior": r"\bbarbarian", "helmet": r"\bhelmet\b(?! *\))",
    "shield": r"\bshield", "sword": r"\bsword|\bgreatsword|\bestoc",
    "crossbow": r"\bcrossbow|\barbalest", "wizard staff": r"\bstaff",
    "war hammer": r"\bhammer", "spear": r"\bspear", "axe": r"\baxe|\bhatchet",
    "quiver of arrows": r"\bquiver", "skull": r"\bskull(?! *manor)",
    "bust of a character": r"\bbust", "wall section": r"\bwall",
    "snake": r"\bsnake|\bsnek|\bnaga", "gnome": r"\bgnome",
    "dwarf": r"\bdwarf|\bdwarven", "goblin": r"\bgoblin",
    "spaceship": r"\bspaceship|\bspace ship", "tower": r"\btower",
    "door": r"\bdoor", "house": r"\bhouse|\bhut\b|\bmanor",
    "throne": r"\bthrone", "pipe": r"\bpipe", "backpack": r"\bbackpack",
    "pistol": r"\bpistol|\bgun\b|\bguns\b", "lantern": r"\blantern",
    "treasure chest": r"\bchest", "tree": r"\btree",
    "campfire": r"\bcampfire|\bbonfire", "tent": r"\btents?\b",
    "cannon": r"\bcannon", "vampire": r"\bvampire", "skeleton": r"\bskeleton",
    "wyvern": r"\bwyvern", "dinosaur": r"\bdino|\bsaur",
    "spell book": r"\bgrimoire|\bbook|\btome", "wheel": r"\bwheel",
    "chariot": r"\bchariot", "dagger": r"\bdagger|\bknife",
    "mace": r"\bmace\b", "pickaxe": r"\bpickaxe", "obelisk": r"\bobelisk",
    "barricade": r"\bbarricade", "tentacle": r"\btentacle",
    "lute": r"\blute|\bguitar", "wing": r"\bwings?\b",
    "mammoth": r"\bmammoth", "praying mantis": r"\bmantis|\bmantid",
    "deer": r"\bdeer|\bstag\b|\belk\b", "spider": r"\bspider",
    "wolf": r"\bwolf|\bwerewolf", "horse": r"\bhorse|\bsteed",
    "coffin": r"\bcoffin|\bsarcoph", "barrel": r"\bbarrel",
    "crate": r"\bcrate", "bridge": r"\bbridge",
    "robot": r"\brobot|\bmech\b|\bmecha\b", "witch": r"\bwitch",
    "wizard or mage": r"\bwizard|\bmage\b|\bsorcer|\bwarlo",
    "demon": r"\bdemon|\bdaemon", "zombie": r"\bzombie",
    "rock": r"\brocks?\b|\bboulder", "pillar or column": r"\bpillar|\bcolumn",
    "tombstone or grave": r"\btomb|\bgrave", "table": r"\btable",
    "chair": r"\bchair|\bstool|\bbench\b", "bed": r"\bbed\b",
    "mask": r"\bmask\b(?! *\))", "hand": r"\bhand\b|\bfist\b",
    "saddled mount with rider": r"\brider\b", "torso": r"\btorso",
    "leg": r"\blegs?\b", "arm": r"\barm\b", "human head": r"\bhead\b",
    "tail": r"\btail\b", "stairs": r"\bstair", "gate": r"\bgate\b",
    "archer with a bow": r"\barcher|\branger", "elemental": r"\belemental",
    "boat or ship": r"\bboat|\bship\b", "tank vehicle": r"\btank\b|\btruck|\bcar\b",
    "computer console": r"\bconsole|\bcomputer|\bterminal",
    "flag or banner": r"\bflag|\bbanner",
    "potion bottle": r"\bpotion|\bbottle|\bflask", "cage": r"\bcage",
    "altar": r"\baltar", "well": r"\bwell\b", "fence": r"\bfence",
    "statue": r"\bstatue", "bear": r"\bbear\b", "rat": r"\brats?\b",
    "octopus or kraken": r"\bkraken|\boctop", "mushroom": r"\bmushroom|\bfung",
    "pumpkin": r"\bpumpkin", "crystal": r"\bcrystal", "torch": r"\btorch",
    "ladder": r"\bladder", "bird": r"\bbird|\bowl\b|\braven|\beagle",
    "lion or big cat": r"\blion|\bsmilodon|\btiger", "alien": r"\balien",
    "monk": r"\bmonk\b",
}

# No answer key: for how much a ranking moves, not whether it is right.
UNLABELLED = """a woman in armor|a hooded figure|an angel with wings|a pirate|
a king on a throne|a musician playing an instrument|a sci-fi soldier with a rifle|
a ruined building|dungeon floor tile|a flying creature|a large monster with claws|
a cute animal|a character casting magic|a priest or cleric|
an assassin with two daggers|a samurai|a giant with a club|a horned demon|
an undead warrior|a mechanical walker|industrial machinery|a gun turret|
futuristic crate|a base for a miniature|a severed limb|an empty hand grip|
a fantasy weapon|a bag or pouch|a tavern prop|a cooking pot|a market stall|
a wooden cart|a stone archway|a bookshelf|a calibration print|a person sitting down|
a person kneeling|two characters fighting|a mounted knight|a centaur|a minotaur|
a mermaid|a sea monster|an insect creature|a plant monster|a ghost|a cyborg|
a police or guard character|a child|an old man with a beard""".replace("\n", "").split("|")


def stem(rel):
    """`Kit/BigTroll_01.stl` as "big troll 01", which is what NAMED matches."""
    s = rel.split("/")[-1].rsplit(".", 1)[0]
    return re.sub(r"[_\-]+", " ", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)).lower()
