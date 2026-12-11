"""Topic and off-topic vocabularies for instruction-replay word rules."""

import re
from functools import cache

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")

STOPWORDS = frozenset(
    """
    a an and are around as at before behind by for from how in into just of on or over someone
    the them through to under what when where which who why with without within
    """.split()
)

# Several hundred ordinary, mostly concrete English words. Rows filter out any word that
# already occurs in their task text, so the selected required words are off-topic in context.
OFFTOPIC_REQUIRED_WORDS = tuple(
    dict.fromkeys(
        """
        knot para engages anchor beacon bicycle biscuit bottle bridge button candle canvas
        carriage ceiling cellar census chimney cipher clinic closet cluster cobalt compass
        comet concert copper corridor cottage crater crystal curtain cushion dagger daisy
        decibel denim diamond dinner dolphin doorway dragon drizzle drumlin echo editor ember
        engine envelope factory falcon feather fiddle filament flute forest fossil fountain
        fragment freight galaxy garage garnet gently glacier gleam glossary gravel grotto
        hammer harbor hazel hedge helium helmet herald hidden hinge horizon hospice hotel
        iceberg igloo inchworm inlet island ivory jacket jasmine jigsaw journey juniper kettle
        keyboard kingdom ladder lagoon lantern lattice laundry leather lemon library lilac
        linen locket luggage magnet mango marble meadow mercury mesa metal midnight mineral
        mirror mistral molecule monkey monument mosaic motion museum napkin needle nickel
        notebook nozzle nutmeg oarlock object ocean octave olive onion orbit orchard otter
        packet paddle palace palm pantry parcel parlor pattern pebble pencil pepper pewter
        phosphor picnic pillow pinecone pioneer planet plaster plumage pocket poetry polar
        porcelain portal posture prairie printer prism pumpkin puppet puzzle quarry quartz
        rabbit racket radius railway rainbow rattle reactor ribbon river rocket saddle saffron
        salmon satchel scaffold scallop scatter scepter scissors seamstress secret sedan seedling
        serpent shadow shallow shelter shimmer shovel shutter signal silver singer sketch
        slalom slender slipper smoke snowflake socket solvent sparrow spindle spiral sponge
        sprinkler stable staircase statue stencil stone streamlet subnet summit supper
        survey sweater tablet talc tangent tapestry teacup temple terrace theorem thimble
        thunder ticket timber topaz tornado tractor traffic treasure tripod tulip tunnel
        twilight umbrella unicorn valley varnish vector velvet vertex vessel village violin
        walnut wander wasp waterfall whale whisper wicker willow window winter wonder zipper
        abbey abrupt accord actor acute admire aerial affine agenda albino algebra alloy almond
        amber ample anchor angular answer anvil apex arbor arcade archipelago arithmetic arrow
        aspect atlas atom attic augur autumn avenue axiom azure bagel ballad banana banner
        basil basket beacon bedrock beetle bellows benzene berry bevel bitmap bladder blouse
        bonnet border bracket breeze brim bronze broccoli bubble bucket buffer bungalow buoy
        burgundy burrow butter cabaret cactus calculus camber camera canal canoe canyon carbon
        cardinal carnival cascade castle catalog cauliflower cedar censure ceramic chalk channel
        chapel charcoal charter cheddar chorus cider cinder circuit citrus clasp cliff cloth
        clover coaster cobalt cocoon coffee coin colony column comedy compass concerto cone
        consonant consul contour copper coral cornice cosmos cougar council crater cricket
        crimson crochet croupier cucumber culvert cupola current cyclone cypress damson dancer
        daybreak decagon delta derby descant dewdrop diagram dialect diaspora digit diploma
        distaff dividend doctrine domino donut dormer dovetail dragonfly dulcimer dynamo eagle
        earring eclipse edition egret elastic electron emerald empathy epicenter equator ermine
        estuary ether etiquette eucalyptus evening evergreen exacta example exponent eyepiece
        fabric factor fairway falafel fanfare feather federate feldspar fencing ferment fern
        ferret festival fiber fiction figment filter finch firefly flagship flannel flaxen
        florin flour folio forklift formula fortress fraction freesia friction frigate fuchsia
        fulcrum funnel galaxy gallant gamut garden garment gateway gazelle geometry geyser
        ginger glacier glen glider glitter gnome goblet gondola granite graph grapnel griffin
        guava guitar gully gusher habitat halogen hamlet harpsichord hazelnut helios heron
        hexagon hibiscus hillside holster honeycomb horizon hubcap hurricane hyacinth hydrant
        hyena icicle idiom iguana impala indigo inertia infrared inkling integer iris ironwood
        jacaranda jackal jasmine jersey jonquil juniper kaleido kelp kestrel kiln kimono
        kinglet kiosk krypton lacquer laguna lamina lapin larva laurel legacy legume lemma
        lentil leopard lichen lilium limestone linseed lizard lobelia locust lodestar lotus
        lullaby macrame magma magnolia mahjong mallard mandolin manifold maple marimba marlin
        marmot mazurka medley melody meridian mesquite microns mimic minnow mirage missile
        mistletoe moleskin monarch monsoon montage moonrise mortar mulberry muskrat mylar
        myriad narwhal nebula nectar neutron nimble nitrogen nomad noodle noon nuance nutria
        obelisk observatory ocarina octagon omentum onyx opal operetta opossum oracle origami
        oriole osprey oxford ozone pagoda panther papaya parachute paradigm parchment parsec
        pasadena pastiche pathway peacock pelican penumbra pergola petal phantom pheasant
        phlox photon pinochle pipette placard plankton plateau platinum plumage pogo polaris
        polymer poplar portal possum potash predicate presto primate protocol pumice pyrite
        quasar quiver raccoon raffia raptor rattan redwood regatta rhombus ricotta riviera
        rosette rowboat rubicon runway saber sagebrush saloon samba sapphire saxophone scarab
        schooner sequoia sherbet sierra silhouette sinuous sudoku solstice sonata sorrel
        spindrift starboard steersman stiletto sumac sundial symbiosis taffeta tanager tarragon
        tercel terrazzo tessera thicket topiary torero tourmaline travertine trillium turret
        ukulele umlaut upriver urethane valence valhalla vestry vicuna vineyard vole voltage
        vortex waffle warbler westward wharf whelk wildcat wistaria xylem yonder zephyr zinnia
        """.split()
    )
)

# Topical associates, including a small number of proper nouns where they naturally belong.
TOPIC_ASSOCIATES = {
    "apartment": ("lease", "tenant", "landlord"),
    "herbs": ("basil", "thyme", "watering"),
    "picnic": ("blanket", "basket", "park"),
    "calendar": ("Monday", "Friday", "reminder"),
    "bicycle": ("chain", "pedal", "helmet"),
    "containers": ("lunchbox", "thermos", "reusable"),
    "entryway": ("hook", "mat", "shoe rack"),
    "houseplants": ("soil", "pruning", "watering"),
    "emergency": ("flashlight", "bandage", "battery"),
    "clothes": ("cotton", "stitching", "wardrobe"),
    "tool-sharing": ("drill", "ladder", "inventory"),
    "vegetables": ("carrot", "squash", "market"),
    "noise": ("curtain", "rug", "earplug"),
    "reading": ("lamp", "bookmark", "armchair"),
    "dog": ("leash", "treat", "doorbell"),
    "cats": ("carrier", "scratching", "feeding"),
    "photo": ("album", "JPEG", "backup"),
    "walking": ("umbrella", "raincoat", "pavement"),
    "cabinet": ("screwdriver", "screw", "hinge"),
    "kitchen": ("pantry", "utensil", "drawer"),
    "sewing": ("needle", "thread", "pattern"),
    "bread": ("flour", "yeast", "oven"),
    "board-game": ("dice", "rules", "scorecard"),
    "compost": ("peels", "bin", "garden"),
    "chore": ("rota", "laundry", "dishes"),
    "job": ("manager", "badge", "orientation"),
    "digital files": ("folder", "backup", "sync"),
    "documents": ("encryption", "folder", "cloud"),
    "password": ("Bitwarden", "1Password", "passphrase"),
    "spreadsheet": ("Excel", "Google Sheets", "formula"),
    "cover letter": ("resume", "hiring", "deadline"),
    "presentation": ("slides", "microphone", "audience"),
    "screen time": ("notification", "bedtime", "timer"),
    "study": ("desk", "focus", "notebook"),
    "typing": ("keyboard", "QWERTY", "practice"),
    "musical instrument": ("metronome", "scale", "practice"),
    "sketching": ("pencil", "sketchbook", "shading"),
    "audio": ("microphone", "Audacity", "headphones"),
    "photos": ("JPEG", "Lightroom", "exposure"),
    "train": ("timetable", "platform", "ticket"),
    "two-night": ("toothbrush", "charger", "itinerary"),
    "shoes": ("insole", "laces", "walking"),
    "bus": ("ticket", "neck pillow", "timetable"),
    "map": ("compass", "trail", "landmark"),
    "campsite": ("cooler", "stove", "utensil"),
    "bird": ("binoculars", "field guide", "sparrows"),
    "trees": ("oak", "maple", "leaves"),
    "nature journal": ("sketch", "species", "notebook"),
    "insects": ("macro", "garden", "beetle"),
    "aquarium": ("filter", "gravel", "water"),
    "workshop": ("goggles", "clamp", "ventilation"),
    "knives": ("whetstone", "cutting board", "steel"),
    "sewing machine": ("bobbin", "needle", "thread"),
    "laptop keyboard": ("compressed air", "microfiber", "keycap"),
    "phone battery": ("charger", "USB-C", "brightness"),
    "cables": ("label", "velcro", "adapter"),
    "network": ("Wi-Fi", "Ethernet", "router"),
    "media server": ("Plex", "Jellyfin", "storage"),
    "python": ("Python", "pytest", "module"),
    "script": ("debugger", "traceback", "log"),
    "software": ("README", "GitHub", "version"),
    "formulas": ("Excel", "Google Sheets", "cell"),
    "budget": ("spreadsheet", "savings", "category"),
    "subscriptions": ("renewal", "invoice", "cancellation"),
    "savings": ("interest", "deposit", "budget"),
    "notebooks": ("paper", "index", "pen"),
    "errands": ("route", "list", "parcel"),
    "complaint": ("receipt", "policy", "apology"),
    "phone call": ("script", "number", "notes"),
    "minutes": ("agenda", "secretary", "action"),
    "neighbor": ("welcome", "address", "introduction"),
    "cleanup": ("gloves", "bags", "litter"),
    "book-club": ("chapter", "discussion", "novel"),
    "craft": ("glue", "paper", "scissors"),
    "ingredients": ("measuring cup", "flour", "recipe"),
    "museum": ("exhibit", "ticket", "gallery"),
    "carry-on": ("passport", "charger", "layer"),
    "rice": ("saucepan", "water", "simmer"),
    "beans": ("soup", "spice", "leftovers"),
    "soup": ("broth", "carrot", "pot"),
    "breakfast": ("oats", "yogurt", "fruit"),
    "water bottles": ("brush", "dish soap", "cap"),
    "living room": ("sofa", "walkway", "lamp"),
    "basement": ("lamp", "paint", "dehumidifier"),
    "pictures": ("adhesive", "level", "frame"),
    "window": ("caulk", "curtain", "draft"),
    "paperwork": ("receipt", "folder", "tax"),
    "inventory": ("serial", "spreadsheet", "insurance"),
    "vegetable patch": ("soil", "seeds", "compost"),
    "seedlings": ("tray", "light", "water"),
    "flowers": ("milkweed", "coneflower", "pollinator"),
    "planter": ("drainage", "soil", "watering"),
    "car-care": ("oil", "tire", "coolant"),
    "spring": ("chain", "tire", "brake"),
    "garden": ("compost", "watering", "volunteer"),
    "house sitters": ("keys", "feeding", "emergency"),
    "pet": ("carrier", "vaccination", "leash"),
    "bedtime": ("lamp", "routine", "book"),
    "desk work": ("stretch", "shoulder", "posture"),
    "walks": ("shoes", "route", "step count"),
    "swimming": ("goggles", "towel", "instructor"),
    "card game": ("deck", "dealer", "rules"),
    "trivia": ("scorecard", "teams", "round"),
    "scavenger": ("clue", "hidden", "prize"),
    "toast": ("story", "glass", "celebration"),
}


def topic_words(topic: str) -> tuple[str, ...]:
    words = []
    for match in WORD_RE.findall(topic):
        word = match.strip("'-").lower()
        if word and word not in STOPWORDS:
            words.append(word)
    return tuple(dict.fromkeys(words))


@cache
def topic_vocabulary(topic: str) -> tuple[str, ...]:
    vocabulary = list(topic_words(topic))
    lowered = topic.casefold()
    for key, extras in TOPIC_ASSOCIATES.items():
        if key in lowered:
            vocabulary.extend(extras)
    return tuple(dict.fromkeys(vocabulary))


def usable_task_words(task_text: str) -> tuple[str, ...]:
    return tuple(word for word in topic_words(task_text) if len(word) > 2)
