"""Deterministic campaign vocabulary and reference text for URL scoring."""

POSITIVE_CUES: dict[str, tuple[tuple[str, ...], float]] = {
    "home buying": (("home buying", "homebuyer", "homebuyers", "first time buyer", "first time buyers", "buy a home", "buying a home"), 1.6),
    "homes": (("home", "homes", "house", "houses", "homeowners", "homeowner"), 0.8),
    "new construction": (("new construction", "new homes", "homebuilder", "homebuilders", "floor plan", "floor plans", "townhome", "townhomes"), 1.7),
    "mortgages and financing": (("mortgage", "mortgages", "home loan", "home loans", "financing", "down payment", "interest rate"), 1.6),
    "housing and real estate": (("housing market", "real estate", "property market", "home prices", "housing"), 1.2),
    "home design and renovation": (("home design", "interior design", "renovation", "remodeling", "remodelling", "kitchen", "bathroom", "decor", "decoration"), 1.0),
    "outdoor living": (("outdoor living", "landscaping", "landscape", "garden", "patio", "backyard"), 0.9),
    "relocation and neighborhoods": (("relocation", "moving", "neighborhood", "neighborhoods", "neighbourhood", "neighbourhoods", "community guide"), 1.0),
    "home selling": (("selling a home", "sell a home", "home selling", "homes for sale", "house for sale", "real estate for sale", "real estate agent"), 1.2),
}

NEGATIVE_CUES: dict[str, tuple[tuple[str, ...], float]] = {
    "recipes and cooking": (("recipe", "recipes", "cooking", "cook", "baking", "food"), 1.7),
    "gifts and shopping": (("gift guide", "gift ideas", "shopping", "deals", "roundup"), 1.5),
    "celebrity and entertainment": (("celebrity", "entertainment", "gossip", "movies", "music"), 1.7),
    "sports and gaming": (("sports", "sport", "football", "basketball", "baseball", "gaming", "games"), 1.8),
    "politics and crime": (("politics", "political", "election", "crime", "police", "murder"), 1.8),
    "weather": (("weather", "forecast", "hurricane", "storm"), 1.6),
    "commercial property": (("commercial real estate", "commercial property", "office space", "industrial property"), 1.7),
    "rentals": (("rentals", "rental", "apartment", "apartments", "apartments for rent", "lease"), 1.5),
}

# Small, fixed topic documents provide a reproducible lexical TF-IDF signal.
# These are vocabulary references derived from the assignment brief, not labels.
POSITIVE_REFERENCE_DOCS = (
    "home buying homebuyer first time buyer purchase newly built home townhome",
    "new construction home builder houses floor plans housing communities",
    "mortgage home financing home loan down payment interest rate",
    "housing market real estate news property home prices buyer seller",
    "home design decor kitchen renovation remodeling interior design",
    "outdoor living landscaping garden patio backyard",
    "relocation moving neighborhood community guide homes",
)
NEGATIVE_REFERENCE_DOCS = (
    "recipe recipes cooking baking food kitchen meals",
    "gift guide shopping deals products roundup",
    "celebrity entertainment gossip movies music television",
    "sports football basketball baseball gaming games",
    "politics election crime police murder weather forecast storm",
    "commercial real estate office industrial property rental lease apartment",
)
