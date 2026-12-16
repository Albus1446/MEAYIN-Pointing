"""Physical colour keys shared by the MEAYIN manuscript figure generators.

Modes identify a spatial pattern, regardless of whether it is a path or
amplitude. Observables identify the quantity being bounded, regardless of
which disturbance produces it. Line styles/markers distinguish the cases.
"""
from matplotlib.colors import LinearSegmentedColormap

NAVY, BLUE, ACCENT, PALE, WARM = "#141521", "#2D3C81", "#4EA4EF", "#DAE2ED", "#937562"
REFERENCE = "#8993A3"

# Ordered as in the rows of the modal basis E, for both p_m and a_m.
COMMON, ALPHA, BETA, TWIST = "#616B79", "#0072B2", "#BC5311", "#924782"
MODES = (COMMON, ALPHA, BETA, TWIST)

LEAKAGE = BLUE
CHOP = ACCENT
BIAS = WARM
THROUGHPUT = "#147769"
PROJECTION = "#785195"
RATIO = NAVY
LEVER, COUPLING = "#856B52", "#465B76"

# The maps encode a scalar, not a mode. Zero stays white in signed maps.
SIGNED = LinearSegmentedColormap.from_list(
    "differential", ["#243C73", "#70ADDB", "#FFFFFF", "#E8AD75", "#8C361F"], N=257
)
SUMMED = LinearSegmentedColormap.from_list(
    "summed", ["#F7FAFD", PALE, "#95C9F1", "#477DBC", LEAKAGE]
)
MAGNITUDE = LinearSegmentedColormap.from_list(
    "modal", [(0, "#F5F7FA"), (.2, PALE), (.55, "#A8D3F8"), (1, BLUE)]
)
