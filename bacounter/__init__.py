"""BaCounter: automated CFU counting on 96-spot agar plates.

Headless core (no Qt/napari): ``load -> calibrate -> detect plates -> fit grid
-> segment + count each droplet -> QC -> session / exports``.  Review happens in
the browser (``bacounter review``) or through the Lab Hub ``spotplate`` type.
"""

__version__ = "2.0.0"

# 96-spot format: 8 rows (A-H) x 12 columns (1-12).
ROWS = 8
COLS = 12
N_SPOTS = ROWS * COLS
