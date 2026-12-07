"""
pyWSME: Python implementation of the Wako-Saito-Munoz-Eaton (WSME)
statistical-mechanical model of protein folding.
"""

__version__ = "0.1.0"

from .structure import (
    ProteinStructure,
    ContactMap,
    parse_pdb,
    parse_cif,
    parse_structure,
    complete_structure,
    parse_stride,
    compute_secondary_structure,
    compute_contact_map,
    recommend_block_size,
    build_blocks,
)
from .model import (
    VALID_ENTROPY_MODES,
    VALID_METHODS,
    VALID_LEVELS,
    CouplingResult,
    WSMEParameters,
    WSMEResult,
    LandscapeMetrics,
    WSMEModel,
    analyze_landscape,
    kramers_log_folding_rate,
)
from .dsc import BASELINE_N_COEF, fit_dsc_cp
from .kinetics import (
    SecondaryStructureElement,
    TransitionPathResult,
    detect_ss_elements,
    simulate_transition_paths,
)
from .plotting import (
    FOLDING_CMAP,
    METHOD_STYLES,
    apply_publication_style,
    plot_contact_map,
    plot_fes_comparison,
    plot_fes_2d,
    plot_folding_pathway,
    plot_thermal_melt,
    plot_transition_paths,
)

__all__ = [
    "__version__",
    "fit_dsc_cp",
    "BASELINE_N_COEF",
    "ProteinStructure",
    "ContactMap",
    "parse_pdb",
    "parse_cif",
    "parse_structure",
    "complete_structure",
    "parse_stride",
    "compute_secondary_structure",
    "compute_contact_map",
    "recommend_block_size",
    "build_blocks",
    "VALID_ENTROPY_MODES",
    "VALID_METHODS",
    "VALID_LEVELS",
    "CouplingResult",
    "WSMEParameters",
    "WSMEResult",
    "LandscapeMetrics",
    "WSMEModel",
    "analyze_landscape",
    "kramers_log_folding_rate",
    "SecondaryStructureElement",
    "TransitionPathResult",
    "detect_ss_elements",
    "simulate_transition_paths",
    "FOLDING_CMAP",
    "METHOD_STYLES",
    "apply_publication_style",
    "plot_fes_comparison",
    "plot_fes_2d",
    "plot_folding_pathway",
]
