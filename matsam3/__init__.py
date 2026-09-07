"""MatSAM3-VL research modules."""

from .ecma import ECMA, masked_mean_pool
from .sam3_bridge import SAM3ECMABridge
from .prototype_prompt import DensePrototypeProposer, MultiScalePrototype
from .visual_prompt import MaterialPromptTranslator, VisualPrompt
from .structure_prompt import StructureProposal, deduplicate_proposals, generate_structure_proposals
from .mask_consensus import consensus_masks
from .semantic_adapter import MaterialsSemanticAdapter
from .terminology import (
    ConceptPrompts,
    binary_metrics,
    load_concepts,
    paired_gap_summary,
    visual_quality_summary,
)

__all__ = [
    "ECMA",
    "SAM3ECMABridge",
    "masked_mean_pool",
    "MultiScalePrototype",
    "DensePrototypeProposer",
    "MaterialPromptTranslator",
    "VisualPrompt",
    "StructureProposal",
    "generate_structure_proposals",
    "deduplicate_proposals",
    "consensus_masks",
    "MaterialsSemanticAdapter",
    "ConceptPrompts",
    "binary_metrics",
    "load_concepts",
    "paired_gap_summary",
    "visual_quality_summary",
]
