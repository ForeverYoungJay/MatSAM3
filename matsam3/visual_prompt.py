"""Materials terminology to SAM3-friendly visual prompt translation.

The deterministic templates are a local fallback and evaluation baseline.  A
materials LLM can implement the same interface later without changing SAM3
inference code.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class VisualPrompt:
    material_concept: str
    visual_prompt: str
    negative_prompt: str = ""
    modality: str = "unknown"
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class MaterialPromptTranslator:
    """Translate common materials concepts into visual descriptions."""

    TEMPLATES = {
        "martensite": ("thin needle-like bright elongated plates embedded in a darker matrix", "large compact grains"),
        "martensite-austenite": ("bright elongated island-like regions embedded in a darker steel matrix", "uniform smooth background"),
        "ferrite": ("large relatively smooth polygonal light-gray grains separated by dark boundaries", "thin needle-like plates"),
        "austenite": ("large smooth light-gray polygonal regions separated by dark grain boundaries", "thin needle-like plates"),
        "bainite": ("feathery or sheaf-like bundles of fine bright elongated laths", "large round particles"),
        "carbide": ("small bright angular or elongated particles, often decorating grain boundaries", "uniform matrix regions"),
        "precipitate": ("small bright isolated particles distributed inside a darker matrix", "large continuous regions"),
        "particle": ("small bright circular or irregular isolated particles", "long continuous bands"),
        "grain boundary": ("thin dark connected lines separating neighboring grains", "isolated bright particles"),
        "crack": ("thin dark elongated discontinuous gaps crossing the microstructure", "compact closed particles"),
    }

    VARIANTS = {
        "martensite": [
            "thin needle-like bright elongated plates embedded in a darker matrix",
            "bright acicular laths and slender plates distributed through the steel matrix",
            "high-contrast narrow elongated streaks with needle-like morphology",
        ],
        "austenite": [
            "large smooth light-gray polygonal regions separated by dark grain boundaries",
            "broad equiaxed bright grains with thin dark boundaries",
            "continuous bright matrix grains with polygonal morphology",
        ],
    }

    def translate(self, concept: str, modality: str = "unknown", confidence: float = 0.0,
                  variant: int = 0) -> VisualPrompt:
        key = concept.strip().lower()
        visual, negative = self.TEMPLATES.get(
            key,
            (f"regions visually corresponding to {concept}, described by local morphology and contrast", "uniform background"),
        )
        variants = self.VARIANTS.get(key)
        if variants:
            visual = variants[int(variant) % len(variants)]
        return VisualPrompt(key, visual, negative, modality, confidence)


__all__ = ["VisualPrompt", "MaterialPromptTranslator"]
