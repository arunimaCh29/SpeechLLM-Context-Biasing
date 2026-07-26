"""
PersonaHub integration using CAMEL-AI's built-in PersonaHub class.
Uses PersonaHub.deduplicate() and its internal similarity logic.
All seed roles and descriptive prompts come from config.yaml.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from camel.personas import PersonaHub

from speech_data_gen.config.config_loader import Config
from speech_data_gen.logger import get_logger
from speech_data_gen.schema.schemas import PersonaInfo

logger = get_logger(__name__, "persona_hub.log")


class Persona:
    """Lightweight persona representation."""

    def __init__(self, name: str, description: str, role: str, seed_role: str = ""):
        self.name = name
        self.description = description
        self.role = role
        self.seed_role = seed_role

    def to_dict(self) -> Dict[str, str]:
        return {
            "name": self.name,
            "description": self.description,
            "role": self.role,
            "seed_role": self.seed_role,
        }

    def to_schema(self) -> PersonaInfo:
        return PersonaInfo(**self.to_dict())

    @classmethod
    def from_dict(cls, d: Dict[str, str]) -> "Persona":
        return cls(**d)

    def __repr__(self) -> str:
        return f"Persona(name={self.name!r}, role={self.role!r})"


def _build_persona_from_camel(camel_persona: Any, seed_role: str) -> Persona:
    """Convert a CAMEL PersonaHub persona object into our Persona."""
    name = getattr(camel_persona, "name", None) or str(camel_persona)
    description = getattr(camel_persona, "description", "")
    role = getattr(camel_persona, "role", seed_role)
    return Persona(
        name=name,
        description=description if description else f"A professional {seed_role}.",
        role=role if role else seed_role,
        seed_role=seed_role,
    )


def generate_personas_via_camel(model: Any, config: Config) -> List[Persona]:
    """
    Use CAMEL-AI PersonaHub to create + expand personas, then deduplicate
    using PersonaHub's built-in deduplicate() method.

    All seed roles and their descriptive persona_hub_prompts come from config.yaml.
    """
    seed_roles_cfg: List[Dict[str, str]] = config.personas_cfg["seed_roles"]
    expansion_enabled: bool = config.personas_cfg.get("expansion_enabled", True)
    threshold: float = config.personas_cfg.get("similarity_threshold", 0.85)
    max_per_seed: int = config.personas_cfg.get("max_personas_per_seed", 3)

    personas: List[Persona] = []

    try:
        hub = PersonaHub(model=model)

        for role_cfg in seed_roles_cfg:
            role_name = role_cfg["role"]
            role_description = role_cfg["description"]
            hub_prompt = role_cfg["persona_hub_prompt"]

            logger.info("Creating base persona for seed role: %s", role_name)

            base = hub.text_to_persona(
                text=hub_prompt,
                action="write",
            )
            base_persona = _build_persona_from_camel(base, role_name)
            # Override description with the rich one from config
            base_persona.description = role_description.strip()
            personas.append(base_persona)

            if expansion_enabled:
                logger.info(
                    "Expanding persona '%s' via persona_to_persona …", role_name
                )
                try:
                    expanded = hub.persona_to_persona(base)
                    count = 0
                    for key, p in expanded.items():
                        if count >= max_per_seed:
                            break
                        expanded_persona = _build_persona_from_camel(p, role_name)
                        personas.append(expanded_persona)
                        count += 1
                    logger.info(
                        "Expanded '%s' → %d additional personas", role_name, count
                    )
                except Exception as exc:
                    logger.warning(
                        "Expansion failed for '%s': %s — continuing", role_name, exc
                    )

        # ── Use PersonaHub's built-in deduplicate ──
        logger.info(
            "Deduplicating %d personas with PersonaHub.deduplicate(threshold=%.2f) …",
            len(personas),
            threshold,
        )
        try:
            hub.deduplicate(similarity_threshold=threshold)

            deduped_personas = []
            for key, camel_p in hub.personas.items():
                deduped_personas.append(_build_persona_from_camel(camel_p, ""))

            if deduped_personas:
                personas = deduped_personas
                logger.info("After PersonaHub.deduplicate: %d personas", len(personas))
            else:
                logger.warning(
                    "PersonaHub.deduplicate returned empty — keeping originals"
                )

        except Exception as exc:
            logger.warning(
                "PersonaHub.deduplicate failed (%s) ",
                exc,
            )

    except ImportError:
        logger.error("camel.personas.PersonaHub not available.")

    logger.info("Total personas generated: %d", len(personas))
    return personas


def save_personas_cache(personas: List[Persona], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump([p.to_dict() for p in personas], fh, indent=2, ensure_ascii=False)
    logger.info("Personas cached to %s", path)


def load_personas_cache(path: str) -> Optional[List[Persona]]:
    p = Path(path)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    personas = [Persona.from_dict(d) for d in data]
    logger.info("Loaded %d personas from cache %s", len(personas), path)
    return personas


def get_or_create_personas(model: Any, config: Config) -> List[Persona]:
    cache_path = config.paths.get("persona_cache", "data/cache/personas.json")
    if config.pipeline.get("enable_caching", True):
        cached = load_personas_cache(cache_path)
        if cached:
            return cached
    personas = generate_personas_via_camel(model, config)
    if config.pipeline.get("enable_caching", True):
        save_personas_cache(personas, cache_path)
    return personas
