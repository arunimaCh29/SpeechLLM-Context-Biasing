"""
Distributed execution layer using Ray.
WorkerActor keeps vLLM-backed CAMEL models loaded across tasks.
"""


from typing import Any, Dict, List, Optional

from tqdm import tqdm
import ray

from speech_data_gen.config.config_loader import Config
from speech_data_gen.data_gen.persona_hub_loader import Persona
from speech_data_gen.data_gen.model_factory import create_models
from speech_data_gen.data_gen.worker import process_single_sample
from speech_data_gen.data_gen.audio_generator import AudioGenerator
from speech_data_gen.logger import get_logger

import random

logger = get_logger(__name__, "distributed.log")


def init_ray(config: Config) -> bool:

    ray_cfg = config.ray_cfg
    if not ray_cfg.get("enabled", True):
        logger.info("Ray disabled — running single-process.")
        return False
    ray.init(ignore_reinit_error=True, num_cpus=ray_cfg.get("num_cpus", 4))
    logger.info("Ray initialised — resources: %s", ray.cluster_resources())
    return True


def _create_worker_actor_class():

    @ray.remote
    class WorkerActor:
        def __init__(self, config_dict: dict):


            self.config = Config(config_dict)
            self.generator_model, self.judge_model = create_models(self.config)
            self.audio_gen = AudioGenerator(
                config=config_dict,
                output_dir=config_dict.get("paths", {}).get("audio_dir"),
            )
            logger.info("WorkerActor initialised.")

        def process(
            self,
            entity: str,
            entity_type: str,
            persona_dict: dict,
            target_language: str,
            sample_counter: int,
            source_file: str,
        ) -> Optional[Dict[str, Any]]:


            persona = Persona.from_dict(persona_dict)
            return process_single_sample(
                entity=entity,
                entity_type=entity_type,
                persona=persona,
                target_language=target_language,
                config=self.config,
                generator_model=self.generator_model,
                judge_model=self.judge_model,
                audio_gen=self.audio_gen,
                sample_counter=sample_counter,
                source_file=source_file,
            )

    return WorkerActor


def run_distributed_pipeline(
    entities: List[Dict[str, Any]],
    personas: List[Persona],
    config: Config,
    batch_size :int = 4
) -> List[Dict[str, Any]]:


    ray_cfg = config.ray_cfg
    num_workers = ray_cfg.get("num_workers", 4)
    max_concurrent = ray_cfg.get("max_concurrent_tasks", 20)
    target_languages = config.languages['targets']

    # Get entity_type to seed_role mapping from config
    entity_type_mapping = config.personas_cfg.get("entity_type_mapping", {})
    
    # Group personas by their seed_role for quick lookup
    personas_by_seed_role: Dict[str, List[Persona]] = {}
    for p in personas:
        seed_role = p.seed_role if p.seed_role else p.role
        if seed_role not in personas_by_seed_role:
            personas_by_seed_role[seed_role] = []
        personas_by_seed_role[seed_role].append(p)
    
    logger.info("Personas grouped by seed_role: %s", list(personas_by_seed_role.keys()))

    WorkerActor = _create_worker_actor_class()
    actors = [WorkerActor.remote(config.raw) for _ in range(num_workers)]
    logger.info("Created %d WorkerActors", num_workers)

    tasks_spec = []
    counter = 0
    for item in entities:
        entity = item["entity"]
        entity_type = item["entity_type"]
        
        # Get the seed_role for this entity type
        seed_role = entity_type_mapping.get(entity_type, "travel vlogger")  # default
        
        # Get personas with matching seed_role
        matching_personas = personas_by_seed_role.get(seed_role, personas)
        
        # Select one random persona from the matching ones
       
        persona = random.choice(matching_personas)
        
        logger.debug(
            "Entity '%s' (type: %s) -> persona '%s' (seed_role: %s)",
            entity, entity_type, persona.name, seed_role
        )
        
        for lang in target_languages:
            counter += 1
            # Use a single file per language
            source_file = f"{lang}_en_dataset.jsonl"
            tasks_spec.append((
                    item["entity"], item["entity_type"],
                    persona.to_dict(), lang, counter, source_file,
                ))

    logger.info("Total tasks: %d", len(tasks_spec))

    results = []
    pending = []
    actor_idx = 0

    # Process tasks in batches
    for i in range(0, len(tasks_spec), batch_size):
        batch = tasks_spec[i:i + batch_size]
        
        # Submit all tasks in this batch
        for spec in batch:
            actor = actors[actor_idx % num_workers]
            ref = actor.process.remote(*spec)
            pending.append(ref)
            actor_idx += 1
        
        # Wait for batch to complete
        if len(pending) >= max_concurrent or i + batch_size >= len(tasks_spec):
            done, pending = ray.wait(pending, num_returns=len(pending), timeout=30.0)
            for r in ray.get(done):
                if r is not None:
                    results.append(r)

    for r in tqdm(ray.get(pending), desc="Collecting results"):
        if r is not None:
            results.append(r)

    logger.info("Distributed pipeline complete — %d results.", len(results))
    return results


def run_sequential_pipeline(
    entities: List[Dict[str, Any]],
    personas: List[Persona],
    config: Config,
) -> List[Dict[str, Any]]:

    generator_model, judge_model = create_models(config)
    audio_gen = AudioGenerator(
        config=config.raw,
        output_dir=config.paths.get("audio_dir"),
    )
    target_languages =config.languages['targets']

    results = []
    counter = 0
    total = len(entities) * len(personas) * len(target_languages)

    with tqdm(total=total, desc="Sequential processing") as pbar:
        for item in entities:
            for persona in personas:
                for lang in target_languages:
                    counter += 1
                    source_file = f"{lang}_en_english_entities_{len(entities)}.jsonl"
                    try:
                        result = process_single_sample(
                            entity=item["entity"],
                            entity_type=item["entity_type"],
                            persona=persona,
                            target_language=lang,
                            config=config,
                            generator_model=generator_model,
                            judge_model=judge_model,
                            audio_gen=audio_gen,
                            sample_counter=counter,
                            source_file=source_file,
                        )
                        if result:
                            results.append(result)
                    except Exception as exc:
                        logger.error("Failed: %s/%s: %s", item["entity"], lang, exc)
                    pbar.update(1)

    logger.info("Sequential pipeline complete — %d results.", len(results))
    return results