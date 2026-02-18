import argparse
import json
import logging
import re
import warnings
from pathlib import Path
from typing import Any

from tqdm import tqdm
from transformers import TextGenerationPipeline, pipeline
from transformers.utils import logging as hf_logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger: logging.Logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
hf_logging.set_verbosity_error()
warnings.filterwarnings(
    "ignore",
    message=r".*max_new_tokens.*max_length.*",
)


PROMPT_TEMPLATE = """{{
    "task": "Generate exactly {num_examples} different sentences in German, each containing the provided English entity: {entity}",
    "requirements": [
        "Generate exactly {num_examples} unique sentences",
        "Each sentence should be in German (de)",
        "Each sentence must use this English entity: {entity}",
        "Each sentence should be contextually appropriate and natural",
        "Each sentence should use the entity in a different context",
        "The category of the entity should be one of: Person, Location, Organization, or Other",
        "Normalize the capitalization of the entity in the output sentences"
    ],
    "output_format": {{
        "description": "Output {num_examples} JSON objects, one per line (JSONL format)",
        "example_object": {{
            "sentence": "Mein Freund Maria arbeitet als Ärztin in Houston.",
            "category": "Location",
            "named_entity": "Houston",
            "language_1": "German",
            "language_2": "English"
        }}
    }},
    "instruction": "Output exactly {num_examples} valid JSON objects, one per line, inside a ```jsonl code block. Each line must be a complete, valid JSON object. Do not output anything else inside the code block."
}}"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate German sentences containing English entities using an LLM.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="Path to the input txt file containing entities (one per line).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("dataset.jsonl"),
        help="Path to the output JSONL file.",
    )
    parser.add_argument(
        "-n",
        "--num-examples",
        type=int,
        default=1,
        help="Number of examples to generate per entity.",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default="openai/gpt-oss-20b",
        help="HuggingFace model ID to use for generation.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Maximum number of tokens to generate.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum retries for invalid JSON responses.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging to see raw LLM responses.",
    )
    return parser.parse_args()


def load_entities(filepath: Path) -> list[str]:
    """Load entities from a text file, one per line."""
    if not filepath.exists():
        raise FileNotFoundError(f"Entity file not found: {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        entities: list[str] = [line.strip() for line in f if line.strip()]

    logger.info(f"Loaded {len(entities)} entities from {filepath}")
    return entities


def load_pipeline(model_id: str) -> TextGenerationPipeline:
    """Load the text generation pipeline."""
    logger.info(f"Loading model: {model_id}")
    return pipeline(
        "text-generation",
        model=model_id,
        torch_dtype="auto",
        device_map="auto",
    )


def extract_jsonl_content(response: str) -> str | None:
    """Extract JSONL content from the LLM response. Returns None if not found."""
    # Try ```jsonl first
    pattern = r"```jsonl\s*(.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL)

    if matches:
        return matches[-1].strip()

    # Fallback: try ```json
    pattern = r"```json\s*(.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL)

    if matches:
        return matches[-1].strip()

    # Fallback: try any code block
    pattern = r"```\s*(.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL)

    if matches:
        return matches[-1].strip()

    return None


def parse_jsonl_lines(content: str) -> list[dict[str, Any]]:
    """Parse JSONL content into a list of dictionaries."""
    parsed_objects: list[dict[str, Any]] = []
    lines = content.strip().split("\n")

    for i, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue

        # Skip lines that don't look like JSON
        if not line.startswith("{"):
            continue

        try:
            obj = json.loads(line)
            parsed_objects.append(obj)
        except json.JSONDecodeError as e:
            logger.debug(f"Invalid JSON on line {i}: {e} - Content: {line[:100]}...")

    return parsed_objects


def generate_batch_response(
    pipe: TextGenerationPipeline,
    entity: str,
    num_examples: int,
    max_new_tokens: int,
    debug: bool = False,
) -> str:
    """Generate a batch response from the LLM containing multiple examples."""
    prompt: str = PROMPT_TEMPLATE.format(entity=entity, num_examples=num_examples)

    if debug:
        logger.debug(f"Prompt for '{entity}':\n{prompt}")

    messages = [{"role": "user", "content": prompt}]

    try:
        outputs = pipe(messages, max_new_tokens=max_new_tokens)
    except Exception as e:
        logger.error(f"Pipeline error for '{entity}': {e}")
        return ""

    # Handle different output formats
    generated = outputs[0]["generated_text"]

    # Check if it's a list of messages (chat format)
    if isinstance(generated, list):
        # Get the last assistant message
        for msg in reversed(generated):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                content = msg.get("content", "")
                if debug:
                    logger.debug(f"Raw response for '{entity}':\n{content}")
                return str(content)
        # Fallback: get last message content
        if generated and isinstance(generated[-1], dict):
            content = generated[-1].get("content", "")
            if debug:
                logger.debug(f"Raw response for '{entity}':\n{content}")
            return str(content)
    elif isinstance(generated, dict):
        content = generated.get("content", "")
        if debug:
            logger.debug(f"Raw response for '{entity}':\n{content}")
        return str(content)
    elif isinstance(generated, str):
        if debug:
            logger.debug(f"Raw response for '{entity}':\n{generated}")
        return generated

    logger.warning(f"Unexpected output format for '{entity}': {type(generated)}")
    if debug:
        logger.debug(f"Full output: {outputs}")
    return ""


def generate_examples_batch(
    pipe: TextGenerationPipeline,
    entity: str,
    num_examples: int,
    max_new_tokens: int,
    max_retries: int,
    debug: bool = False,
) -> list[dict[str, Any]]:
    """Generate multiple examples in a single LLM call with retry logic."""
    all_records: list[dict[str, Any]] = []

    for attempt in range(1, max_retries + 1):
        remaining_examples = num_examples - len(all_records)

        if remaining_examples <= 0:
            break

        logger.debug(
            f"Attempt {attempt}/{max_retries} for '{entity}', "
            f"requesting {remaining_examples} examples"
        )

        response = generate_batch_response(
            pipe, entity, remaining_examples, max_new_tokens, debug
        )

        if not response:
            logger.warning(
                f"Empty response for '{entity}', attempt {attempt}/{max_retries}"
            )
            continue

        jsonl_content = extract_jsonl_content(response)

        if jsonl_content is None:
            logger.warning(
                f"No JSONL/JSON block found for '{entity}', "
                f"attempt {attempt}/{max_retries}"
            )
            if debug:
                logger.debug(f"Response was:\n{response[:500]}...")
            continue

        if debug:
            logger.debug(f"Extracted JSONL content:\n{jsonl_content}")

        parsed_objects = parse_jsonl_lines(jsonl_content)

        if not parsed_objects:
            logger.warning(
                f"No valid JSON objects parsed for '{entity}', "
                f"attempt {attempt}/{max_retries}"
            )
            continue

        logger.debug(f"Parsed {len(parsed_objects)} objects for '{entity}'")

        # Add successfully parsed objects as records
        for obj in parsed_objects:
            if len(all_records) >= num_examples:
                break

            record = {
                "entity": entity,
                "example_num": len(all_records) + 1,
                "output": obj,
            }
            all_records.append(record)

        if len(all_records) >= num_examples:
            break

        logger.info(
            f"Got {len(parsed_objects)} examples for '{entity}', "
            f"need {num_examples - len(all_records)} more, retrying..."
        )

    if len(all_records) < num_examples:
        logger.error(
            f"Failed to generate all examples for '{entity}': "
            f"got {len(all_records)}/{num_examples} after {max_retries} attempts"
        )

    return all_records


def write_batch(output_file, records: list[dict[str, Any]]) -> None:
    """Write a batch of records to the output file."""
    for record in records:
        output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()

    if args.debug:
        logger.setLevel(logging.DEBUG)

    entities = load_entities(args.input)
    pipe = load_pipeline(args.model)

    total_expected = len(entities) * args.num_examples
    total_generated = 0
    total_failed = 0

    logger.info(
        f"Starting generation: {len(entities)} entities x {args.num_examples} examples = "
        f"{total_expected} total"
    )

    with open(args.output, "w", encoding="utf-8") as output_file:
        with tqdm(total=len(entities), desc="Processing entities") as pbar:
            for entity in entities:
                logger.debug(f"Processing entity: '{entity}'")

                # Generate all examples for this entity in one batch call
                entity_records = generate_examples_batch(
                    pipe=pipe,
                    entity=entity,
                    num_examples=args.num_examples,
                    max_new_tokens=args.max_tokens,
                    max_retries=args.max_retries,
                    debug=args.debug,
                )

                # Batch write for this entity
                if entity_records:
                    write_batch(output_file, entity_records)
                    output_file.flush()
                    total_generated += len(entity_records)

                failed_count = args.num_examples - len(entity_records)
                total_failed += failed_count

                if failed_count > 0:
                    logger.warning(
                        f"Entity '{entity}': {len(entity_records)}/{args.num_examples} "
                        f"examples generated successfully"
                    )

                pbar.update(1)
                pbar.set_postfix(
                    generated=total_generated,
                    failed=total_failed,
                )

    logger.info(
        f"Complete! Generated: {total_generated}, Failed: {total_failed}, "
        f"Total expected: {total_expected}, Output: {args.output}"
    )


if __name__ == "__main__":
    main()