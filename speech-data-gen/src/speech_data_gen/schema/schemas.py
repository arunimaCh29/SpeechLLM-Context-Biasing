"""
Pydantic models for every structured input/output in the pipeline.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, List, Optional

from pydantic import BaseModel, Field

# ============================================================
# Entity Retrieval Schemas (for SpeechLLM Biasing)
# ============================================================


class RetrievalMethod(str, Enum):
    """Available retrieval methods for entity biasing."""

    EMBEDDING = "embedding"  # Approach A: Phonetic Embedding Similarity
    PHONEME = "phoneme"  # Approach D: Hybrid Phoneme Sequence Matching
    COMBINED = "combined"  # Combined Approach A + D


class TextSample(BaseModel):
    """Structured text sample using Camel AI"""

    language_1: str = Field(..., description="Main language code")
    language_2: str = Field(..., description="Entity language code")
    text: str = Field(..., description="Generated text")
    named_entity: str = Field(..., description="Named entity")
    entity_category: str = Field(..., description="Entity category")


class RetrievedEntity(BaseModel):
    """A single retrieved entity with similarity score for SpeechLLM biasing."""

    name: str = Field(..., description="Entity name text")
    phonemes: str = Field(..., description="Phoneme representation of the entity")
    entity_type: str = Field(..., description="Entity type (PERSON, ORG, LOC, etc.)")
    similarity_score: float = Field(
        ..., description="Similarity score from retrieval method"
    )
    # Optional detailed scores for combined approach
    embedding_score: Optional[float] = Field(
        default=None, description="Score from embedding approach"
    )
    phoneme_score: Optional[float] = Field(
        default=None, description="Score from phoneme matching approach"
    )


class RetrievalResult(BaseModel):
    """Complete result from entity retrieval."""

    audio_path: str = Field(..., description="Path to input audio file")
    retrieved_entities: List[RetrievedEntity] = Field(
        default_factory=list,
        description="List of retrieved entities with scores",
    )
    num_entities_retrieved: int = Field(
        default=0,
        description="Number of entities retrieved",
    )
    method_used: RetrievalMethod = Field(
        ...,
        description="Retrieval method that was used",
    )
    processing_time_ms: Optional[float] = Field(
        default=None,
        description="Total processing time in milliseconds",
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message if retrieval failed",
    )


# ============================================================
# Original Entity and Dataset Schemas
# ============================================================


class EntityType(str, Enum):
    GENE = "GENE"
    DISEASE = "DISEASE"
    LOC = "LOC"
    ORG = "ORG"
    PERSON = "PERSON"
    # MSNER coarse NER categories (per the paper's fine->coarse grouping)
    WHEN = "WHEN"
    QUANT = "QUANT"
    PLACE = "PLACE"
    NORP = "NORP"
    LAW = "LAW"


class TargetLanguage(str, Enum):
    DE = "de"
    IT = "it"
    FR = "fr"
    ES = "es"


class CleanedEntity(BaseModel):
    """A cleaned, validated entity ready for generation."""

    entity: str = Field(..., description="Cleaned English entity text")
    entity_type: EntityType
    corpus: str = Field(default="", description="Source corpus identifier")
    original_entity: str = Field(default="", description="Original raw entity text")


class GeneratedSentence(BaseModel):
    """Structured output from the Generator agent."""

    sentence: str = Field(
        ...,
        description=(
            "Few sentences in the target language that naturally "
            "contains the English entity exactly as given."
        ),
    )
    entity_used: str = Field(
        ...,
        description="The exact entity string as it appears in the sentence.",
    )
    target_language: str = Field(
        ...,
        description="ISO 639-1 code of the language the sentence is written in.",
    )
    persona_voice: str = Field(
        ...,
        description="Brief description of the persona perspective used.",
    )
    generation_reasoning: str = Field(
        ...,
        description=(
            "Step-by-step reasoning for how the sentence was constructed, "
            "why this context was chosen, and how the entity fits."
        ),
    )


class GrammarAnalysis(BaseModel):
    """Detailed grammar evaluation."""

    is_correct: bool = Field(
        ..., description="Whether the sentence is grammatically correct"
    )
    errors_found: List[str] = Field(
        default_factory=list,
        description="List of specific grammar errors found",
    )
    corrections: List[str] = Field(
        default_factory=list,
        description="Suggested corrections for each error",
    )


class EntityAnalysis(BaseModel):
    """Evaluation of how the entity is used in the sentence."""

    entity_is_english: bool = Field(
        ..., description="Whether the entity itself is in English"
    )
    entity_present_in_text: bool = Field(
        ..., description="Whether the entity appears in the sentence"
    )
    entity_preserved_exactly: bool = Field(
        ...,
        description=(
            "Whether the entity is used exactly as given "
            "(not translated or modified)"
        ),
    )
    entity_context_appropriate: bool = Field(
        ...,
        description=(
            "Whether the surrounding context is appropriate for the entity type"
        ),
    )


class SentenceAnalysis(BaseModel):
    """Overall sentence quality analysis."""

    fluency_score: int = Field(..., ge=1, le=10, description="Fluency score 1-10")
    naturalness_score: int = Field(
        ..., ge=1, le=10, description="How natural the sentence sounds 1-10"
    )
    complexity_score: int = Field(
        ..., ge=1, le=10, description="Linguistic complexity 1-10"
    )
    word_count: int = Field(..., description="Number of words in the sentence")


class JudgeEvaluation(BaseModel):
    """Complete structured output from the Critic/Judge agent."""

    chain_of_thought: str = Field(
        ...,
        description="Detailed step-by-step reasoning for the evaluation",
    )
    grammar_analysis: GrammarAnalysis
    entity_analysis: EntityAnalysis
    sentence_analysis: SentenceAnalysis
    relevance_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="How relevant the sentence is to the entity and its type",
    )
    relevance_notes: str = Field(..., description="Explanation of the relevance score")
    improvement_suggestions: str = Field(
        ...,
        description="Specific actionable suggestions for improving the sentence",
    )
    overall_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="Overall quality score combining all factors",
    )


class RefinedSentence(BaseModel):
    """Structured output from the Refiner agent."""

    original_sentence: str = Field(..., description="The sentence before refinement")
    refined_sentence: str = Field(
        ..., description="The improved sentence after applying critic feedback"
    )
    changes_made: List[str] = Field(
        default_factory=list,
        description="List of specific changes applied",
    )
    refinement_reasoning: str = Field(
        ...,
        description="Explanation of why each change was made",
    )


class PhonemeData(BaseModel):
    """Phoneme / IPA transcription for an entity."""

    ipa: str = Field(default="", description="IPA transcription")
    backend: str = Field(default="espeak", description="Phonemizer backend used")
    language: str = Field(
        default="en-us", description="Language code for phonemization"
    )
    original: str = Field(default="", description="Original entity text")


class PersonaInfo(BaseModel):
    """Serialisable persona information."""

    name: str
    description: str
    role: str
    seed_role: str = ""


class PersonaSelection(BaseModel):
    """Output from LLM when selecting the best persona for an entity."""

    selected_persona_name: str = Field(
        ...,
        description=(
            "Name of the selected persona that is most appropriate "
            "for this entity type"
        ),
    )
    selection_reasoning: str = Field(
        ...,
        description=(
            "Explanation of why this persona is appropriate for the entity type"
        ),
    )


class ConversationStep(BaseModel):
    """One step in the multi-agent conversation."""

    iteration: int
    step: str = Field(..., description="One of: generation, critique, refinement")
    prompt: str
    CoT: str
    raw_response: Any  # Can be BaseMessage object or dict
    parsed_response: Optional[dict] = Field(
        default=None,
        description="Structured parsed version of the response",
    )


class IntermediateResults(BaseModel):
    """All intermediate data for a single sample."""

    total_attempts: int
    final_score: int
    conversation_history: List[ConversationStep] = Field(default_factory=list)


class SampleMetadata(BaseModel):
    """
    Complete metadata for one generated sample.
    This is what gets written to the final JSONL dataset.
    """

    sample_id: str = Field(
        ..., description="Unique sample identifier, e.g. de_en_PERSON_0001"
    )
    text: str = Field(..., description="Generated sentence in target language")
    named_entity: str = Field(..., description="The English entity (lowercased)")
    entity_category: EntityType
    language_1: str = Field(..., description="Target language ISO code")
    language_2: str = Field(default="en", description="Entity language (always en)")
    full_text_audio_path: str = Field(
        default="", description="Path to full sentence audio WAV"
    )
    named_entity_audio_path: str = Field(
        default="", description="Path to entity-only audio WAV"
    )
    source_file: str = Field(default="")

    # Structured sub-objects
    phoneme: PhonemeData = Field(default_factory=PhonemeData)
    persona: PersonaInfo = Field(
        default_factory=lambda: PersonaInfo(name="", description="", role="")
    )
    judge_evaluation: Optional[JudgeEvaluation] = None

    # Generation details
    generation_output: Optional[GeneratedSentence] = None
    refinement_output: Optional[RefinedSentence] = None

    # Full intermediate chain
    intermediate: IntermediateResults = Field(
        default_factory=lambda: IntermediateResults(total_attempts=0, final_score=0)
    )


class NEWERResult(BaseModel):
    """Named Entity WER result with word and character level metrics."""

    # Word-level
    word_wer: float = 1.0
    word_ins: int = 0
    word_del: int = 0
    word_sub: int = 0
    word_hits: int = 0
    ref_words: int = 0

    # Character-level
    char_er: float = 1.0
    char_ins: int = 0
    char_del: int = 0
    char_sub: int = 0
    ref_chars: int = 0

    # Match info
    exact_match: bool = False
    matched_span: str = ""


class EvaluationResult(BaseModel):
    """WER evaluation result for a single sample."""

    sample_id: str
    ground_truth: str
    predicted: str
    entity_category: str = ""
    entity_lang_code: str = ""
    wer: float = 1.0
    wer_measure: dict = Field(default_factory=dict)
    language_code: str = "en"
    predicted_op: Optional[AudioTranscription] = None
    audio_path: Optional[str] = None
    audio_duration_ms: Optional[float] = None
    phoneme: PhonemeData = Field(default_factory=PhonemeData)
    persona: PersonaInfo = Field(
        default_factory=lambda: PersonaInfo(name="", description="", role="")
    )
    source_file: str = ""
    named_entity: Optional[str] = None
    ne_wer: Optional[NEWERResult] = None
    error: Optional[str] = None


class AudioTranscription(BaseModel):
    """Structured transcription result"""

    text: str = Field(description="The transcribed text")
    language: str = Field(description="Detected language code (e.g., 'en', 'de')")
