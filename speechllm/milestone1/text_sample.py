from pydantic import BaseModel, Field


class TextSample(BaseModel):
    """Structured text sample using Camel AI"""

    language_1: str = Field(..., description="Main language code")
    language_2: str = Field(..., description="Entity language code")
    text: str = Field(..., description="Generated text")
    named_entity: str = Field(..., description="Named entity")
    entity_category: str = Field(..., description="Entity category")
