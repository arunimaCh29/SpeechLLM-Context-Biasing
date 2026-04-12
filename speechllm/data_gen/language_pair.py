from pydantic import BaseModel, Field


class LanguagePair(BaseModel):
    """Language pair configuration"""

    main_lang: str = Field(..., description="Main language code")
    entity_lang: str = Field(..., description="Entity language code")
    main_lang_name: str = Field(..., description="Main language name")
    entity_lang_name: str = Field(..., description="Entity language name")
