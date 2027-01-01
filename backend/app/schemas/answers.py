from pydantic import BaseModel, ConfigDict, Field, StrictBool


class GeneratedCitation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    evidence_id: str = Field(
        min_length=1,
        description="Identifier of a supplied evidence item supporting the answer.",
    )
    supporting_text: str = Field(
        min_length=1,
        description="Text from supplied evidence that supports the answer.",
    )


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    answer: str = Field(
        min_length=1,
        description="Answer supported by the supplied evidence, or an abstention.",
    )
    insufficient_evidence: StrictBool = Field(
        description="Whether supplied evidence is insufficient to answer the question.",
    )
    citations: list[GeneratedCitation] = Field(
        description="Unverified references to supplied evidence supporting the answer.",
    )
