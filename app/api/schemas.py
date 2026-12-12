from pydantic import BaseModel, Field, model_validator

MAX_DRUGS = 12
DISCLAIMER = ("Educational use only. Not medical advice. 'No interaction recorded' means the "
              "pair is absent from the database, not that the combination is safe.")


class CheckRequest(BaseModel):
    drugs: list[str] | None = Field(default=None, description="Explicit drug names (preferred)")
    question: str | None = Field(default=None, description="Free text; drug names are extracted")
    include_context: bool = True
    context_per_pair: int = Field(default=3, ge=1, le=6)

    @model_validator(mode="after")
    def _need_input(self):
        drugs = [d.strip() for d in (self.drugs or []) if d and d.strip()]
        self.drugs = drugs or None
        if not self.drugs and not (self.question and self.question.strip()):
            raise ValueError("Provide 'drugs' or 'question'.")
        if self.drugs and len(self.drugs) > MAX_DRUGS:
            raise ValueError(f"At most {MAX_DRUGS} drugs per request.")
        return self


class DrugOut(BaseModel):
    id: int
    name: str
    matched_text: str
    method: str  # exact | fuzzy


class UnresolvedOut(BaseModel):
    input: str
    reason: str  # not_found | ambiguous | unrecognized
    suggestions: list[str] = []


class RecordOut(BaseModel):
    source: str
    severity: str | None
    description: str | None = None
    management: str | None = None


class ChunkOut(BaseModel):
    id: str
    drug: str
    section: str
    source: str
    score: float
    match_type: str | None = None  # name | class (None for per-drug context)
    text: str


class Citation(BaseModel):
    passage_id: str
    chunk_id: str
    drug: str
    section: str
    quote: str
    supports: str = "explanation"   # explanation | mechanism | management


class PairExplanation(BaseModel):
    # verified | unverified | not_addressed | no_evidence | unavailable
    status: str
    explanation: str | None = None
    mechanism: str | None = None
    management_notes: str | None = None
    citations: list[Citation] = []
    notes: list[str] = []


class PairOut(BaseModel):
    drug_a: str
    drug_b: str
    status: str  # recorded | not_recorded
    severity: str | None
    records: list[RecordOut]
    context: list[ChunkOut] = []
    highlight: list[str] = []          # words to highlight in this pair's label passages
    explanation: PairExplanation | None = None


class CheckResponse(BaseModel):
    drugs: list[DrugOut]
    unresolved: list[UnresolvedOut]
    pairs: list[PairOut]
    drug_context: dict[str, list[ChunkOut]] = {}
    overall_severity: str  # major|moderate|minor|unknown|none_recorded
    context_available: bool
    notes: list[str] = []
    summary: str | None = None
    llm_available: bool = False
    disclaimer: str = DISCLAIMER
