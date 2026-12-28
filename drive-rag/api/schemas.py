"""The shape of every request and answer. FastAPI checks them and shows them at /docs."""
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing_extensions import Annotated, Literal

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=1000)]


class Filters(BaseModel):
    """Only search in some documents. All given filters must fit."""
    model_config = ConfigDict(extra="forbid")  # a misspelled filter is an error, not ignored
    file_name: Optional[str] = Field(None, description="Part of the file name, for example 'policy'")
    file_type: Optional[Literal["pdf", "doc", "text"]] = None
    doc_id: Optional[str] = None
    modified_after: Optional[datetime] = None
    modified_before: Optional[datetime] = None


class AskRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "query": "What is our refund policy?", "filters": {"file_name": "refund"}}})
    query: Query
    filters: Filters = Filters()
    top_k: Optional[int] = Field(None, ge=1, le=20)
    use_cache: bool = True


class Citation(BaseModel):
    number: int
    doc_id: str
    file_name: str
    source: str
    page: Optional[int] = None
    section: Optional[str] = None
    link: Optional[str] = None
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: List[str]
    citations: List[Citation]
    cached: bool


class Failure(BaseModel):
    file_name: str
    error: str


class SyncJob(BaseModel):
    job_id: str
    status: Literal["running", "done", "failed"]
    started_at: str
    seconds: float
    found: int
    to_process: int
    processed: int
    added: List[str]
    updated: List[str]
    renamed: List[str]
    deleted: List[str]
    unchanged: int
    skipped: int
    failed: List[Failure]
    chunks_embedded: int
    chunks_reused: int
    error: Optional[str] = None


class Document(BaseModel):
    doc_id: str
    file_name: str
    source: str
    mime_type: str
    modified_time: str
    link: str
    chunks: int
    synced_at: str
