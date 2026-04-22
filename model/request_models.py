from pydantic import BaseModel
from typing import List

class IngestRequest(BaseModel):
    documents: List[str]

class QueryRequest(BaseModel):
    query: str