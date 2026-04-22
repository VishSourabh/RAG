from fastapi import APIRouter
from model.request_models import IngestRequest, QueryRequest
from service.rag_service import RAGService

router = APIRouter()
rag_service = RAGService()

@router.post("/ingest")
def ingest_data(request: IngestRequest):
    return rag_service.ingest(request.documents)

@router.post("/query")
def query_data(request: QueryRequest):
    return rag_service.query(request.query)