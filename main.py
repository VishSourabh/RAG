from fastapi import FastAPI
from controller.rag_controller import router

app = FastAPI()

app.include_router(router)

@app.get("/")
def home():
    return {"message": "RAG Python Service Running"}