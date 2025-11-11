from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from chatbot import qa
import requests


app = FastAPI()



app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or replace * with your website URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],

)

app.mount("/static", StaticFiles(directory="template", html=True), name="template")

class Query(BaseModel):
    question: str

@app.get("/")
def redirect_to_static():
     return RedirectResponse(url="/static/index.html")



@app.post("/chat")
async def chat_endpoint(query: Query):
    try:
        response = qa.invoke(query.question)
        return {"answer": response["result"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


