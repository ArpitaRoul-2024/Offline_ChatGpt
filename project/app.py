from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import requests
import os
import json

app = FastAPI()

# --- Serve Frontend Files ---
app.mount("/static", StaticFiles(directory="static"), name="static")

# Ollama Settings
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "mistral"

# --- Favicon Handling ---
@app.get("/favicon.ico")
def favicon():
    """Serve favicon to prevent 404 errors"""
    favicon_path = os.path.join("static", "favicon.ico")
    if os.path.exists(favicon_path):
        return FileResponse(favicon_path)
    else:
        raise HTTPException(status_code=404, detail="Favicon not found")

# --- Serve Frontend Home Page ---
@app.get("/")
def serve_homepage():
    """Serve the index.html file when accessing the root URL"""
    return FileResponse(os.path.join("static", "index.html"))


# --- Chat Endpoint ---
class ChatRequest(BaseModel):
    prompt: str


@app.post("/chat")
def chat(request: ChatRequest):
    """Send user prompt to Ollama and return AI response"""
    prompt = request.prompt
    headers = {"Content-Type": "application/json"}

    try:
        # Send request to Ollama
        response = requests.post(
            OLLAMA_URL,
            json={"model": MODEL_NAME, "prompt": prompt, "stream": False},
            headers=headers,
            timeout=60
        )

        print("Ollama Response Raw:", response.text)

        # Ollama may stream multiple JSON lines; get the last one
        lines = response.text.strip().split("\n")
        last_line = lines[-1].strip()

        try:
            json_response = json.loads(last_line)
        except json.JSONDecodeError:
            raise HTTPException(
                status_code=500,
                detail=f"Invalid JSON response from Ollama: {last_line}"
            )

        # Extract AI-generated text
        ai_response = json_response.get("response")
        if not ai_response:
            raise HTTPException(status_code=500, detail="No valid response from Ollama")

        return {"response": ai_response}

    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=500, detail=f"Request to Ollama failed: {str(e)}")


# --- Run the Server ---
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
