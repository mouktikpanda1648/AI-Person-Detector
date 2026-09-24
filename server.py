import utils.session
import os
import json
import base64
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class AnalyzeRequest(BaseModel):
    image_data: str
    mime_type: str = "image/jpeg"

FALLBACK_MODELS = [
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.1-flash-lite"
]

PROMPT = """Carefully inspect this image and return a JSON object with this exact specification:
{
  "hasPeople": boolean,
  "peopleCount": number,
  "people": [
    {
      "id": 1,
      "gender": "Male | Female | Non-Binary / Undetermined",
      "probableAge": "string (e.g. '24-28 yrs', '6-8 yrs')",
      "ageCategory": "Child | Teen | Young Adult | Adult | Senior",
      "demographicDetail": "Brief description of the person",
      "prominence": "Primary Subject | Background / Secondary",
      "clothingColorRecommendations": [
        {
          "name": "e.g., Emerald Green",
          "hex": "#0f52ba"
        }
      ]
    }
  ],
  "scene": {
    "type": "Indoor | Outdoor | Studio | Abstract",
    "primarySetting": "short description of environment",
    "activity": "Brief summary"
  },
  "nonPeopleAnalysis": {
    "primarySubject": "What is primarily in the image if no people",
    "prominentObjects": ["List of objects"],
    "summary": "Clear 1-2 sentence description"
  },
  "confidenceScore": "High | Medium | Low"
}

For each detected person, recommend exactly 5 clothing colors that flatter their skin undertone and overall appearance, providing both color name and a valid HEX code."""

@app.post("/api/detect")
async def detect(req: AnalyzeRequest):
    raw_bytes = base64.b64decode(req.image_data)
    last_error = None

    for model_name in FALLBACK_MODELS:
        try:
            print(f"Attempting inference with model: {model_name}...")
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=raw_bytes, mime_type=req.mime_type),
                    PROMPT
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            )
            print(f"Success using {model_name}")
            return json.loads(response.text)

        except APIError as e:
            print(f"Model {model_name} failed with API error: {e.message}. Trying fallback...")
            last_error = e
            continue
        except Exception as e:
            print(f"Unexpected error with {model_name}: {e}. Trying fallback...")
            last_error = e
            continue

    raise HTTPException(
        status_code=503,
        detail=f"All fallback models are currently experiencing high demand. Last error: {last_error}"
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)