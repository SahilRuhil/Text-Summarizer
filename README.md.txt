# Text Summarizer App

An AI-powered app that summarizes long conversations using a fine-tuned T5 model.

## Tech Stack
- T5 Model (HuggingFace Transformers)
- FastAPI Backend
- HTML Frontend
- Trained on Google Colab

## How to Run
1. Install dependencies:
   pip install -r requirements.txt

2. Download the model from Google Drive and
   place saved_model/ folder in the project

3. Run the app:
   uvicorn app:app --reload

4. Open browser at:
   http://localhost:8000

## Note
Model files are saved on Google Drive (too large for GitHub)