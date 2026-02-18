# EmotionLens

API for analyzing emotions and sentiment in reviews using machine learning models.

## Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd EmotionLens
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   ```

3. Install dependencies:
   ```bash
   pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

4. Set up environment variables:
   - Create a `.env` file in the root directory.
   - Add your OpenAI API key:
     ```
     OPENAI_API_KEY=your-openai-api-key
     ```

5. Install and run Redis:
   - Download from https://github.com/microsoftarchive/redis/releases
   - Unzip and run `redis-server.exe`
   - Verify: `redis-cli ping` (should return `PONG`)

6. Run the application:
   ```bash
   uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
   ```

7. Access Swagger UI:
   - Open `http://localhost:8000/docs` in your browser.

## Testing with Postman

1. Create a POST request to `http://localhost:8000/analyze`.
2. Set the body to JSON:
   ```json
   {
     "review": "This movie was amazing!",
     "language": "en"
   }
   ```
3. Send the request and verify the response.

## License
MIT