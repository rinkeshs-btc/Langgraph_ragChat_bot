# from rag import ask_question
#
# def main():
#     thread_id = "session_1"
#     user_id = "user_1"
#
#     while True:
#         try:
#             user_input = input("\nYou: ").strip()
#
#             if not user_input:
#                 continue
#
#             if user_input.lower() in ["/exit", "exit", "quit"]:
#                 print("Goodbye ")
#                 break
#
#             response = ask_question(user_input, thread_id, user_id)
#             print(f"AI: {response}")
#
#         except KeyboardInterrupt:
#             print("\nGoodbye ")
#             break
#         except Exception as e:
#             print(f"Error: {e}")
#
# if __name__ == "__main__":
#     main()


from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import uuid

from rag import ask_question

app = FastAPI()

app.mount("/templates", StaticFiles(directory="templates"), name="templates")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allows all devices
    allow_credentials=True,
    allow_methods=["*"], # Allows all methods (GET, POST, etc.)
    allow_headers=["*"], # Allows all headers
)


class ChatRequest(BaseModel):
    thread_id: str
    question: str
    user_id: str | None = None



@app.get("/")
async def home():
    return FileResponse("templates/index.html")


@app.post("/chat")
async def chat_endpoint(req: ChatRequest):

    # Generate user_id if first time
    user_id = req.user_id or str(uuid.uuid4())

    try:
        answer = ask_question(
            question=req.question,
            thread_id=req.thread_id,
            user_id=user_id
        )

        return {
            "answer": answer,
            "user_id": user_id
        }

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )

