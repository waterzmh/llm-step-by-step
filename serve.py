"""第 14 章，将课程模型的单条生成封装为本地 HTTP 服务。"""

import argparse
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from threading import Lock
from time import time
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
import uvicorn

from artifacts import DEFAULT_MODEL_PATH, load_model_package
from generation import generate_completion


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user"]
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Literal["minilm"]
    messages: list[ChatMessage] = Field(min_length=1, max_length=1)
    max_tokens: int = Field(default=6, ge=1, strict=True)


def create_app(model_path: Path = DEFAULT_MODEL_PATH) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        model, package = load_model_package(model_path)
        model.eval()
        app.state.model = model
        app.state.vocabulary = package["vocabulary"]
        app.state.token_to_id = {
            token: index for index, token in enumerate(app.state.vocabulary)
        }
        logging.getLogger("uvicorn.error").info("模型已加载 %s", model_path)
        yield

    app = FastAPI(lifespan=lifespan)
    generation_lock = Lock()

    @app.post("/v1/chat/completions")
    def chat_completions(body: ChatRequest):
        prompt = f"<user> {body.messages[0].content} <assistant>"
        token_to_id = app.state.token_to_id
        try:
            # 同一时刻只运行一次生成。每次调用仍拥有自己的 past_kv。
            with generation_lock:
                generated_ids = generate_completion(
                    app.state.model,
                    prompt,
                    token_to_id,
                    max_new_tokens=body.max_tokens,
                    use_cache=True,
                )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        content = " ".join(app.state.vocabulary[token_id] for token_id in generated_ids)
        finish_reason = "stop" if generated_ids[-1] == token_to_id["<eos>"] else "length"
        return {
            "id": f"chatcmpl-{uuid4().hex}",
            "object": "chat.completion",
            "created": int(time()),
            "model": body.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ],
        }

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(args.model_path), host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
