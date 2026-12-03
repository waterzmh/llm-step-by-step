"""MiniLM 本地 HTTP 服务，支持完整 JSON 和 SSE 流式回答。"""

import argparse
from contextlib import asynccontextmanager, closing
import json
import logging
from pathlib import Path
from threading import Lock
from time import time
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
import uvicorn

from artifacts import DEFAULT_MODEL_PATH, load_model_package
from data import encode
from generation import iter_completion


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user"]
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Literal["minilm"]
    messages: list[ChatMessage] = Field(min_length=1, max_length=1)
    max_tokens: int = Field(default=6, ge=1, strict=True)
    stream: bool = Field(default=False, strict=True)


def format_chunk(metadata, delta, finish_reason=None):
    chunk = {
        **metadata,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


def stream_completion(tokens, vocabulary, eos_id, metadata, generation_lock):
    separator = ""
    finish_reason = "length"
    with closing(tokens):
        while True:
            # 每次锁住一个生成步，发送事件时释放锁。
            with generation_lock:
                token_id = next(tokens, None)
            if token_id is None:
                break
            if token_id == eos_id:
                finish_reason = "stop"
            yield format_chunk(metadata, {"content": separator + vocabulary[token_id]})
            separator = " "

    yield format_chunk(metadata, {}, finish_reason)
    yield "data: [DONE]\n\n"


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
            # 先检查词表，再开始发送流式响应。
            input_ids = encode(prompt, token_to_id)[:-1]
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        vocabulary = app.state.vocabulary
        eos_id = token_to_id["<eos>"]
        tokens = iter_completion(
            app.state.model,
            input_ids,
            eos_id,
            max_new_tokens=body.max_tokens,
            use_cache=True,
        )
        metadata = {
            "id": f"chatcmpl-{uuid4().hex}",
            "created": int(time()),
            "model": body.model,
        }

        if body.stream:
            return StreamingResponse(
                stream_completion(tokens, vocabulary, eos_id, metadata, generation_lock),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )

        with generation_lock:
            generated_ids = list(tokens)
        content = " ".join(vocabulary[token_id] for token_id in generated_ids)
        finish_reason = "stop" if generated_ids[-1] == eos_id else "length"
        return {
            **metadata,
            "object": "chat.completion",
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
