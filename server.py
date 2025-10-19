import asyncio
import os
import uuid
from datetime import timedelta
from typing import Literal

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel
from streamstore import S2
from streamstore.schemas import Record, SeqNum
from streamstore.utils import append_inputs_gen

S2_ACCESS_TOKEN = os.getenv("S2_ACCESS_TOKEN")
S2_BASIN_NAME = os.getenv("S2_BASIN_NAME")

app = FastAPI(title="OpenAI Compatible API")
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message]
    temperature: float | None = 1.0
    max_tokens: int | None = None
    stream: bool | None = False
    top_p: float | None = 1.0
    frequency_penalty: float | None = 0.0
    presence_penalty: float | None = 0.0


async def worker_write_to_s2_stream(stream_name: str, request: ChatCompletionRequest):
    s2 = S2(access_token=S2_ACCESS_TOKEN)
    s2_stream = s2[S2_BASIN_NAME][stream_name]

    async def chunks_to_records(response):
        async for chunk in response:
            chunk_data = chunk.model_dump_json()
            yield Record(body=chunk_data.encode())
        yield Record(body=b"", headers=[(b"eos", b"")])

    try:
        response = await client.chat.completions.create(  # type: ignore[misc]
            model=request.model,
            messages=[msg.model_dump() for msg in request.messages],  # type: ignore[misc]
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=True,
            top_p=request.top_p,
            frequency_penalty=request.frequency_penalty,
            presence_penalty=request.presence_penalty,
        )

        async for _ in s2_stream.append_session(
            inputs=append_inputs_gen(
                records=chunks_to_records(response),
                max_linger_per_batch=timedelta(milliseconds=5),
            )
        ):
            continue
    except Exception:
        pass
    finally:
        await s2.close()


async def read_from_s2_stream(stream_name: str):
    s2 = S2(access_token=S2_ACCESS_TOKEN)
    s2_stream = s2[S2_BASIN_NAME][stream_name]

    try:
        async for output in s2_stream.read_session(start=SeqNum(0)):
            if isinstance(output, list):
                records = output
                for record in records:
                    if len(record.headers) != 0 and record.headers[0][0] == b"eos":
                        return
                    data = record.body.decode()
                    yield f"data: {data}\n\n"
            else:
                raise RuntimeError("Unexpected output when reading from S2 stream")
    finally:
        await s2.close()


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    if not request.stream:
        return {"error": "Non-streaming mode not implemented"}

    stream_name = str(uuid.uuid4())

    asyncio.create_task(worker_write_to_s2_stream(stream_name, request))

    return StreamingResponse(
        read_from_s2_stream(stream_name), media_type="text/event-stream"
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
