"""Explicit test-only upstream delay proxy; never expose outside a test network."""
import asyncio
import os
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import Response

app=FastAPI()
app.state.delayed_requests=0

@app.get('/fault-status')
async def fault_status():
    return {'delayed_requests': app.state.delayed_requests}

@app.api_route('/{path:path}',methods=['GET','POST'])
async def forward(path: str, request: Request):
    if path=='v1/chat/completions':
        app.state.delayed_requests += 1
        await asyncio.sleep(float(os.getenv('DOCINFER_FAULT_DELAY','10')))
    upstream=os.getenv('DOCINFER_FAULT_UPSTREAM','http://vllm:8000').rstrip('/')
    async with httpx.AsyncClient(timeout=60) as client:
        r=await client.request(request.method,upstream+'/'+path,content=await request.body(),headers={'content-type':request.headers.get('content-type','application/json')})
    return Response(content=r.content,status_code=r.status_code,media_type=r.headers.get('content-type'))
