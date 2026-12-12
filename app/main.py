import asyncio
import json
import logging
import os
import time
import uuid
from pathlib import Path
from contextlib import asynccontextmanager
import jwt
from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.exceptions import RequestValidationError
from starlette.concurrency import run_in_threadpool
from .schemas import AskRequest, Answer
from .security import authenticate, screened
from .corpus import load_corpus
from .generation import DemoModels, NeuralModels
from .retrieval import QdrantRetriever
from .redis_store import RedisStore
from .service import RAGService, abstain

log=logging.getLogger('uvicorn.error').getChild('finsight')
bearer=HTTPBearer(auto_error=False)

def build_service(mode,data_dir,qdrant_url):
    corpus=load_corpus(mode,data_dir)
    models=DemoModels() if mode=='demo' else NeuralModels(corpus.config)
    retriever=QdrantRetriever(qdrant_url,corpus,models.embed,models.dimension)
    return RAGService(corpus,retriever,models)

def create_app(service_factory=None, redis_factory=None, secret=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.secret=secret or os.environ.get('JWT_SECRET','')
        if len(app.state.secret)<32:
            raise RuntimeError('Set a random JWT_SECRET of at least 32 characters')
        mode=os.getenv('FINSIGHT_MODE','demo')
        if mode not in ('demo','real'):
            raise RuntimeError('Invalid mode')
        app.state.mode=mode
        app.state.sem=asyncio.Semaphore(1)
        app.state.service=await run_in_threadpool(service_factory or (lambda: build_service(mode,os.getenv('DATA_DIR','data'),os.getenv('QDRANT_URL','http://qdrant:6333'))))
        try:
            app.state.redis=(redis_factory or (lambda: RedisStore(os.getenv('REDIS_URL','redis://redis:6379/0'))))()
            try:
                await app.state.redis.ready()
                yield
            finally:
                await app.state.redis.close()
        finally:
            await run_in_threadpool(app.state.service.retriever.close)

    app=FastAPI(title='FinSight AI',version='0.11.0',lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # Avoid echoing raw input (potentially sensitive) in validation errors.
        return JSONResponse({'detail':'Invalid request body'},status_code=422)

    @app.middleware('http')
    async def request_log(request:Request,call_next):
        rid=uuid.uuid4().hex
        start=time.perf_counter()
        response=await call_next(request)
        response.headers['X-Request-ID']=rid
        response.headers['Cache-Control']='no-store'
        log.info('request_id=%s status=%s elapsed_ms=%.1f',rid,response.status_code,(time.perf_counter()-start)*1000)
        return response

    @app.get('/', include_in_schema=False)
    async def frontend():
        return FileResponse(Path(__file__).parent / 'static' / 'index.html', media_type='text/html')

    @app.get('/health')
    async def health():
        return {'status':'alive', 'mode':app.state.mode}

    @app.get('/ready')
    async def ready(request:Request):
        try:
            ok=await request.app.state.redis.ready() and await run_in_threadpool(request.app.state.service.retriever.ready)
        except Exception:
            ok=False
        return JSONResponse({'status':'ready' if ok else 'unavailable'},status_code=200 if ok else 503)

    def principal(request:Request,credentials:HTTPAuthorizationCredentials|None=Depends(bearer)):
        try:
            if not credentials:
                raise jwt.InvalidTokenError('missing')
            return authenticate(credentials.credentials,request.app.state.secret)
        except (jwt.PyJWTError,TypeError,KeyError):
            raise HTTPException(401,'Invalid or missing credentials',headers={'WWW-Authenticate':'Bearer'})

    async def execute(body,request,identity):
        state=request.app.state
        store=state.redis
        try:
            if not await store.allow(identity):
                raise HTTPException(429,'Rate limit exceeded',headers={'Retry-After':'60'})
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(503,'Rate limiter unavailable')
        if not screened(body.question):
            return abstain()
        # Cache only if every accessible chunk belongs to a public document.
        corpus=state.service.corpus
        allowed=corpus.allowed(identity)
        cacheable=bool(allowed) and all(corpus.policies[corpus.records[c]['document_id']].get('public') is True for c in allowed)
        key=store.key(identity,body.question,corpus.revision+'-api-v6')
        if cacheable:
            try:
                cached=await store.get(key)
                if cached:
                    value=Answer.model_validate_json(cached)
                    if value.status=='answered' and screened(value.model_dump_json()):
                        return value
            except Exception:
                pass # cache is optional, authorization is not
        try:
            await asyncio.wait_for(state.sem.acquire(),timeout=2)
        except TimeoutError:
            raise HTTPException(503,'Inference busy',headers={'Retry-After':'2'})
        # Do not cancel a running model thread or release its slot early.
        task=asyncio.create_task(run_in_threadpool(state.service.ask,body.question,identity))
        def release(done):
            state.sem.release()
            if not done.cancelled():
                done.exception()  # consume exception if request disconnected
        task.add_done_callback(release)
        try:
            result=await asyncio.shield(task)
        except Exception:
            raise HTTPException(503,'Inference unavailable')
        if cacheable and result.status=='answered':
            try:
                await store.set(key,result.model_dump_json())
            except Exception:
                pass
        return result

    @app.post('/v1/ask',response_model=Answer)
    async def ask(body:AskRequest,request:Request,identity=Depends(principal)):
        return await execute(body,request,identity)

    @app.post('/v1/ask/stream')
    async def stream(body:AskRequest,request:Request,identity=Depends(principal)):
        result=await execute(body,request,identity)  # verify BEFORE the first output event
        async def events():
            yield 'event: answer\ndata: '+result.model_dump_json()+'\n\n'
            yield 'event: done\ndata: {}\n\n'
        return StreamingResponse(events(),media_type='text/event-stream',headers={'X-Accel-Buffering':'no'})
    return app

app=create_app()
