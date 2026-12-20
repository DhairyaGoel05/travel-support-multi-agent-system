import secrets
import asyncio
import hashlib
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from app.config import ROOT
from app.graph import workflow, finish, fresh_state
from app.services.safety import allowed
from app.services.store import store, backend
from app.services.policies import ensure_ingested
import logging
from fastapi import HTTPException
from pydantic import BaseModel, Field, StrictBool
from app.services.memory import clients
from app.services.memory import recall
from langgraph.types import Command


locks = {}

def session(request):
    sid = request.cookies.get('travel_session')
    if not store().has_session(sid):
        raise HTTPException(401, 'Reload the application to start a session.')
    return sid


def run_config(sid, kind):
    """Thread config plus LangSmith run metadata (used when LANGSMITH_TRACING=true)."""
    return {'configurable': {'thread_id': sid}, 'run_name': f'travel-support-{kind}', 'tags': ['travel-support', kind],
            'metadata': {'session_hash': hashlib.sha256(sid.encode()).hexdigest()[:12]}}



class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    compare: bool = False

class ApprovalRequest(BaseModel):
    approved: StrictBool
    approval_id: str



@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.to_thread(clients)
    await asyncio.to_thread(workflow)
    await asyncio.to_thread(ensure_ingested)
    yield


app = FastAPI(title='Travel Support AI', lifespan=lifespan)
app.mount('/static', StaticFiles(directory=ROOT / 'app/static'), name='static')
templates = Jinja2Templates(directory=ROOT / 'app/templates')



@app.get('/health')
def health():
    return {'status': 'ok', 'state_backend': backend()}



@app.get('/')
def home(request: Request):
    response = templates.TemplateResponse(request=request, name='index.html')
    if not store().has_session(request.cookies.get('travel_session')):
        sid = secrets.token_urlsafe(32)
        store().add_session(sid)
        response.set_cookie('travel_session', sid, httponly=True, samesite='strict')
    return response



@app.post('/api/chat')
async def chat(body: ChatRequest, request: Request):
    sid = session(request)
    async with locks.setdefault(sid, asyncio.Lock()):
        if await asyncio.to_thread(store().get_pending, sid):
            raise HTTPException(409,'Resolve pending approval first.')
        try:
            q = body.question.strip()
            if not q or not await allowed([{'role':'user','content':q}]):
                return {'answer':'Request blocked by safety policy.', 'route':'guardrails'}

            history = await asyncio.to_thread(recall,sid,q)
            state = fresh_state(q, body.compare, history)
            result = await asyncio.to_thread(workflow().invoke, state, run_config(sid, 'chat'))
            return await finish(result,sid,q)
        except Exception:
            logging.exception('Chat failed')
            raise HTTPException(502,'Agent, safety or memory service unavailable. Check server logs.')



@app.post('/api/approve')
async def approve(body: ApprovalRequest, request: Request):
    sid = session(request)
    async with locks.setdefault(sid, asyncio.Lock()):
        pending = await asyncio.to_thread(store().get_pending, sid)
        if not pending or not secrets.compare_digest(pending[0], body.approval_id):
            raise HTTPException(409,'No matching pending approval.')
        token, q = pending
        try:
            decision = {'approved': body.approved, 'approval_id': token}
            result = await asyncio.to_thread(workflow().invoke, Command(resume=decision), run_config(sid, 'approval'))
            await asyncio.to_thread(store().clear_pending, sid)
            return await finish(result,sid,q)
        except Exception:
            logging.exception('Approval failed')
            raise HTTPException(502,'Approval workflow failed. Check server logs.')
