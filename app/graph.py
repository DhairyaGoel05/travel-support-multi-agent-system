from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from app.agents import supervisor, prepare_approval, approval, support, booking, research, response
from app.services.store import checkpointer, store

import asyncio
import logging
import secrets
from functools import lru_cache
from app.services.safety import allowed


class State(TypedDict, total=False):
    question: str
    route: str
    reason: str
    query: str
    results: list
    policies: list
    context: str
    answer: str
    error: str
    usage: dict
    comparison: dict
    compare: bool
    memory: str
    action: str
    proposal: dict
    booking_result: dict
    trusted: bool


def build_graph(saver=None):
    g = StateGraph(State)
    for name, func in [('supervisor', supervisor), ('support', support), ('booking', booking), ('research', research),
                       ('response', response), ('prepare_approval', prepare_approval), ('approval', approval)]:
        g.add_node(name, func)
    g.add_edge(START, 'supervisor')
    g.add_conditional_edges('supervisor', lambda s: s['route'],
                            {'support': 'support', 'booking': 'booking', 'research': 'research', 'approval': 'prepare_approval'})
    for name in ['support', 'booking', 'research']:
        g.add_edge(name, 'response')
    g.add_edge('response', END)
    # A request with a valid, quoted proposal waits for a human; otherwise the fixed answer ends the turn.
    g.add_conditional_edges('prepare_approval', lambda s: 'approval' if s.get('proposal') else END)
    g.add_edge('approval', END)
    return g.compile(checkpointer=saver or checkpointer())



@lru_cache(maxsize=1)
def workflow():
    return build_graph()


def fresh_state(question, compare=False, memory=''):
    """Every turn starts clean so values from an earlier turn on the same thread never leak in."""
    return {'question': question, 'compare': compare, 'memory': memory, 'results': [], 'policies': [], 'context': '',
            'query': '', 'error': '', 'comparison': {}, 'usage': {}, 'answer': '', 'action': '', 'proposal': {},
            'booking_result': {}, 'trusted': False}


async def finish(result, sid, question):
    if result.get('__interrupt__'):
        token = secrets.token_urlsafe(24)
        await asyncio.to_thread(store().set_pending, sid, token, question)
        return {'approval_id': token, 'approval': result['__interrupt__'][0].value, 'route': 'approval'}
    answer = result.get('answer', '')
    messages = [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}]
    # Approval answers are fixed templates filled with booking-service data, not generated text.
    trusted = result.get('trusted') is True and result.get('route') == 'approval'
    if not trusted and not await allowed(messages):
        return {'answer': 'Response blocked by safety policy.', 'route': 'guardrails'}
    if result.get('comparison') and not await allowed([messages[0], {'role': 'assistant', 'content': result['comparison']['full_answer']}]):
        result.pop('comparison', None)
    result.pop('memory', None)
    result['guardrails'] = 'input passed; fixed approval response' if trusted else 'passed'
    try:
        from app.services.memory import remember
        await asyncio.to_thread(remember, sid, question, answer)
        result['memory_status'] = 'saved'
    except Exception:
        logging.exception('Memory write failed')
        result['memory_status'] = 'unavailable'
    return result
