"""Conservative, source-linked minutes derived from model roles and explicit wording.
Never reads reference labels. Structured output is separate from model predictions.
"""
from dataclasses import dataclass, field
from collections import defaultdict
import re

DATE = r'(?:\d{1,2}\s+[A-Z][a-z]+\s+\d{4}|(?:next\s+)?(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)|tomorrow|today)'
DUE = re.compile(r'\b(?:by|no later than|before)\s+('+DATE+r')\b', re.I)
NEGATIVE = re.compile(r'\b(?:not agreed|not authori[sz]ed|no one is authori[sz]ed|cancel(?:led|ed)?|withdraw(?:n)?|will not send|do not send|defer(?:red)?|hold off)\b',re.I)
PROPOSAL = re.compile(r'^(?:could|should|shall|might|can)\s+(?:we|I)\b|\b(?:I suggest|I propose|I recommend|what if)\b',re.I)
FIRST = re.compile(r'^(?:I|We)\s+(?:will|shall|agree to|undertake to|commit to)\s+(?!not\b)',re.I)
REQUEST = re.compile(r'^([A-Z][\w-]+(?:\s+[A-Z][\w-]+)?),\s*please\s+',re.I)
UNASSIGNED = re.compile(r'\b(?:need someone to|someone needs to|someone should)\b',re.I)
NO_OWNER = re.compile(r'\b(?:not assigned a person|no (?:person|owner) assigned|owner is unassigned)\b',re.I)
NO_DATE = re.compile(r'\b(?:not (?:set|agreed|fixed) a deadline|not assigned .*? deadline|no (?:agreed )?deadline|deadline (?:is )?unassigned)\b',re.I)
CONDITIONAL = re.compile(r'^if\b|\bafter\b.*?\b(?:arrives?|received|available)\b',re.I)
# Follow-up descriptions usually qualify the work already accepted.
QUALIFIER = re.compile(r'^(?:I|We)\s+will\s+(?:keep|distinguish|include|clearly label|ensure|not)\b|^I accept that action\b',re.I)
DOC = re.compile(r'\b(?:document|copy|certificate|statement|advice|record|invoice|contract|receipt|file|material)s?\b',re.I)
DOC_REQUEST = re.compile(r'\b(?:collect|request|obtain|ask for|retrieve|locate|provide|send|produce|review|check)\b',re.I)
RISK = re.compile(r'\b(?:missing|not checked|not locate|gap|uncertain|in time|risk|cannot|does not prove)\b',re.I)
STOP = set('a an the it its this that we i to of and or for will would should could can not no on in is be agreed authorised authorized meeting tomorrow today by send sending one'.split())
def topic(text):
    words=set(re.findall(r'[a-z]{3,}',text.lower()))-STOP
    return words

@dataclass
class Cite:
    turn: str
    speaker: str
    start: int
    end: int
    quote: str
    roles: tuple[str,...]

@dataclass
class Action:
    evidence: Cite
    owner: str = 'not stated'
    due: str = 'not stated'
    status: str = 'Pending'
    notes: list[Cite] = field(default_factory=list)
    resolution: Cite | None = None


def sentences(items,raw):
    """Rejoin split deadline/action spans using original turn offsets."""
    turns=defaultdict(list)
    for span,role in items:
        a,b=span['offset_start'],span['offset_end']
        if not (0<=a<b<=len(raw)) or raw[a:b]!=span['text']:
            raise ValueError('Transcript source offsets do not match')
        turns[span['turn_id']].append((span,role))
    for turn,spans in sorted(turns.items(),key=lambda t:min(s['offset_start'] for s,_ in t[1])):
        a=min(s['offset_start'] for s,_ in spans)
        b=max(s['offset_end'] for s,_ in spans)
        text=raw[a:b]
        for m in re.finditer(r'[^.!?]+(?:[.!?]+|$)',text):
            start=a+m.start()+len(m[0])-len(m[0].lstrip())
            end=a+m.end()
            while end>start and raw[end-1].isspace():end-=1
            if start>=end:continue
            roles=tuple(dict.fromkeys(role for s,role in spans if s['offset_start']<end and s['offset_end']>start))
            if roles:
                yield Cite(turn,spans[0][0]['speaker'],start,end,raw[start:end],roles)


def build_minutes(items,raw):
    all_sent=list(sentences(items,raw))
    out={k:[] for k in ('actions','proposals','decisions','documents','statements','risks','dates','questions','legal','context')}
    for e in all_sent:
        t=e.quote
        roles=set(e.roles)
        group=[s for s in all_sent if s.turn==e.turn]
        context=' '.join(s.quote for s in group)
        explicit_unassigned=bool(UNASSIGNED.search(t) and ('ACTION_ITEM' in roles or re.search(r'\b(?:recording this as an action|record this as an action|this is an action)\b',context,re.I)))
        if NEGATIVE.search(t):
            out['decisions'].append(e)
            # Match only distinctive overlapping topic words. When it is
            # ambiguous leave the proposal inactive, and flag an active
            # item for review instead of silently cancelling the wrong task.
            hits=[a for a in out['actions']+out['proposals'] if a.status not in ('Not authorised / cancelled','Needs review') and len(topic(a.evidence.quote)&topic(t))>=2]
            if len(hits)==1:
                hits[0].status='Not authorised / cancelled'
                hits[0].resolution=e
            elif len(hits)>1:
                for a in hits:
                    a.status='Needs review'
                    a.resolution=e
            continue
        # Explicit decisions and proposals take precedence over an erroneous
        # ACTION_ITEM prediction. No unaccepted suggestion becomes active.
        if t.lower().startswith('decision:') or 'DECISION' in roles and not (FIRST.search(t) or REQUEST.search(t) or explicit_unassigned):
            out['decisions'].append(e)
            # Resolve a recent matching proposal when wording expressly
            # accepts it or states a decision on the same subject. The
            # proposal becomes a decision rather than a new invented task.
            if t.lower().startswith('decision:'):
                matches=[a for a in out['proposals'][-3:] if a.status=='Proposed / unaccepted'
                    and len(topic(a.evidence.quote)&topic(t))>=2]
                if len(matches)==1:
                    matches[0].status='Resolved by later decision'
                    matches[0].resolution=e
        elif PROPOSAL.search(t) or 'RECOMMENDATION' in roles and not (FIRST.search(t) or REQUEST.search(t) or explicit_unassigned):
            out['proposals'].append(Action(e,status='Proposed / unaccepted'))
        elif QUALIFIER.search(t):
            out['context'].append(e)
            # Attach qualifying notes only to the most recent explicit task
            # owned by the same speaker.
            prior=next((a for a in reversed(out['actions']) if a.owner==e.speaker),None)
            if prior:prior.notes.append(e)
        elif FIRST.search(t) or REQUEST.search(t) or explicit_unassigned or ('ACTION_ITEM' in roles and re.search(r'\bI will\b',t,re.I) and not re.search(r'\bI will not\b',t,re.I)):
            owner='not stated'
            # "We" is not assigned to the current speaker.
            if re.search(r'\bI will\b|^I (?:shall|agree to|undertake to|commit to)\b',t,re.I):owner=e.speaker
            elif REQUEST.search(t):owner=REQUEST.search(t)[1]
            if UNASSIGNED.search(t):owner='not stated'
            due=DUE.search(t)
            due=due[1] if due else 'not stated'
            status='Pending' if owner!='not stated' else 'Unassigned'
            if CONDITIONAL.search(t):status='Conditional' if owner!='not stated' else 'Unassigned / conditional'
            a=Action(e,owner,due,status)
            a.notes.extend(s for s in group if s!=e and ((owner=='not stated' and NO_OWNER.search(s.quote)) or (due=='not stated' and NO_DATE.search(s.quote))))
            out['actions'].append(a)
            if DOC.search(t) and DOC_REQUEST.search(t):out['documents'].append(e)
        elif 'ACTION_ITEM' in roles:
            # Model-only guesses with no explicit commitment stay reviewable,
            # never promoted to assigned work.
            out['context'].append(e)
        if ('DOCUMENT_STATUS' in roles or DOC.search(t) and RISK.search(t)) and e not in out['documents']:
            out['documents'].append(e)
        if ('FACT' in roles or ('says' in t.lower() and DOC.search(t))) and e not in out['statements']:
            out['statements'].append(e)
        if 'RISK' in roles or RISK.search(t):
            out['risks'].append(e)
        if ('DEADLINE' in roles or 'SCHEDULED_EVENT' in roles or re.search(DATE,t,re.I)) and not DUE.search(t) and not PROPOSAL.search(t):
            if re.search(DATE,t,re.I):out['dates'].append(e)
        if 'OPEN_QUESTION' in roles:out['questions'].append(e)
        if roles&{'LEGAL_REFERENCE','LEGAL_INTERPRETATION'}:out['legal'].append(e)
    # If a later decision explicitly changes a pending date, preserve both
    # citations and require review unless there is one unambiguous topic.
    for e in out['decisions']:
        if not re.search(r'\b(?:revised|rescheduled|changed|new deadline|extended)\b',e.quote,re.I):continue
        revised=DUE.search(e.quote)
        hits=[a for a in out['actions'] if a.evidence.start<e.start and a.status in ('Pending','Conditional','Unassigned') and len(topic(a.evidence.quote)&topic(e.quote))>=2]
        if revised and len(hits)==1:
            a=hits[0];a.notes.append(e);a.due=revised[1];a.resolution=e
        elif hits:
            for a in hits:a.status='Needs review';a.resolution=e
    return out
