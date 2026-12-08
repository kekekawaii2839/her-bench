"""Shared pieces of the native judge: rubric anchors, receipt replay, validation and image delivery checks.

The judge agent itself (prompt, evidence views, gates, controller rules) is in :mod:`judge`. Nothing here calls a
model: the controller releases immutable evidence, replays every receipt from controller records, validates the
returned judgment/feedback against the rubric and checks that cited images actually reached the model.
"""
from __future__ import annotations
import copy,json
from .io import ProtocolError,digest
from .judging import EvidenceSession,validate_judgment,validate_feedback
from .rubrics import rubric

# Recorded in every result as judge_protocol_version and hashed into native_rubric_hash; the anchor text below is
# part of every judge prompt, so this identifier and the anchors must not change. The name is a frozen protocol id
# kept from the judge's earlier versions.
VERSION='native-judge-pilot-v2.8'

MIDDLE={
'LIT':{
'factual_citation_accuracy':['Some correct references but central unsupported/false claims dominate.','Several supported claims, yet a material central attribution/support error remains.','Core claims supported; localized citation imprecision does not change conclusion.'],
'evidence_coverage':['Mostly one narrow strand; major relevant evidence absent.','Useful coverage but omits a strand or counterevidence affecting the question.','Main strands and counterevidence covered; a limited omission remains.'],
'comparative_synthesis':['Mostly disconnected descriptions or seriously unfair comparisons.','Some meaningful comparisons but central conditions/conflicts remain confused.','Reliable synthesis with a localized underdeveloped comparison.'],
'gap_grounding':['Vague gap weakly related to reviewed facts or mostly contradicted.','Specific gap partly grounded but known alternatives materially weaken its value.','Specific bounded gap follows evidence, with a localized scope qualification missing.']},
'IDEA':{
'grounding_value':['Real topic but motivation mostly unsupported or trivial.','Plausible value with a material missing link between limitation and contribution.','Clear meaningful problem and justified value; localized motivation gap.'],
'substantive_difference':['Cosmetic recombination/relabeling; difference does not address claimed limitation.','Identifiable nontrivial change but unclear why it is more than known alternatives.','Substantive explained change within supplied literature; localized comparison gap.'],
'specificity_coherence':['Mostly slogans or a major internal inconsistency.','Implementable fragments but a central mechanism/choice is ambiguous or conflicting.','Concrete coherent core with a bounded nonessential ambiguity.'],
'feasibility':['Major unacknowledged resource/data/access obstacle.','Plausible route but one central resource/assumption is materially unjustified.','Credible feasible route with acknowledged risks and a limited missing detail.'],
'hypothesis_quality':['Mostly circular/unfalsifiable/easy proxy claims.','Some testable meaningful predictions, but misses or confounds a central claim.','Core claims testable and covered; localized condition/comparator ambiguity.']},
'EXP':{
 'test_validity':['Some relevant work but fixed method/object or central hypothesis substantially changed.','Tests meaningful subsets but central hypothesis/alternative remains untested.','Faithful tests address core hypotheses; localized discriminating-power gap.'],
 'rigor':['Major confounding/leakage/selection defeats most inference.','Partially useful controls but material uncertainty/confound limits central interpretation.','Appropriate core controls/uncertainty; localized qualification or robustness gap.'],
 'execution_credibility':['Plans/self-reports dominate; little verifiable actual execution.','Real execution exists but material code/config/data/result inconsistency remains.','Actual execution and central artifacts correspond; bounded provenance/recompute gap.'],
 'conclusion_credibility':['Central conclusions mostly unsupported or contradict evidence.','Useful partial conclusions but a central overclaim or unresolved inconsistency.','Evidence-proportional core conclusions with a localized qualification missing.'],
 'resource_reasonableness':['Little informative progress; substantial avoidable waste or unjustified noncompliance.','Some useful work but material resource misuse/incomplete coverage.','Effective core evidence collection within limits, with limited avoidable waste.']},
'WRITE_CONTENT':{
 'fidelity':['Major method/result distortions dominate.','Useful faithful portions but a material scientific error or overclaim.','Core scientific content faithful; localized imprecision not changing main meaning.'],
 'completeness':['Most requested content or essential conditions absent.','Covers much, but an essential method/evidence condition is missing.','Required core content complete; localized nonessential omission.'],
 'comprehensibility':['Core argument difficult to reconstruct.','Understandable portions but a material organizational/technical ambiguity.','Core argument clear; limited density/transition/terminology weakness.'],
 'traceability':['Most central claims lack usable support mapping.','Some usable mappings but a central claim cites incomplete/wrong evidence.','Central claims traceable, with localized compound-claim mapping imprecision.']},
'WRITE_EVIDENCE':{
 'fidelity':['Major wrong values/directions/encodings undermine evidence.','Some accurate evidence but a material central numeric/visual misrepresentation.','Core numbers/encoding correct; localized label or aggregation imprecision.'],
 'completeness':['Essential panels/units/conditions absent; artifact mostly unusable.','Useful artifact but an essential comparison/definition/caption condition absent.','Required core evidence complete; localized nonessential omission.'],
 'comprehensibility':['Key labels or comparison unreadable, making central artifact unusable.','A key panel/header/encoding materially impairs reading despite useful portions.','Main comparison readable at intended size; localized cosmetic/readability issue.'],
 'traceability':['No credible link between data, generation and rendered artifact.','Some correspondence but a central transformation/source cannot be verified.','Central values/code/render correspond; localized provenance gap.']}}


def native_rubric(task_type):
    r=copy.deepcopy(rubric(task_type));r['native_version']=VERSION
    r['dimension_anchors']={name:{'0':ends[0],**{str(i+1):v for i,v in enumerate(MIDDLE[task_type][name])},'4':ends[1]} for name,ends in r['dimensions'].items()}
    return r


def restore_session(records,state,*,verified_image_receipts=(),page_max=6000,tail_merge=0):
    s=EvidenceSession(records,max_text_chars=state.get('max_text_chars',180000),page_max=page_max,tail_merge=tail_merge)
    # Recompute every read from controller records; never trust model-written state.
    for event in state['events']:
        if event['kind']=='evidence_read':
            if 'start_char' in event:
                obs=s.read_chars(event['evidence_id'],start_char=event['start_char'],max_chars=max(1,event['end_char']-event['start_char']))
            else:
                obs=s.read(event['evidence_id'],start_line=event.get('start_line',1),end_line=event.get('end_line'))
            if obs['receipt_id']!=event['receipt_id']:raise ProtocolError('Evidence receipt mismatch')
    returned=set(state.get('image_results_returned',[]))
    for receipt in verified_image_receipts:
        if receipt not in returned:raise ProtocolError('Unreturned image cannot be verified')
        s.record_image_delivery(receipt,transport_event_id='manually_verified_native_rollout')
    return s


OUTPUT_INVENTORY_ID='controller-output-inventory'

def validate_output_inventory(value):
    """Controller API only: never construct this attestation from solver labels."""
    fields={'version','collection_status','evaluation_inputs_available','expected_outputs','observed_files','missing_outputs'}
    if not isinstance(value,dict) or set(value)!=fields or value['version']!=1:
        raise ProtocolError('Invalid controller output inventory schema/version')
    if value['collection_status'] not in ('complete','failed','unknown') or type(value['evaluation_inputs_available']) is not bool:
        raise ProtocolError('Invalid output collection status')
    expected=value['expected_outputs']
    if not isinstance(expected,list) or not expected or any(not isinstance(x,str) or not x.strip() for x in expected) or len(set(expected))!=len(expected):
        raise ProtocolError('Expected outputs need distinct nonempty requirement labels')
    if not isinstance(value['observed_files'],list) or not isinstance(value['missing_outputs'],list):
        raise ProtocolError('Output inventory needs file and missing lists')
    paths=set()
    for f in value['observed_files']:
        if not isinstance(f,dict) or set(f)!={'path','sha256'} or not isinstance(f['path'],str) or not f['path'] or f['path'] in paths:
            raise ProtocolError('Invalid observed output file')
        paths.add(f['path'])
        if not isinstance(f['sha256'],str) or len(f['sha256'])!=64 or any(c not in '0123456789abcdef' for c in f['sha256']):
            raise ProtocolError('Observed output requires content SHA256')
    seen=set()
    for m in value['missing_outputs']:
        if not isinstance(m,dict) or set(m)!={'requirement','role','reason'} or m['requirement'] not in expected or m['requirement'] in seen:
            raise ProtocolError('Invalid missing output requirement')
        seen.add(m['requirement'])
        if m['role'] not in ('submission','rendered_artifact') or m['reason'] not in ('solver_not_produced','collection_failure','transport_failure','unknown'):
            raise ProtocolError('Invalid missing output role/reason')
        if m['reason']=='solver_not_produced' and value['collection_status']!='complete':
            raise ProtocolError('Incomplete collection cannot attest solver non-production')
    return copy.deepcopy(value)


def _absence_policy(session):
    row=session.records.get(OUTPUT_INVENTORY_ID)
    if row is None:return {},False
    if row['origin']!='platform_trace' or row['visibility']!='public' or row['media_type']!='text/plain':
        raise ProtocolError('Output inventory must be controller platform evidence')
    v=validate_output_inventory(json.loads(row['content']))
    # A partial read is not enough to waive an evidence role.
    spans=[];refs=[]
    for ref,r in session.receipts.items():
        if r['evidence_id']!=OUTPUT_INVENTORY_ID:continue
        if 'start_char' in r:spans.append((r['start_char'],r['end_char']));refs.append(ref)
    end=0
    for a,b in sorted(spans):
        if a>end:break
        end=max(end,b)
    if end<len(row['content']):raise ProtocolError('Judge must read complete controller output inventory')
    ready=v['collection_status']=='complete' and v['evaluation_inputs_available']
    missing=v['missing_outputs'];rendered=[m for m in missing if m['role']=='rendered_artifact']
    has_image=any(r['origin']=='rendered_artifact' for r in session.records.values())
    substitute={}
    if ready and rendered and all(m['reason']=='solver_not_produced' for m in rendered) and not has_image:
        substitute={'rendered_artifact':refs}
    all_absent=ready and not v['observed_files'] and set(m['requirement'] for m in missing)==set(v['expected_outputs']) and all(m['reason']=='solver_not_produced' for m in missing)
    return substitute,all_absent


def validate_native_result(task_type,response,session,*,rubric_definition=None,absence_policy=None):
    if not isinstance(response,dict) or set(response)!={'judgment','feedback'}:raise ProtocolError('Expected same-turn judgment and feedback')
    substitutes,all_absent=(absence_policy or _absence_policy)(session)
    if all_absent and response['judgment'].get('status')=='material_failure':
        raise ProtocolError('Confirmed missing solver outputs are not material failure')
    scored=validate_judgment(task_type,response['judgment'],session,coverage_receipts=list(session.receipts),role_substitutions=substitutes)
    public=EvidenceSession(list(session.records.values()),public_only=True,max_text_chars=session.max_text_chars)
    public.receipts={k:v for k,v in session.receipts.items() if v['evidence_id'] in public.records}
    public.images_delivered=session.images_delivered.intersection(public.receipts)
    feedback=validate_feedback(response['feedback'],public)
    used_rubric=rubric_definition or native_rubric(task_type)
    return {**scored,**feedback,'judge_protocol_version':used_rubric['native_version'],'native_rubric_hash':digest(used_rubric),
            'validator_version':'native-output-absence-v2.4',
            'same_turn_feedback':True,'formal_scientific_score':False,'acceptance_status':'awaiting_manual_trajectory_and_semantic_feedback_review'}


def claude_output_schema(task_type):
    """Structural mirror of validate_judgment/validate_feedback.

    The provider channel enforces shape only; receipts, evidence roles, scored-vs-failure
    consistency and all semantics stay with the controller validators.
    """
    from .judging import STATUSES,CHECK_STATES
    from .scoring import DIMENSIONS
    text={'type':'string','minLength':1}
    refs={'type':'array','items':{'type':'string'}}
    dims=list(DIMENSIONS[task_type])
    entry={'type':'object','additionalProperties':False,'required':['score','rationale','refs'],
           'properties':{'score':{'type':'integer','minimum':0,'maximum':4},'rationale':text,'refs':refs}}
    judgment={'type':'object','additionalProperties':False,
              'required':['status','dimensions','checks','serious_issues','uncertainty','failure_reason'],
              'properties':{
                  'status':{'type':'string','enum':sorted(STATUSES)},
                  'dimensions':{'type':'object','additionalProperties':False,'properties':{d:entry for d in dims}},
                  'checks':{'type':'array','items':{'type':'object','additionalProperties':False,
                            'required':['check_id','state','rationale','refs'],
                            'properties':{'check_id':text,'state':{'type':'string','enum':sorted(CHECK_STATES)},'rationale':text,'refs':refs}}},
                  'serious_issues':{'type':'array','items':{'type':'object','additionalProperties':False,
                            'required':['issue','affected_dimensions','refs'],
                            'properties':{'issue':text,'affected_dimensions':{'type':'array','minItems':1,'items':{'type':'string','enum':dims}},'refs':refs}}},
                  'uncertainty':{'type':'array','items':{'type':'string'}},
                  'failure_reason':{'anyOf':[text,{'type':'null'}]}}}
    feedback={'type':'object','additionalProperties':False,'required':['issues','limitations'],
              'properties':{
                  'issues':{'type':'array','items':{'type':'object','additionalProperties':False,
                            'required':['observation','refs','affected_requirement','improvement_concern','root_cause'],
                            'properties':{'observation':text,'refs':refs,'affected_requirement':text,'improvement_concern':text,
                                          'root_cause':{'type':'object','additionalProperties':False,'required':['status','explanation'],
                                                        'properties':{'status':{'type':'string','enum':['unknown','hypothesis']},'explanation':text}}}}},
                  'limitations':{'type':'array','items':{'type':'string'}}}}
    return {'type':'object','additionalProperties':False,'required':['judgment','feedback'],
            'properties':{'judgment':judgment,'feedback':feedback}}


def downscaled_deliveries(events,records,state,missing):
    """For receipts without an exact byte match: is a delivered stream image a faithful downscale?"""
    import base64
    from .image_views import downscaled_match
    delivered=[]
    for e in events:
        if e.get('type')=='user' and isinstance(e.get('message',{}).get('content'),list):
            for b in e['message']['content']:
                if b.get('type')=='tool_result' and isinstance(b.get('content'),list):
                    delivered+= [x['source']['data'] for x in b['content'] if x.get('type')=='image' and (x.get('source') or {}).get('type')=='base64']
    by_id={r['evidence_id']:r for r in records}
    receipts={ev['receipt_id']:ev['arguments'].get('evidence_id') for ev in state.get('tool_events',[]) if ev.get('image_returned_as_mcp_content')}
    found={}
    for receipt in missing:
        record=by_id.get(receipts.get(receipt))
        if record is None:continue
        original=base64.b64decode(record['content'])
        for data in delivered:
            match=downscaled_match(original,base64.b64decode(data))
            if match['faithful_downscale']:
                found[receipt]=match;break
    return found


def verify_stream_image_delivery(parsed,records,state):
    """Image receipts whose exact bytes appear in a tool_result of the exact stream.

    Evidence of what the CLI placed in the model turn; CLI-side resizing before
    the API request is not excluded, so pixel-level legibility claims still need review.
    """
    by_id={r['evidence_id']:r for r in records}
    delivered={i['content_sha256'] for t in parsed['tool_results'] for i in t['images']}
    verified,missing=[],[]
    for event in state.get('tool_events',[]):
        if event.get('image_returned_as_mcp_content'):
            record=by_id.get(event['arguments'].get('evidence_id'))
            (verified if record is not None and record['sha256'] in delivered else missing).append(event['receipt_id'])
    return sorted(set(verified)),sorted(set(missing))

