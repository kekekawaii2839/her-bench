"""Public projection of a judged run's evidence for the builder: public records and receipts only."""
from pathlib import Path
import base64

from .io import ProtocolError, contained, digest, file_hash, write_json
from .judging import EvidenceSession


def manifest(root):
    root = Path(root).resolve(strict=True)
    return [{'path':p.relative_to(root).as_posix(), 'sha256':file_hash(contained(root,p.relative_to(root).as_posix(),must_exist=True))}
            for p in sorted(root.rglob('*')) if p.is_file()]


def project_public_evidence(records, state, destination):
    """Public-tag AND origin whitelist; never copy judgment or private checks.

    Semantic safety of the public projection remains an explicit review gate.
    Complete records are available, not automatically read by the builder.
    """
    destination=Path(destination).resolve()
    if destination.exists():raise ProtocolError('Fresh public projection required')
    EvidenceSession(records)  # Validate immutable content hashes and identities.
    destination.mkdir(parents=True)
    index=[]; public={}
    allowed={'task','submission','platform_trace','reference','rendered_artifact','program_check'}
    for row in records:
        if row['visibility']!='public' or row['origin'] not in allowed:continue
        key=row['evidence_id']; stem=digest(key)
        suffix={ 'text/plain':'.txt','image/png':'.png','image/jpeg':'.jpg'}[row['media_type']]
        name='records/'+stem+suffix; target=destination/name;target.parent.mkdir(exist_ok=True)
        data=row['content'].encode('utf-8') if row['media_type']=='text/plain' else base64.b64decode(row['content'],validate=True)
        target.write_bytes(data)
        index.append({'evidence_id':key,'path':name,'sha256':file_hash(target),
                      'origin':row['origin'],'visibility':'public','media_type':row['media_type'],'content_sha256':row['sha256']})
        public[key]=row
    receipts={}
    for rid, meta in state.get('receipts',{}).items():
        key=meta['evidence_id']
        if key not in public:continue
        row=public[key]
        if meta['source_sha256']!=row['sha256']:raise ProtocolError('Public receipt source mismatch')
        if row['media_type']=='text/plain':
            if 'start_char' in meta:
                content=row['content'][meta['start_char']:meta['end_char']]
            else:
                lines=row['content'].splitlines()
                content='\n'.join(f'{i+1}: {lines[i]}' for i in range(meta['start_line']-1,meta['end_line']))
            if digest({**meta,'content':content})!=rid:raise ProtocolError('Public receipt hash mismatch')
            receipts[rid]={**meta,'content':content}
        else:
            if digest({**meta,'content':row['content']})!=rid:raise ProtocolError('Public image receipt mismatch')
            receipts[rid]={**meta,'content_location':'See indexed image; receipt alone does not attest model pixel delivery.'}
    write_json(destination/'receipts.json',receipts,exclusive=True)
    write_json(destination/'index.json',{'schema_version':'public-evidence-projection-1','records':index,
        'receipts_path':'receipts.json','receipts':{k:{x:y for x,y in v.items() if x!='content'} for k,v in receipts.items()},
        'scope':'Public execution evidence and public judge-read receipt excerpts only. No private records, judge rationale, score, or review. Public program checks remain subject to projection semantic review. Availability is not inspected coverage.'},exclusive=True)
    files=manifest(destination)
    return {'root':str(destination),'files':files,'index_path':'index.json','manifest_hash':digest(files)}
