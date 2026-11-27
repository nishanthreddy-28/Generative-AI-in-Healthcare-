"""Validate attachments before replacing any active conversation records."""
from pathlib import Path
import hashlib
from .documents import extract_document, DocumentError
from .cgm import read_cgm_upload


def prepare_uploads(files, *, research_enabled=True):
    if not files or len(files) > 5 or sum(len(f['data']) for f in files) > 20 * 1024 * 1024:
        raise DocumentError('Attach up to five files, with 20 MB total.')
    documents, sensor, originals = [], None, {}
    digests = set()
    for file in files:
        digest = hashlib.sha256(file['data']).hexdigest()
        if digest in digests:
            raise DocumentError('Remove duplicate attachments.')
        digests.add(digest)
        if Path(file['name']).suffix.lower() == '.csv':
            if not research_enabled:
                raise DocumentError('Glucose simulation is disabled in this deployment.')
            if sensor is not None:
                raise DocumentError('Attach one glucose-monitor CSV at a time.')
            daily, quality = read_cgm_upload(file['data'])
            sensor = {'daily': daily, 'quality': quality, 'digest': digest}
            originals[digest] = {'name': Path(file['name']).name, 'data': file['data']}
        else:
            label = f'Report {len(documents)+1}'
            try:
                document = extract_document(file['data'], file['name'], label).to_dict()
            except DocumentError as exc:
                if not str(exc).startswith(('No readable text was found', 'Local OCR could not read', 'Local OCR timed out')):
                    raise
                # Valid file, failed transcription: retain the original so the
                # user can see it and correct text, without accepting empty facts.
                document = {'label': label, 'name': Path(file['name']).name, 'digest': digest,
                            'pages': [{'page': 1, 'text': ''}], 'method': 'OCR failed',
                            'warnings': [str(exc)], 'extraction_error': True}
            documents.append(document)
            originals[digest] = {'name': Path(file['name']).name, 'data': file['data'], 'page_count': len(document['pages'])}
    return {'documents': documents, 'sensor': sensor, 'names': [f['name'] for f in files], 'originals': originals}
