"""Automatic local intake; never represents extraction as human-reviewed."""
from .analysis import build_analysis
from .upload_review import assess_document


def analyze_upload(staged, knowledge):
    documents = staged['documents']
    if not documents:
        return None
    analysis = build_analysis(documents, knowledge)
    for document in documents:
        scope = assess_document(document, analysis['findings'], analysis['clinical_events'])
        if not scope['accepted']:
            raise ValueError(f"{document['name']}: {scope['message']}")
    uncertain = [f for f in analysis['findings'] if f['status'] in {'Needs review', 'Uncertain'}]
    if uncertain:
        raise ValueError('Some laboratory values or units could not be read reliably. Upload the original PDF or a clearer copy. No results were substituted.')
    analysis['automatically_validated'] = True
    analysis['review_status'] = 'Automatically extracted; not checked by a person'
    return analysis
