"""Bounded original-page previews, rendered locally and retained only in-session."""
from pathlib import Path
import shutil
import tempfile
from .documents import DocumentError, _run


def render_preview(data, name, page=1):
    extension = Path(name).suffix.lower()
    if extension in {'.png', '.jpg', '.jpeg'}:
        return data
    if extension != '.pdf':
        return None
    if not isinstance(page, int) or not 1 <= page <= 20:
        raise DocumentError('Choose a valid preview page.')
    renderer = shutil.which('pdftoppm')
    if not renderer:
        raise DocumentError('PDF page preview needs the local Poppler renderer. You can still review the extracted text or download the original.')
    with tempfile.TemporaryDirectory(prefix='clinicagen_preview_') as folder:
        source = Path(folder) / 'original.pdf'
        target = Path(folder) / 'preview'
        source.write_bytes(data)
        _run([renderer, '-f', str(page), '-l', str(page), '-scale-to', '1400', '-png', '-singlefile', str(source), str(target)])
        image = target.with_suffix('.png')
        if not image.is_file():
            raise DocumentError('This page could not be previewed. Try the original PDF or a clearer image.')
        return image.read_bytes()
