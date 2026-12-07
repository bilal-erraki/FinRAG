from dataclasses import dataclass
from hashlib import file_digest
import json
import logging
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import pymupdf


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceDocument:
    filename: str
    document: str
    company: str
    year: int
    source_url: str
    publisher_url: str
    sha256: str


@dataclass(frozen=True)
class DocumentPage:
    source: SourceDocument
    page: int
    text: str

    @property
    def has_text(self) -> bool:
        return bool(self.text)


def load_sources(raw_dir: Path) -> list[SourceDocument]:
    manifest = raw_dir / "sources.json"
    sources = [SourceDocument(**item) for item in json.loads(manifest.read_text(encoding="utf-8"))]
    names = {source.filename for source in sources}
    if not sources or len(names) != len(sources):
        raise ValueError(f"Le manifeste doit lister des fichiers PDF distincts : {manifest}")
    if any(Path(name).name != name or Path(name).suffix.lower() != ".pdf" for name in names):
        raise ValueError("Le manifeste doit contenir des noms de fichiers PDF sans chemin.")
    return sources


def _verify_pdf(path: Path, source: SourceDocument) -> None:
    with path.open("rb") as file:
        if file.read(5) != b"%PDF-":
            raise ValueError(f"Le fichier n'est pas un PDF : {source.filename}")
        file.seek(0)
        digest = file_digest(file, "sha256").hexdigest()
    if digest != source.sha256:
        raise ValueError(f"Le SHA-256 de {source.filename} diffère de celui du manifeste.")


def ensure_pdf(source: SourceDocument, raw_dir: Path, *, download: bool = False) -> Path:
    path = raw_dir / source.filename
    if path.is_file():
        _verify_pdf(path, source)
        return path
    if not download:
        raise FileNotFoundError(f"PDF manquant : {path}. Utilisez --download ou {source.source_url}")

    logger.info("Téléchargement de %s", source.document)
    request = Request(source.source_url, headers={"User-Agent": "FinRAG/0.2"})
    with NamedTemporaryFile(dir=raw_dir, suffix=".part", delete=False) as temp_file:
        temp_path = Path(temp_file.name)
    try:
        with urlopen(request, timeout=60) as response, temp_path.open("wb") as target:
            copyfileobj(response, target)
        _verify_pdf(temp_path, source)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path


def clean_text(text: str) -> str:
    text = text.translate(str.maketrans({"\u00a0": " ", "\u202f": " ", "\u00ad": "", "\u200b": ""}))
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_page_text(text: str, source: SourceDocument) -> str:
    lines = clean_text(text).split("\n")
    if lines[0].casefold() == f"Table of Contents {source.company}".casefold():
        lines = lines[1:]
    footer = rf"{re.escape(source.company)} \| {source.year} Form 10-K \| \d+"
    if lines and re.fullmatch(footer, lines[-1], re.IGNORECASE):
        lines.pop()
    return "\n".join(lines).strip()


def load_pages(path: Path, source: SourceDocument) -> list[DocumentPage]:
    pages = []
    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError(f"PDF protégé par mot de passe : {path}")
        for page_number, page in enumerate(pdf, start=1):
            text = clean_page_text(page.get_text("text", sort=True), source)
            if sum(char.isalnum() for char in text) < 12:
                logger.warning("%s, page PDF %d : texte exploitable insuffisant", source.filename, page_number)
                text = ""
            pages.append(DocumentPage(source=source, page=page_number, text=text))
    return pages
