from pathlib import Path
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import math
import shutil

from langchain_core.documents import Document
import pymupdf
import pytesseract
from PIL import Image


TESSERACT_CMD = os.getenv("TESSERACT_CMD")

if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
else:
    default_tesseract = Path(
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )

    if default_tesseract.exists():
        pytesseract.pytesseract.tesseract_cmd = str(
            default_tesseract
        )
    elif shutil.which("tesseract"):
        pytesseract.pytesseract.tesseract_cmd = (
            shutil.which("tesseract")
        )


os.environ["OMP_THREAD_LIMIT"] = "1"

CACHE_DIR = Path(".ocr_cache")
MAX_WORKERS = 4


def get_file_hash(pdf_path):
    sha256 = hashlib.sha256()

    with open(pdf_path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def process_ocr_batch(pdf_path, page_numbers):
    results = {}
    pdf = pymupdf.open(str(pdf_path))

    try:
        for page_number in page_numbers:
            try:
                page = pdf[page_number - 1]

                pixmap = page.get_pixmap(
                    dpi=150,
                    colorspace=pymupdf.csGRAY,
                    alpha=False
                )

                image_bytes = pixmap.tobytes("png")

                with BytesIO(image_bytes) as image_buffer:
                    with Image.open(image_buffer) as image:
                        text = pytesseract.image_to_string(
                            image,
                            lang="eng",
                            config="--oem 3 --psm 6"
                        ).strip()

                results[page_number] = text

            except Exception as error:
                results[page_number] = {
                    "error": str(error)
                }

    finally:
        pdf.close()

    return results


def load_pdfs(
    directory="documents",
    selected_files=None,
    progress_callback=None
):
    documents_path = Path(directory)

    if not documents_path.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    pdf_files = (
        [documents_path / name for name in selected_files]
        if selected_files
        else list(documents_path.glob("*.pdf"))
    )

    if not pdf_files:
        raise ValueError(
            "No PDF files selected or found."
        )

    CACHE_DIR.mkdir(exist_ok=True)

    all_documents = []
    errors = []

    for pdf_file in pdf_files:

        if not pdf_file.is_file():
            errors.append(
                f"{pdf_file.name}: File does not exist."
            )
            continue

        if pdf_file.suffix.lower() != ".pdf":
            errors.append(
                f"{pdf_file.name}: Unsupported file format."
            )
            continue

        if pdf_file.stat().st_size == 0:
            errors.append(
                f"{pdf_file.name}: Empty file."
            )
            continue

        try:
            file_hash = get_file_hash(pdf_file)
            cache_file = CACHE_DIR / f"{file_hash}.json"

            cached_pages = {}

            if cache_file.exists():
                try:
                    with open(
                        cache_file,
                        "r",
                        encoding="utf-8"
                    ) as file:
                        loaded_cache = json.load(file)

                    if isinstance(loaded_cache, dict):
                        cached_pages = loaded_cache

                except (json.JSONDecodeError, OSError):
                    cached_pages = {}

            try:
                pdf = pymupdf.open(str(pdf_file))

            except Exception as error:
                errors.append(
                    f"{pdf_file.name}: Unable to open PDF. "
                    f"The file may be corrupted. Details: {error}"
                )
                continue

            page_texts = {}
            ocr_pages = []
            cache_hits = 0

            try:
                if pdf.is_encrypted:
                    errors.append(
                        f"{pdf_file.name}: Password-protected PDFs "
                        "are not supported."
                    )
                    continue

                total_pages = len(pdf)

                if total_pages == 0:
                    errors.append(
                        f"{pdf_file.name}: PDF contains no pages."
                    )
                    continue

                if progress_callback:
                    progress_callback(
                        0,
                        total_pages,
                        pdf_file.name,
                        "Reading PDF pages..."
                    )

                for page_number, page in enumerate(
                    pdf,
                    start=1
                ):

                    page_key = str(page_number)

                    cached_text = cached_pages.get(page_key)

                    if isinstance(cached_text, str):
                        page_texts[page_number] = cached_text
                        cache_hits += 1

                    else:
                        text = page.get_text("text").strip()

                        if text:
                            page_texts[page_number] = text
                        else:
                            ocr_pages.append(page_number)

                    if page_number not in ocr_pages:
                        if progress_callback:
                            progress_callback(
                                page_number,
                                total_pages,
                                pdf_file.name,
                                "Extracting existing text..."
                            )

            except Exception as error:
                errors.append(
                    f"{pdf_file.name}: PDF extraction failed. "
                    f"Details: {error}"
                )
                continue

            finally:
                pdf.close()

            ocr_count = len(ocr_pages)
            completed_pages = total_pages - ocr_count

            if ocr_pages:

                batch_size = math.ceil(
                    len(ocr_pages) / MAX_WORKERS
                )

                batches = [
                    ocr_pages[i:i + batch_size]
                    for i in range(
                        0,
                        len(ocr_pages),
                        batch_size
                    )
                ]

                with ThreadPoolExecutor(
                    max_workers=MAX_WORKERS
                ) as executor:

                    futures = [
                        executor.submit(
                            process_ocr_batch,
                            pdf_file,
                            batch
                        )
                        for batch in batches
                    ]

                    for future in as_completed(futures):

                        try:
                            results = future.result()

                        except Exception as error:
                            errors.append(
                                f"{pdf_file.name}: OCR batch failed. "
                                f"Details: {error}"
                            )
                            continue

                        for page_number, text in results.items():

                            completed_pages += 1

                            if isinstance(text, dict):
                                errors.append(
                                    f"{pdf_file.name}, page "
                                    f"{page_number}: OCR failed. "
                                    f"{text['error']}"
                                )
                                continue

                            page_texts[page_number] = text

                            if progress_callback:
                                progress_callback(
                                    completed_pages,
                                    total_pages,
                                    pdf_file.name,
                                    "Performing OCR..."
                                )

            for page_number, text in page_texts.items():

                cached_pages[str(page_number)] = text

                if text:
                    all_documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": pdf_file.name,
                                "page": page_number
                            }
                        )
                    )

            valid_cache = {
                key: value
                for key, value in cached_pages.items()
                if (
                    key.isdigit()
                    and 1 <= int(key) <= total_pages
                    and isinstance(value, str)
                )
            }

            temp_cache_file = cache_file.with_suffix(".tmp")

            with open(
                temp_cache_file,
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(
                    valid_cache,
                    file,
                    ensure_ascii=False
                )

            os.replace(
                temp_cache_file,
                cache_file
            )

            if progress_callback:
                progress_callback(
                    total_pages,
                    total_pages,
                    pdf_file.name,
                    "Completed!"
                )

            readable_pages = sum(
                1
                for text in page_texts.values()
                if text
            )

            print(
                f"Loaded: {pdf_file.name} | "
                f"Pages: {total_pages} | "
                f"Readable: {readable_pages} | "
                f"OCR: {ocr_count} | "
                f"Cache hits: {cache_hits}"
            )

            if readable_pages == 0:
                errors.append(
                    f"{pdf_file.name}: No readable text found."
                )

        except Exception as error:
            errors.append(
                f"{pdf_file.name}: Processing failed. "
                f"Details: {error}"
            )

    return all_documents, errors