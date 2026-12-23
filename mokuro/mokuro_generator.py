from json import JSONDecodeError

from loguru import logger
from tqdm import tqdm

from mokuro import __version__
from mokuro.manga_page_ocr import MangaPageOcr
from mokuro.review_page import write_review_page
from mokuro.utils import dump_json, load_json
from mokuro.validation import apply_corrections, list_corrections
from mokuro.volume import Volume


class MokuroGenerator:
    def __init__(
        self,
        pretrained_model_name_or_path="kha-white/manga-ocr-base",
        force_cpu=False,
        disable_ocr=False,
        corrector=None,
        **kwargs,
    ):
        self.pretrained_model_name_or_path = pretrained_model_name_or_path
        self.force_cpu = force_cpu
        self.disable_ocr = disable_ocr
        self.corrector = corrector
        self.kwargs = kwargs
        self.mpocr = None

    def init_models(self):
        if self.mpocr is None:
            self.mpocr = MangaPageOcr(
                self.pretrained_model_name_or_path,
                force_cpu=self.force_cpu,
                disable_ocr=self.disable_ocr,
                **self.kwargs,
            )

    def process_volume(self, volume: Volume, ignore_errors=False, no_cache=False):
        volume.path_ocr_cache.mkdir(parents=True, exist_ok=True)

        if volume.mokuro_data is not None:
            for page in volume.mokuro_data["pages"]:
                json_path = (volume.path_ocr_cache / page["img_path"]).with_suffix(".json")
                if json_path.is_file():
                    continue
                json_path.parent.mkdir(parents=True, exist_ok=True)
                page = page.copy()
                page.pop("img_path")
                dump_json(page, json_path)

        img_paths = volume.get_img_paths()
        previous_pages = []

        for img_path_rel in tqdm(img_paths.values(), desc="Processing pages..."):
            try:
                json_path = (volume.path_ocr_cache / img_path_rel).with_suffix(".json")

                try:
                    load_json(json_path)
                    already_processed = True
                except (FileNotFoundError, JSONDecodeError, UnicodeDecodeError):
                    already_processed = False

                if no_cache or not already_processed:
                    self.init_models()
                    result = self.mpocr(volume.path_in / img_path_rel)
                    json_path.parent.mkdir(parents=True, exist_ok=True)
                    dump_json(result, json_path)

                if self.corrector is not None:
                    page = self._validate_page(volume.path_in, img_path_rel, json_path, previous_pages)
                    previous_pages.append(page)
            except Exception as e:
                if ignore_errors:
                    logger.error(e)
                else:
                    raise e

        # the .mokuro file first, so a failing report never costs the main output
        self.generate_mokuro_file(volume, ignore_errors=ignore_errors)
        if self.corrector is not None:
            self.write_corrections_report(volume, ignore_errors=ignore_errors)

    def _validate_page(self, path_in, img_path_rel, json_path, previous_pages):
        page = load_json(json_path)
        img_path = path_in / img_path_rel

        # each validation costs money, so don't repeat it, and don't send pages without text
        if "ai_validation" not in page:
            corrections = self.corrector(img_path, page, previous_pages) if page["blocks"] else []
            page = apply_corrections(page, corrections, self.corrector.model)
            dump_json(page, json_path)
            for correction in list_corrections(page):
                logger.info(f"{img_path_rel.as_posix()}: corrected {correction['ocr']} → {correction['corrected']}")

        return page

    @staticmethod
    def write_corrections_report(volume: Volume, ignore_errors=False):
        # built from the saved pages, so it also covers pages validated in earlier runs
        json_paths = volume.get_json_paths()
        img_paths = volume.get_img_paths()

        # counted from images, so a page that failed OCR shows up as not checked
        out = {"volume": volume.name, "pages": len(img_paths), "pages_checked": 0, "corrections": []}

        for key, json_path_rel in json_paths.items():
            try:
                page = load_json(volume.path_ocr_cache / json_path_rel)
                if "ai_validation" not in page:
                    continue
                img_path = str(img_paths[key]).replace("\\", "/")
                model = page["ai_validation"]["model"]
                corrections = [
                    {"page": img_path, **correction, "model": model} for correction in list_corrections(page)
                ]
                # counted only once the page is fully read, so a page left out of the report isn't claimed as checked
                out["pages_checked"] += 1
                out["corrections"].extend(corrections)
            except Exception as e:
                if ignore_errors:
                    logger.error(e)
                else:
                    raise

        dump_json(out, volume.path_ai_corrections)
        logger.info(
            f"{len(out['corrections'])} AI corrections on {out['pages_checked']}/{out['pages']} checked pages, "
            f"listed in {volume.path_ai_corrections}"
        )

        try:
            write_review_page(out, volume.path_in, volume.path_ai_review)
        except Exception as e:
            if ignore_errors:
                logger.error(e)
                return
            raise
        logger.info(f"To check each correction against the image, open {volume.path_ai_review} in a browser")

    @staticmethod
    def generate_mokuro_file(volume: Volume, ignore_errors=False):
        json_paths = volume.get_json_paths()
        img_paths = volume.get_img_paths()

        out = {
            "version": __version__,
            "title": volume.title.name,
            "title_uuid": volume.title.uuid,
            "volume": volume.name,
            "volume_uuid": volume.uuid,
            "pages": [],
        }

        for key, json_path_rel in json_paths.items():
            try:
                img_path_rel = img_paths[key]
                page_json = load_json(volume.path_ocr_cache / json_path_rel)
                page_json["img_path"] = str(img_path_rel).replace("\\", "/")
                out["pages"].append(page_json)
            except Exception as e:
                if ignore_errors:
                    logger.error(e)
                else:
                    raise e

        dump_json(out, volume.path_mokuro)
