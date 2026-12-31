"""Build a reproducible Chrome Web Store ZIP using only the standard library."""
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "extension"
FILES = """
manifest.json background.js content.js engine.js model.js recent.js
base.css ui.js popup.html popup.css popup.js dashboard.html dashboard.css
dashboard.js dashboard-data.js checkin.js privacy.html
assets/lake.webp assets/icons.svg assets/lora.woff2 assets/sans.woff2
assets/DM-Sans-LICENSE.txt assets/Lora-LICENSE.txt assets/Lucide-LICENSE.txt
assets/VADER-LICENSE.txt assets/NLTK-LICENSE.txt assets/scikit-learn-LICENSE.txt
assets/NOTICE.txt
""".split()


def build():
    manifest = json.loads((EXT / "manifest.json").read_text(encoding="utf8"))
    if manifest["manifest_version"] != 3 or len(manifest["description"]) > 132:
        raise ValueError("Check manifest version and description")
    if manifest.get("content_scripts") or manifest.get("host_permissions"):
        raise ValueError("Review page access and privacy disclosures before packaging")
    paths = sorted(FILES + list(manifest["icons"].values()))
    output = ROOT / "dist" / f"Cadence-{manifest['version']}.zip"
    output.parent.mkdir(exist_ok=True)
    data = {}
    for name in paths:
        path = (EXT / name).resolve()
        if not path.is_relative_to(EXT):
            raise ValueError(name)
        data[name] = path.read_bytes()
    with ZipFile(output, "w") as archive:
        for name in paths:
            archive.writestr(ZipInfo(name), data[name], compress_type=ZIP_DEFLATED)
    with ZipFile(output) as archive:
        if archive.testzip() or archive.namelist() != paths:
            raise ValueError("Archive verification failed")
    print(output)


if __name__ == "__main__":
    build()
