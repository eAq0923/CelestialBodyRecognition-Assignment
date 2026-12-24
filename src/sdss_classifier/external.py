from __future__ import annotations
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from urllib.parse import urlencode
import requests
from PIL import Image
from .data import CLASSES, load_data, unique_objects
from .io import write_json, sha256, utc_now

IMAGE_ENDPOINT = "https://skyserver.sdss.org/dr18/SkyServerWS/ImgCutout/getjpeg"
REFERENCES = [
    {"title": "Kaggle - Sloan Digital Sky Survey DR18 Dataset", "url": "https://www.kaggle.com/datasets/diraf0/sloan-digital-sky-survey-dr18"},
    {"title": "SDSS - Magnitudes / Petrosian photometry", "url": "https://www.sdss4.org/dr17/algorithms/magnitudes/"},
    {"title": "SDSS - Measures of flux and magnitude", "url": "https://www.sdss4.org/dr17/algorithms/fluxcal/"},
    {"title": "SDSS SkyServer - Web service APIs", "url": "https://skyserver.sdss.org/dr18/en/help/docs/api.aspx"},
    {"title": "SDSS - Data use and acknowledgement", "url": "https://www.sdss4.org/collaboration/citing-sdss/"},
    {"title": "PyTorch - CrossEntropyLoss", "url": "https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html"},
    {"title": "scikit-learn - Common pitfalls: data leakage", "url": "https://scikit-learn.org/stable/common_pitfalls.html"},
]


def fetch_images(data_path, per_class=3, output="data/external", figures="results/figures"):
    from .analysis import style, save, COLORS
    import matplotlib.pyplot as plt
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    Path(figures).mkdir(parents=True, exist_ok=True)
    frame = unique_objects(load_data(data_path))
    chosen = []
    for label in CLASSES:
        # Fixed, model-independent sampling; no external catalogue labels fetched.
        part = frame[(frame["class"] == label) & frame["r"].between(14, 18.5)].sample(per_class, random_state=42)
        chosen.extend(part.to_dict("records"))

    def retrieve(row):
        name = f"{row['class']}_{row['source_row']}.jpg"
        path = out/name
        params = {"ra": row["ra"], "dec": row["dec"], "scale": 0.4, "width": 256, "height": 256}
        url = IMAGE_ENDPOINT + "?" + urlencode(params)
        record = {"source_row": row["source_row"], "local_label": row["class"], "ra": row["ra"], "dec": row["dec"],
            "url": url, "file": str(path), "requested_at_utc": utc_now(), "scale_arcsec_per_pixel": 0.4}
        try:
            if not path.exists():
                response = requests.get(url, timeout=(10, 45))
                response.raise_for_status()
                image = Image.open(BytesIO(response.content))
                if image.format != "JPEG" or image.size != (256, 256):
                    raise ValueError("Unexpected SkyServer image format / dimensions")
                image.verify()
                path.write_bytes(response.content)
            with Image.open(path) as image:
                image.verify()
            record.update(status="ok", sha256=sha256(path), bytes=path.stat().st_size)
        except (requests.RequestException, OSError, ValueError) as exc:
            record.update(status="failed", error=str(exc))
        return record

    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(retrieve, chosen))
    write_json(out/"manifest.json", {"purpose": "Qualitative visual exploration only; images are not model inputs in the reported experiments.",
        "selection": "Three fixed random objects per local class, 14 <= r <= 18.5; random_state=42", "records": records})
    # Also keep a small tracked record separate from ignored downloaded files.
    write_json("results/external_sources.json", {"records": records, "references": REFERENCES})
    style()
    fig, axes = plt.subplots(3, per_class, figsize=(3.0*per_class, 8.2), squeeze=False, constrained_layout=True)
    for ax, record in zip(axes.flat, records):
        if record["status"] == "ok":
            ax.imshow(Image.open(record["file"]))
        else:
            ax.text(0.5,0.5,"Download unavailable",ha="center",va="center",transform=ax.transAxes)
        ax.set_title(f"{record['local_label']} | source row {record['source_row']}\nRA {record['ra']:.5f}, Dec {record['dec']:.5f}", fontsize=9, color=COLORS[record["local_label"]])
        ax.axis("off")
    fig.suptitle("Real SDSS cutouts - labels from the assignment CSV", fontsize=13)
    save(fig, Path(figures)/"sdss_cutouts.png")
    return records
