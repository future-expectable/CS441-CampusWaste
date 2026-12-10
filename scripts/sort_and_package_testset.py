"""Sort real-world UIUC campus test photos by arbitrated labels and package Colab-compatible test.zip."""

import argparse
import os
import re
import shutil
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

CLASS_MAP = {
    "R": "Recycle",
    "C": "Compost",
    "L": "Landfill",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic"}


def read_final_labels(xlsx_path):
    """Parse item IDs (1-80) and final arbitrated labels (R/C/L) from an Excel workbook."""
    with zipfile.ZipFile(xlsx_path, "r") as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in root.findall("s:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))

        sheets = [
            n
            for n in sorted(z.namelist())
            if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        ]
        root = ET.fromstring(z.read(sheets[0]))
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        rows = root.findall(".//s:row", ns)

        parsed = []
        for r in rows:
            row_dict = {}
            for c in r.findall("s:c", ns):
                ref = "".join(ch for ch in c.attrib.get("r", "") if ch.isalpha())
                t = c.attrib.get("t")
                v = c.find("s:v", ns)
                is_el = c.find("s:is", ns)
                val = ""
                if v is not None and v.text is not None:
                    val = shared[int(v.text)] if t == "s" else v.text
                elif is_el is not None:
                    val = "".join(x.text or "" for x in is_el.findall(".//s:t", ns))
                row_dict[ref] = val.strip()
            parsed.append(row_dict)

        labels = {}
        # Column A: item_id, Column D: final arbitrated label (R / C / L)
        for r in parsed[1:]:
            if "A" in r and r["A"]:
                num = int(float(r["A"]))
                cls = r.get("D", "").strip().upper()
                if cls not in CLASS_MAP:
                    raise ValueError(f"Unexpected class '{cls}' for item {num}")
                labels[num] = CLASS_MAP[cls]
        return labels


def sort_and_package(zip_src, xlsx_src, test_dir, test_zip):
    labels = read_final_labels(xlsx_src)
    print(f"Loaded {len(labels)} arbitrated item labels: {dict(Counter(labels.values()))}")

    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
    for cls_name in ("Compost", "Landfill", "Recycle"):
        os.makedirs(os.path.join(test_dir, cls_name), exist_ok=True)

    matched_by_class = Counter()
    groups_by_class = defaultdict(set)
    unmatched = []

    with zipfile.ZipFile(zip_src, "r") as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            parts = name.split("/")
            if any(p == "__MACOSX" or p.startswith("._") or p == ".DS_Store" for p in parts):
                continue

            fname = parts[-1]
            ext = os.path.splitext(fname)[1].lower()
            if ext not in IMAGE_EXTS:
                continue

            item_num = None
            for p in reversed(parts[:-1]):
                m = re.search(r"item[_\-]?(\d+)", p, re.IGNORECASE)
                if m:
                    item_num = int(m.group(1))
                    break

            if item_num is None or item_num not in labels:
                unmatched.append(name)
                continue

            cls_name = labels[item_num]
            out_path = os.path.join(test_dir, cls_name, f"item{item_num:02d}_{fname}")
            with z.open(info, "r") as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst)

            matched_by_class[cls_name] += 1
            groups_by_class[cls_name].add(item_num)

    print("Sorting Summary:")
    for cls_name in ("Landfill", "Recycle", "Compost"):
        print(f"  test/{cls_name}: {matched_by_class[cls_name]} images ({len(groups_by_class[cls_name])} groups)")
    print(f"  Unmatched: {len(unmatched)}")

    # Create Colab-compatible zip archive using POSIX forward slashes
    if os.path.exists(test_zip):
        os.remove(test_zip)
    with zipfile.ZipFile(test_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for cls_name in ("Compost", "Landfill", "Recycle"):
            cls_dir = os.path.join(test_dir, cls_name)
            for fname in sorted(os.listdir(cls_dir)):
                full_path = os.path.join(cls_dir, fname)
                if os.path.isfile(full_path):
                    zout.write(full_path, arcname=f"test/{cls_name}/{fname}")

    print(f"Successfully packaged {test_zip} with POSIX forward-slash paths.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sort UIUC test set and package test.zip.")
    parser.add_argument("--zip", required=True, help="Path to raw test image zip archive")
    parser.add_argument("--xlsx", required=True, help="Path to arbitrated labels Excel file")
    parser.add_argument("--out-dir", default="./test", help="Output sorted test directory")
    parser.add_argument("--out-zip", default="./test.zip", help="Output Colab-compatible zip path")
    args = parser.parse_args()
    sort_and_package(args.zip, args.xlsx, args.out_dir, args.out_zip)
