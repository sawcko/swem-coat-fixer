
import argparse
import functools
import io
import json
import os
import random
import re
import secrets
import sys
import threading
import time
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import numpy as np
from PIL import Image

if getattr(sys, "frozen", False):
    APP_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
else:
    APP_DIR = Path(__file__).resolve().parent
GEO_DIR = APP_DIR / "geo"
MAX_UPLOAD = 150 * 1024 * 1024

BREEDS = {
    "mustang": ("Mustang", "mustang"),
    "knabstrupper": ("Knabstrupper", "knabstrupper"),
    "american_quarter_horse": ("American Quarter Horse", "american_quarter"),
    "arabian": ("Arabian", "arabian"),
    "breton": ("Breton", "breton"),
    "fjord": ("Fjord", "fjord"),
    "friesian": ("Friesian", "friesian"),
    "shire": ("Shire", "shire"),
    "thoroughbred": ("Thoroughbred", "thoroughbred"),
    "turkoman": ("Turkoman", "turkoman"),
    "warmblood": ("Warmblood", "warmblood"),
    "kladruber": ("Kladruber", "kladruber"),
    "marwari": ("Marwari", "marwari"),
    "donkey": ("Donkey", "donkey"),
    "mule": ("Mule", "mule"),
    "pegasus": ("Pegasus", "pegasus"),
    "irish_draught": ("Irish Draught", None),
    "steed_foal": ("Steed Foal", None),
}

EXCL = [
    "Wings", "Halter", "LegWraps", "Blanket", "BreastCollar", "PBFront",
    "PBMiddle", "PBBack", "Armor", "Saddle", "Bridle", "Girth", "BedRoll",
    "Western", "English", "Adventure", "SaddleBag", "Rein", "Bit",
]


def is_body(name: str) -> bool:
    nl = name.lower()
    return not any(k.lower() in nl for k in EXCL)


def category(name: str) -> str:
    if any(k in name for k in [
        "Mane", "Lock", "Tail", "Bang", "Forelock", "LBone", "LTBone", "TBone",
    ]):
        return "hair"
    if "Hoof" in name and "Feather" not in name:
        return "hoof"
    if "Feather" in name:
        return "coat"
    if name.startswith("EarLeft"):
        return "earL"
    if name.startswith("EarRight"):
        return "earR"
    if "ThickNeck" in name:
        return "thickneck"
    return "coat"


def box_uv_faces(uv, size):
    u, v = uv
    w, h, d = size
    return {
        "up": (u + d, v, u + d + w, v + d),
        "down": (u + d + w, v, u + d + w + w, v + d),
        "east": (u, v + d, u + d, v + d + h),
        "north": (u + d, v + d, u + d + w, v + d + h),
        "west": (u + d + w, v + d, u + d + w + d, v + d + h),
        "south": (u + d + w + d, v + d, u + d + w + d + w, v + d + h),
    }


def get_faces(cube):
    uv = cube.get("uv")
    size = cube["size"]
    if isinstance(uv, dict):
        out = {}
        for face, val in uv.items():
            if isinstance(val, dict):
                u, v = val["uv"]
                su, sv = val["uv_size"]
                out[face] = (min(u, u + su), min(v, v + sv),
                             max(u, u + su), max(v, v + sv))
        return out
    if isinstance(uv, list):
        return box_uv_faces(uv, size)
    return {}


def rrect(r, width: int = 512, height: int = 512):
    x0, y0, x1, y1 = [int(round(v)) for v in r]
    x0 = max(0, min(width, x0))
    y0 = max(0, min(height, y0))
    x1 = max(0, min(width, x1))
    y1 = max(0, min(height, y1))
    return x0, y0, x1, y1


@functools.lru_cache(maxsize=16)
def load_base_geo(geo_key: str):
    path = GEO_DIR / "base" / f"swem_{geo_key}.geo.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)["minecraft:geometry"][0]


@functools.lru_cache(maxsize=16)
def load_rb_geos(geo_key: str):
    geos = []
    for sub in ("rb2", "rb3"):
        path = GEO_DIR / sub / f"swem_{geo_key}.geo.json"
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                geos.append(json.load(f)["minecraft:geometry"][0])
    return tuple(geos)


def coverage_stats(arr: np.ndarray, geo) -> dict:
    height, width = arr.shape[:2]
    mask = np.zeros((height, width), dtype=bool)
    faces = 0
    bad_faces = 0
    for bone in geo["bones"]:
        if not is_body(bone["name"]):
            continue
        for cube in bone.get("cubes", []):
            for _face, r in get_faces(cube).items():
                x0, y0, x1, y1 = rrect(r, width, height)
                if x1 <= x0 or y1 <= y0:
                    continue
                faces += 1
                m = arr[y0:y1, x0:x1, 3] > 0
                mask[y0:y1, x0:x1] |= m
                if not m.all():
                    bad_faces += 1
    opaque = arr[:, :, 3] > 0
    total = int(mask.sum())
    covered = int((opaque & mask).sum())
    return {
        "coverage": round(100.0 * covered / total, 2) if total else 100.0,
        "faces": faces,
        "partial_faces": bad_faces,
    }


def _first_patch(*candidates):
    for p in candidates:
        if p is not None:
            return p
    return None


def _face_patches(arr: np.ndarray, base_bones: dict, bone_name: str, ci: int = 0) -> dict:
    b = base_bones.get(bone_name)
    if not b or len(b.get("cubes", [])) <= ci:
        return {}
    height, width = arr.shape[:2]
    out = {}
    for face, r in get_faces(b["cubes"][ci]).items():
        x0, y0, x1, y1 = rrect(r, width, height)
        if x1 > x0 and y1 > y0:
            patch = arr[y0:y1, x0:x1].copy()
            if (patch[:, :, 3] > 0).all():
                out[face] = patch
    return out


def _tile_patch(patch: np.ndarray, w: int, h: int) -> np.ndarray:
    ph, pw = patch.shape[:2]
    reps_y = (h + ph - 1) // ph
    reps_x = (w + pw - 1) // pw
    tiled = np.tile(patch, (reps_y, reps_x, 1))
    return tiled[:h, :w]


def fix_coat_png(png_bytes: bytes, folder: str) -> tuple[bytes, dict]:
    if folder not in BREEDS:
        raise ValueError(f"Unknown SWEM Addendum breed folder: {folder}")
    display, geo_key = BREEDS[folder]
    base = load_base_geo(geo_key) if geo_key else None
    rb_geos = load_rb_geos(geo_key) if geo_key else ()

    orig = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    arr = np.array(orig)
    height, width = arr.shape[:2]
    alpha = arr[:, :, 3]

    stats = {
        "breed": display,
        "folder": folder,
        "size": [width, height],
        "filled_pixels": 0,
        "filled_regions": 0,
        "hair_strips": 0,
        "hair_brightness": None,
        "rb2": None,
        "rb3": None,
        "note": "",
    }

    if not base or not rb_geos:
        stats["note"] = "No Realistic Breeds model for this breed - texture kept as-is."
        return png_bytes, stats

    base_bones = {b["name"]: b for b in base["bones"]}
    neck_patches = _face_patches(arr, base_bones, "MainNeck1")
    thickneck_patches = _face_patches(arr, base_bones, "ThickNeck1")
    earL_patches = _face_patches(arr, base_bones, "EarLeft")
    earR_patches = _face_patches(arr, base_bones, "EarRight")
    hoof_patches = _face_patches(arr, base_bones, "HoofFrontLeft")

    all_patches = {}
    for patches in (neck_patches, thickneck_patches, earL_patches,
                    earR_patches, hoof_patches):
        for f, p in patches.items():
            all_patches.setdefault(f, p)
    safety_patch = None
    for p in all_patches.values():
        safety_patch = p
        break
    if safety_patch is None:
        ys, xs = np.where(alpha > 0)
        if len(ys):
            y, x = int(ys[0]), int(xs[0])
            safety_patch = arr[y:y + 1, x:x + 1].copy()
        else:
            safety_patch = np.full((1, 1, 4), 255, dtype=np.uint8)

    src_patches = {
        "coat": neck_patches,
        "thickneck": thickneck_patches,
        "earL": earL_patches,
        "earR": earR_patches,
        "hoof": hoof_patches,
    }

    hair_strips = []
    for b in base["bones"]:
        bn = b["name"]
        if not is_body(bn) or category(bn) != "hair":
            continue
        for cube in b.get("cubes", []):
            for _f, r in get_faces(cube).items():
                x0, y0, x1, y1 = rrect(r, width, height)
                if x1 <= x0 or y1 <= y0:
                    continue
                patch = arr[y0:y1, x0:x1]
                if (patch[:, :, 3] > 0).all() and patch.shape[0] >= 5:
                    for col in range(patch.shape[1]):
                        hair_strips.append(patch[:, col, :].astype(np.float32))
    if not hair_strips:
        ys, xs = np.where(alpha > 0)
        step = max(1, len(ys) // 64)
        for y, x in zip(ys[::step], xs[::step]):
            hair_strips.append(
                arr[int(y):int(y) + 1, int(x):int(x) + 1, :]
                .astype(np.float32).reshape(-1, 4)
            )
    strip_means = np.array([s[:, :3].mean() for s in hair_strips])
    if len(strip_means):
        lo, hi = np.percentile(strip_means, [25, 85])
        filtered = [s for s, m in zip(hair_strips, strip_means) if lo <= m <= hi]
        if filtered:
            hair_strips = filtered
        else:
            lo, hi = float(strip_means.min()), float(strip_means.max())
        stats["hair_strips"] = len(hair_strips)
        stats["hair_brightness"] = [round(float(lo), 1), round(float(hi), 1)]

    hair_rng = random.Random(12345)

    def hair_fill_rect(w: int, h: int) -> np.ndarray:
        out = np.zeros((h, w, 4), dtype=np.uint8)
        n_strips = len(hair_strips)
        for x in range(w):
            strip = hair_strips[hair_rng.randrange(n_strips)]
            n = strip.shape[0]
            if n == 1:
                col = strip[0]
            else:
                ys = np.linspace(0.0, n - 1.0, h)
                y0 = np.floor(ys).astype(int)
                y1 = np.minimum(y0 + 1, n - 1)
                f = (ys - y0)[:, None]
                col = strip[y0] * (1.0 - f) + strip[y1] * f
            out[:, x, :] = np.clip(np.round(col), 0, 255).astype(np.uint8)
            out[:, x, 3] = 255
        return out

    fixed = arr.copy()
    filled_pixels = 0
    filled_regions = 0

    for geo in rb_geos:
        for b in geo["bones"]:
            bn = b["name"]
            if not is_body(bn):
                continue
            cat = category(bn)
            patches = src_patches.get(cat, neck_patches)
            for cube in b.get("cubes", []):
                for face, r in get_faces(cube).items():
                    x0, y0, x1, y1 = rrect(r, width, height)
                    if x1 <= x0 or y1 <= y0:
                        continue
                    if (alpha[y0:y1, x0:x1] > 0).all():
                        continue
                    if cat == "hair":
                        tile = hair_fill_rect(x1 - x0, y1 - y0)
                    else:
                        patch = _first_patch(
                            patches.get(face),
                            patches.get("north"),
                            neck_patches.get(face),
                            neck_patches.get("north"),
                            all_patches.get(face),
                            safety_patch,
                        )
                        tile = _tile_patch(patch, x1 - x0, y1 - y0)
                    fixed[y0:y1, x0:x1] = tile
                    filled_regions += 1
                    filled_pixels += (x1 - x0) * (y1 - y0)

    stats["filled_pixels"] = filled_pixels
    stats["filled_regions"] = filled_regions

    for label in ("rb2", "rb3"):
        path = GEO_DIR / label / f"swem_{geo_key}.geo.json"
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                geo = json.load(f)["minecraft:geometry"][0]
            stats[label] = coverage_stats(fixed, geo)

    if filled_regions == 0:
        stats["note"] = "Coat already covers Realistic Breeds UVs - kept as-is."

    out_img = Image.fromarray(fixed, mode="RGBA")
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    return buf.getvalue(), stats


def _build_mcmeta(existing: bytes | None, fallback_desc: str) -> bytes:
    pack_obj = {}
    if existing:
        try:
            parsed = json.loads(existing.decode("utf-8-sig"))
            if isinstance(parsed, dict):
                pack_obj = parsed.get("pack", {}) or {}
        except Exception:
            pack_obj = {}
    desc = pack_obj.get("description") or fallback_desc
    if isinstance(desc, dict):
        desc_text = json.dumps(desc, ensure_ascii=False)
        desc_keep = desc
    else:
        desc_text = str(desc)
        desc_keep = desc
    if "Realistic Breeds fix" not in desc_text:
        if isinstance(desc_keep, str):
            desc_keep = desc_keep + " (Realistic Breeds fix)"
        else:
            desc_keep = desc
    meta = {
        "pack": {
            "pack_format": 15,
            "description": desc_keep,
            "supported_formats": {"min_inclusive": 8, "max_inclusive": 99},
            "min_format": 8,
            "max_format": 99,
        }
    }
    return (json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def fix_pack(zip_bytes: bytes, filename: str = "pack.zip") -> tuple[bytes, dict]:
    try:
        zin = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
    except zipfile.BadZipFile as e:
        raise ValueError("That file isn't a valid .zip archive.") from e

    with zin:
        infos = zin.infolist()
        coat_re = re.compile(r"assets/template/([^/]+)/([^/]+\.png)$", re.I)
        coat_entries = []
        for info in infos:
            if info.is_dir():
                continue
            m = coat_re.search(info.filename.replace("\\", "/"))
            if m:
                folder = m.group(1).lower()
                coat_entries.append((info, folder, m.group(2)))

        if not coat_entries:
            raise ValueError(
                "No SWEM Addendum coats found. Expected PNGs inside "
                "assets/template/<breed>/ inside the zip."
            )

        fixed_pngs: dict[str, bytes] = {}
        coat_results = []
        warnings = []
        for info, folder, base_name in coat_entries:
            original = zin.read(info.filename)
            try:
                if folder not in BREEDS:
                    raise ValueError(f"Unknown breed folder '{folder}'")
                display, geo_key = BREEDS[folder]
                has_rb = bool(geo_key and load_base_geo(geo_key) and load_rb_geos(geo_key))
                fixed, stats = fix_coat_png(original, folder)
                fixed_pngs[info.filename] = fixed
                stats["entry"] = info.filename
                stats["coat"] = base_name
                coat_results.append(stats)
                if not has_rb:
                    warnings.append(
                        f"{base_name}: no Realistic Breeds model for {display}; "
                        "coat texture left unchanged."
                    )
            except Exception as e:
                warnings.append(f"{base_name}: could not fix ({e}); texture kept original.")
                fixed_pngs[info.filename] = original
                coat_results.append({
                    "coat": base_name,
                    "entry": info.filename,
                    "breed": BREEDS.get(folder, (folder, None))[0],
                    "failed": str(e),
                })

        existing_meta = None
        has_meta = False
        for info in infos:
            if info.filename == "pack.mcmeta" and not info.is_dir():
                existing_meta = zin.read(info.filename)
                has_meta = True
                break
        new_meta = _build_mcmeta(existing_meta, Path(filename).stem or "SWEM coat pack")

        out_buf = io.BytesIO()
        with zipfile.ZipFile(out_buf, "w", zipfile.ZIP_DEFLATED) as zout:
            wrote_meta = False
            for info in infos:
                zi = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                zi.compress_type = (
                    info.compress_type
                    if info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    else zipfile.ZIP_DEFLATED
                )
                zi.external_attr = info.external_attr
                zi.create_system = info.create_system
                if info.is_dir():
                    zout.writestr(zi, b"")
                elif info.filename == "pack.mcmeta":
                    zout.writestr(zi, new_meta)
                    wrote_meta = True
                elif info.filename in fixed_pngs:
                    zout.writestr(zi, fixed_pngs[info.filename])
                else:
                    zout.writestr(zi, zin.read(info.filename))
            if not wrote_meta:
                zi = zipfile.ZipInfo("pack.mcmeta", date_time=time.localtime(time.time())[:6])
                zi.compress_type = zipfile.ZIP_DEFLATED
                zout.writestr(zi, new_meta)

    clean_name = os.path.basename(filename)
    stem = clean_name[:-4] if clean_name.lower().endswith(".zip") else clean_name
    if not stem.lower().endswith("_fixed"):
        out_name = stem + "_fixed.zip"
    else:
        out_name = stem + ".zip"

    result = {
        "input_filename": clean_name,
        "output_filename": out_name,
        "coats": coat_results,
        "warnings": warnings,
        "fixed_bytes": out_buf.getvalue(),
    }
    return out_buf.getvalue(), result


PAGE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Horse Coat Fixer</title>
<style>
  body {
    margin: 0;
    padding: 30px 16px;
    background: #f2f2f2;
    color: #222;
    font-family: Arial, Helvetica, sans-serif;
  }
  .wrap { max-width: 720px; margin: 0 auto; }
  header { margin-bottom: 18px; }
  h1 { margin: 0 0 6px; font-size: 26px; font-weight: 600; }
  .kicker { color: #777; font-size: 12px; margin-bottom: 8px; }
  .sub { color: #555; font-size: 14px; line-height: 1.5; margin: 0; max-width: 620px; }
  #drop {
    margin-top: 20px;
    padding: 34px 20px;
    border: 2px dashed #aaa;
    border-radius: 6px;
    background: #fff;
    text-align: center;
    cursor: pointer;
    user-select: none;
  }
  #drop:hover, #drop.over { border-color: #555; background: #fafafa; }
  #drop.busy { opacity: .6; pointer-events: none; }
  .drop-title { font-size: 16px; font-weight: 600; margin-bottom: 4px; }
  .drop-sub { font-size: 13px; color: #777; }
  .drop-btn {
    display: inline-block;
    margin-top: 14px;
    padding: 8px 14px;
    border: 1px solid #444;
    border-radius: 4px;
    background: #333;
    color: #fff;
    font-size: 13px;
  }
  #fileInput { display: none; }
  .note { color: #777; font-size: 12px; margin-top: 10px; line-height: 1.45; }
  .results { margin-top: 20px; }
  .card { background: #fff; border: 1px solid #ccc; border-radius: 6px; padding: 14px; margin-bottom: 12px; }
  .card-top { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .filename { font-weight: 600; font-size: 14px; flex: 1; word-break: break-all; min-width: 160px; }
  .pill { font-size: 11px; padding: 3px 7px; border-radius: 3px; border: 1px solid #ccc; background: #f4f4f4; color: #333; white-space: nowrap; }
  .pill.working { color: #555; }
  .pill.ok { color: #1d6b36; border-color: #9ac7a6; background: #eef7f0; }
  .pill.error { color: #a12626; border-color: #d9a3a3; background: #fbefef; }
  .pill.warn { color: #7a5c14; border-color: #d8c287; background: #fbf5e4; }
  .coat-row { margin-top: 10px; padding-top: 10px; border-top: 1px solid #e3e3e3; }
  .coat-name { font-weight: 600; font-size: 13px; margin-bottom: 4px; }
  .coat-meta { color: #555; font-size: 12.5px; line-height: 1.5; }
  .coat-meta b { color: #222; }
  .badge { font-size: 11px; border: 1px solid #ccc; border-radius: 3px; padding: 1px 5px; color: #555; background: #f6f6f6; margin-left: 4px; }
  .warn-list { margin: 8px 0 0; padding-left: 18px; color: #7a5c14; font-size: 12px; line-height: 1.5; }
  .card-actions { margin-top: 11px; display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  a.download { text-decoration: none; background: #2b6cb0; color: #fff; padding: 7px 12px; border-radius: 4px; font-size: 13px; display: inline-block; }
  a.download:hover { background: #235a94; }
  .small-muted { color: #777; font-size: 12px; }
  .error-msg { color: #a12626; font-size: 13px; margin-top: 8px; line-height: 1.45; }
  .spinner { width: 12px; height: 12px; border: 2px solid #ccc; border-top-color: #555; border-radius: 50%; display: inline-block; animation: spin .8s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  footer { color: #777; font-size: 12px; margin-top: 22px; line-height: 1.5; }
  code { background: #e8e8e8; padding: 2px 4px; border-radius: 3px; font-size: 11.5px; word-break: break-all; }
  .quit-btn { background: #fff; border: 1px solid #bbb; color: #555; border-radius: 4px; padding: 5px 10px; font-size: 12px; cursor: pointer; margin-top: 10px; }
  .quit-btn:hover { border-color: #a12626; color: #a12626; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="kicker">SWEM Addendum / Realistic Breeds 2.0 and 3.0</div>
    <h1>Horse Coat Fixer</h1>
    <p class="sub">Drop a coat pack .zip below. It fills the Realistic Breeds UV gaps using the horse's own texture and updates pack.mcmeta for Minecraft 1.20.1.</p>
  </header>
  <div id="drop" role="button" tabindex="0" aria-label="Drag and drop coat pack zips here">
    <div class="drop-title">Drop coat pack zip files here</div>
    <div class="drop-sub">Or click to choose files</div>
    <span class="drop-btn">Choose zip</span>
    <input id="fileInput" type="file" accept=".zip,application/zip" multiple>
  </div>
  <div class="note">Runs locally on 127.0.0.1. Nothing is uploaded. Each pack downloads as a new fixed zip.</div>
  <div id="results" class="results"></div>
  <footer>
    Apply the fixed pack in Minecraft's Resource Packs screen. Example:<br>
    <code>/summon swemaddendum:knabstrupper ~ ~ ~ {Texture:"template/knabstrupper/knabstrupper_rocky.png"}</code>
    <div><button class="quit-btn" id="quitBtn" type="button">Close app</button></div>
  </footer>
</div>
<script>
(() => {
  const drop = document.getElementById('drop');
  const input = document.getElementById('fileInput');
  const results = document.getElementById('results');

  function escapeHtml(s) {
    return String(s ?? '').replace(/[&<>"']/g, c => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[c]));
  }

  function makeCard(name) {
    const el = document.createElement('div');
    el.className = 'card';
    el.innerHTML = `
      <div class="card-top">
        <div class="filename">${escapeHtml(name)}</div>
        <span class="pill working">Fixing <span class="spinner" style="vertical-align:-2px;margin-left:4px"></span></span>
      </div>
      <div class="body"></div>`;
    results.appendChild(el);
    return el;
  }

  function updateCard(card, data) {
    const pill = card.querySelector('.pill');
    const body = card.querySelector('.body');
    pill.className = 'pill ok';
    pill.textContent = 'Fixed';

    let html = '';
    for (const coat of data.coats || []) {
      const failed = coat.failed;
      const filled = coat.filled_pixels || 0;
      const rb2 = coat.rb2 ? `${coat.rb2.coverage}%` : 'n/a';
      const rb3 = coat.rb3 ? `${coat.rb3.coverage}%` : 'n/a';
      const hair = (coat.hair_strips ? `${coat.hair_strips} strands` : 'n/a');
      html += `<div class="coat-row">
        <div class="coat-name">${escapeHtml(coat.coat || 'coat')} <span class="badge">${escapeHtml(coat.breed || '')}</span></div>`;
      if (failed) {
        html += `<div class="error-msg">Could not fix: ${escapeHtml(failed)}</div>`;
      } else {
        html += `<div class="coat-meta">
          <b>${Number(filled).toLocaleString()}</b> pixels filled across <b>${Number(coat.filled_regions || 0).toLocaleString()}</b> UV regions
          &nbsp;/&nbsp; RB2 <b>${rb2}</b> &nbsp;/&nbsp; RB3 <b>${rb3}</b>
          &nbsp;/&nbsp; hair: <b>${escapeHtml(hair)}</b>
          ${coat.note ? `<div class="small-muted" style="margin-top:4px">${escapeHtml(coat.note)}</div>` : ''}
        </div>`;
      }
      html += `</div>`;
    }
    if (data.warnings && data.warnings.length) {
      html += `<ul class="warn-list">${data.warnings.map(w => `<li>${escapeHtml(w)}</li>`).join('')}</ul>`;
    }
    if (data.error) {
      pill.className = 'pill error';
      pill.textContent = 'Error';
      html += `<div class="error-msg">${escapeHtml(data.error)}</div>`;
    } else {
      html += `<div class="card-actions">
        <a class="download" href="${data.download_url}" download="${escapeHtml(data.output_filename)}">Download ${escapeHtml(data.output_filename)}</a>
        <span class="small-muted">${data.coats.length} coat${data.coats.length === 1 ? '' : 's'} processed, pack.mcmeta updated for 1.20.1</span>
      </div>`;
    }
    body.innerHTML = html;
  }

  async function processFile(file) {
    const card = makeCard(file.name);
    try {
      const res = await fetch('/api/fix?name=' + encodeURIComponent(file.name), {
        method: 'POST',
        headers: { 'Content-Type': 'application/zip' },
        body: file
      });
      const data = await res.json();
      if (!res.ok || data.error) {
        updateCard(card, { error: data.error || ('Server error ' + res.status), coats: [] });
      } else {
        updateCard(card, data);
      }
    } catch (err) {
      updateCard(card, { error: 'Network error: ' + err.message, coats: [] });
    }
  }

  let busy = false;
  async function handleFiles(fileList) {
    const files = Array.from(fileList).filter(f => f.name.toLowerCase().endsWith('.zip'));
    if (!files.length) {
      const card = makeCard('No zip file');
      updateCard(card, { error: 'Please drop a .zip coat pack.', coats: [] });
      return;
    }
    if (busy) return;
    busy = true;
    drop.classList.add('busy');
    try {
      for (const f of files) await processFile(f);
    } finally {
      busy = false;
      drop.classList.remove('busy');
    }
  }

  drop.addEventListener('click', () => input.click());
  drop.addEventListener('keydown', e => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); }
  });
  input.addEventListener('change', () => {
    if (input.files.length) handleFiles(input.files);
    input.value = '';
  });
  ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => {
    e.preventDefault(); e.stopPropagation(); drop.classList.add('over');
  }));
  ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => {
    e.preventDefault(); e.stopPropagation(); drop.classList.remove('over');
  }));
  drop.addEventListener('drop', e => {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length) handleFiles(files);
  });
  window.addEventListener('dragover', e => e.preventDefault());
  window.addEventListener('drop', e => e.preventDefault());

  const quitBtn = document.getElementById('quitBtn');
  quitBtn.addEventListener('click', async () => {
    if (!confirm('Close Horse Coat Fixer? You can run it again anytime.')) return;
    quitBtn.disabled = true;
    quitBtn.textContent = 'Closing...';
    try { await fetch('/api/quit', { method: 'POST' }); } catch (_) {}
    document.body.innerHTML = '<div style="padding:60px 24px;text-align:center;font-family:Arial,sans-serif"><h2>Horse Coat Fixer closed</h2><p style="color:#777">You can close this tab and run it again anytime.</p></div>';
  });
})();
</script>
</body>
</html>
"""


DOWNLOADS: dict[str, tuple[str, bytes]] = {}
SHUTDOWN_EVENT = threading.Event()


class Handler(BaseHTTPRequestHandler):
    server_version = "HorseCoatFixer/1.0"

    def log_message(self, fmt, *args):
        if len(args) > 1 and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    def _send_json(self, status: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            body = PAGE_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path.startswith("/download/"):
            token = parsed.path.split("/download/", 1)[1]
            item = DOWNLOADS.get(token)
            if not item:
                self.send_error(404, "Download expired or not found")
                return
            fname, data = item
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header(
                "Content-Disposition",
                f"attachment; filename*=UTF-8''{quote(fname)}",
            )
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif parsed.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/quit":
            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length:
                    self.rfile.read(length)
            except Exception:
                pass
            self._send_json(200, {"ok": True})
            SHUTDOWN_EVENT.set()
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if parsed.path != "/api/fix":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            self._send_json(400, {"error": "Empty upload."})
            return
        if length > MAX_UPLOAD:
            self._send_json(413, {"error": "Zip is too large (limit 150 MB)."})
            return
        raw = self.rfile.read(length)
        qs = parse_qs(parsed.query)
        name = (qs.get("name") or ["pack.zip"])[0]
        name = os.path.basename(name) or "pack.zip"
        try:
            out_bytes, result = fix_pack(raw, name)
            result.pop("fixed_bytes", None)
            token = secrets.token_urlsafe(16)
            DOWNLOADS[token] = (result["output_filename"], out_bytes)
            if len(DOWNLOADS) > 40:
                for old in list(DOWNLOADS.keys())[:-30]:
                    DOWNLOADS.pop(old, None)
            result["download_url"] = f"/download/{token}"
            result["size"] = len(out_bytes)
            self._send_json(200, result)
        except ValueError as e:
            self._send_json(400, {"error": str(e)})
        except Exception as e:
            print(f"[error] {name}: {e}", file=sys.stderr)
            self._send_json(500, {"error": f"Unexpected error while fixing: {e}"})


def _control_window(url: str, server: ThreadingHTTPServer):
    import tkinter as tk
    from tkinter import font as tkfont

    root = tk.Tk()
    root.title("Horse Coat Fixer")
    root.geometry("420x190")
    root.resizable(False, False)
    root.configure(bg="#1b1511")

    def quit_app():
        SHUTDOWN_EVENT.set()
        threading.Thread(target=server.shutdown, daemon=True).start()
        root.destroy()

    def poll_shutdown():
        if SHUTDOWN_EVENT.is_set():
            root.destroy()
        else:
            root.after(200, poll_shutdown)

    title_font = tkfont.Font(family="Segoe UI", size=13, weight="bold")
    body_font = tkfont.Font(family="Segoe UI", size=9)
    tk.Label(root, text="Horse Coat Fixer is running", font=title_font,
             bg="#1b1511", fg="#f6ead9").pack(pady=(18, 6))
    tk.Label(root, text="The drag-and-drop page is open in your browser.\n"
                        "Close this window (or use the Close button on the page) when done.",
             font=body_font, bg="#1b1511", fg="#b8a48d", justify="center").pack(pady=(0, 10))

    btns = tk.Frame(root, bg="#1b1511")
    btns.pack(pady=4)
    tk.Button(btns, text="Open page again", font=body_font, width=17,
              command=lambda: webbrowser.open(url)).pack(side="left", padx=6)
    tk.Button(btns, text="Quit", font=body_font, width=9,
              command=quit_app).pack(side="left", padx=6)
    tk.Label(root, text=url, font=body_font, bg="#1b1511", fg="#7d6c5b").pack(pady=(10, 0))

    root.protocol("WM_DELETE_WINDOW", quit_app)
    root.after(200, poll_shutdown)
    root.mainloop()


def run_server(host: str, port: int, open_browser: bool):
    SHUTDOWN_EVENT.clear()
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    actual_port = server.server_address[1]
    url = f"http://{host if host not in ('0.0.0.0', '::') else '127.0.0.1'}:{actual_port}/"
    print("\n  Horse Coat Fixer is running:")
    print(f"     {url}")
    print("     Drag a SWEM Addendum coat pack .zip into the page. Ctrl+C to stop.\n")
    if open_browser:
        threading.Timer(0.45, lambda: webbrowser.open(url)).start()

    use_window = sys.platform == "win32" and getattr(sys, "frozen", False)
    try:
        if use_window:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                _control_window(url, server)
            except Exception as e:
                try:
                    import ctypes
                    ctypes.windll.user32.MessageBoxW(
                        0, f"Control window failed: {e}\n\n{url}\n\nClose with Task Manager if needed.",
                        "Horse Coat Fixer", 0x10,
                    )
                except Exception:
                    pass
                server.serve_forever()
        else:
            server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        server.shutdown()
        server.server_close()


def run_cli(files: list[str], out_dir: str | None):
    if not files:
        print("No input zip files given.", file=sys.stderr)
        return 2
    out_path = Path(out_dir).expanduser().resolve() if out_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)
    rc = 0
    for f in files:
        p = Path(f)
        try:
            out_bytes, result = fix_pack(p.read_bytes(), p.name)
            if out_path:
                dest = out_path / result["output_filename"]
            else:
                dest = p.with_name(result["output_filename"])
            dest.write_bytes(out_bytes)
            print(f"[ok] {p.name} -> {dest}")
            for c in result["coats"]:
                if c.get("failed"):
                    print(f"   ! {c.get('coat')}: {c['failed']}")
                    rc = 1
                else:
                    rb2 = c["rb2"]["coverage"] if c.get("rb2") else "n/a"
                    rb3 = c["rb3"]["coverage"] if c.get("rb3") else "n/a"
                    print(
                        f"   - {c.get('coat')} [{c.get('breed')}]: "
                        f"{c.get('filled_pixels', 0)} px filled, "
                        f"RB2 {rb2}%, RB3 {rb3}%"
                        + (f" -- {c['note']}" if c.get("note") else "")
                    )
            for w in result.get("warnings", []):
                print(f"   ! {w}")
        except Exception as e:
            print(f"[error] {p.name}: {e}", file=sys.stderr)
            rc = 1
    return rc


def main():
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(
        description="Fix SWEM Addendum coat packs for Realistic Breeds 2.0/3.0."
    )
    ap.add_argument("--cli", nargs="+", metavar="ZIP", help="Fix zip files without opening the UI.")
    ap.add_argument("--out", help="Output directory for --cli (default: next to input).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0, help="Port for UI (default: auto).")
    ap.add_argument("--no-browser", action="store_true", help="Don't auto-open the browser.")
    args = ap.parse_args()

    if args.cli is not None:
        sys.exit(run_cli(args.cli, args.out))

    if not GEO_DIR.exists():
        print(f"Missing geo data folder: {GEO_DIR}", file=sys.stderr)
        sys.exit(1)
    run_server(args.host, args.port, not args.no_browser)


if __name__ == "__main__":
    main()
