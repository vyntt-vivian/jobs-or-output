"""Paths, sample definitions and shared helpers."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "province_panel.xlsx"
MAN_FIX = ROOT / "data" / "man_corrections.csv"
SRC_ADD = ROOT / "data" / "source_additions.csv"
GEO = ROOT / "data" / "external" / "vnm_adm1.geojson"
PROC = ROOT / "data" / "processed"
TAB = ROOT / "output" / "tables"
FIG = ROOT / "output" / "figures"
for p in (PROC, TAB, FIG):
    p.mkdir(parents=True, exist_ok=True)

FRONTIER = "Hồ Chí Minh"
OIL = ["Bà Rịa - Vũng Tàu"]
MAIN_END = 2022
MEGA = ["Hà Tĩnh", "Quảng Ngãi", "Thanh Hóa"]

CONTROLS = ["urbanization", "trained_labor_rate", "fdi_share", "Investment_share"]

REGION = {
    "Red River Delta": ["Hà Nội", "Vĩnh Phúc", "Bắc Ninh", "Quảng Ninh", "Hải Dương", "Hải Phòng",
                        "Hưng Yên", "Thái Bình", "Hà Nam", "Nam Định", "Ninh Bình"],
    "Northern Midlands & Mountains": ["Hà Giang", "Cao Bằng", "Bắc Kạn", "Tuyên Quang", "Lào Cai", "Yên Bái",
                                      "Thái Nguyên", "Lạng Sơn", "Bắc Giang", "Phú Thọ", "Điện Biên",
                                      "Lai Châu", "Sơn La", "Hòa Bình"],
    "North & South Central Coast": ["Thanh Hóa", "Nghệ An", "Hà Tĩnh", "Quảng Bình", "Quảng Trị",
                                    "Thừa Thiên Huế", "Đà Nẵng", "Quảng Nam", "Quảng Ngãi", "Bình Định",
                                    "Phú Yên", "Khánh Hòa", "Ninh Thuận", "Bình Thuận"],
    "Central Highlands": ["Kon Tum", "Gia Lai", "Đắk Lắk", "Đắk Nông", "Lâm Đồng"],
    "Southeast": ["Bình Phước", "Tây Ninh", "Bình Dương", "Đồng Nai", "Bà Rịa - Vũng Tàu", "Hồ Chí Minh"],
    "Mekong River Delta": ["Long An", "Tiền Giang", "Bến Tre", "Trà Vinh", "Vĩnh Long", "Đồng Tháp",
                           "An Giang", "Kiên Giang", "Cần Thơ", "Hậu Giang", "Sóc Trăng", "Bạc Liêu", "Cà Mau"],
}
PROV2REG = {p: r for r, ps in REGION.items() for p in ps}


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def write_text(path, text):
    Path(path).write_text(text, encoding="utf-8")


def load(sample="main", version=""):
    d = pd.read_csv(PROC / (f"panel_{version}.csv" if version else "panel.csv"))
    if sample in ("main", "all"):
        d = d[d.Province != FRONTIER]
    if sample == "main":
        d = d[~d.Province.isin(OIL) & (d.Year <= MAIN_END)]
    return d.copy()
