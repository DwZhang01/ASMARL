"""Emit the Geofabrik per-country .osm.pbf URLs covering every city in
cities_large.csv, verify each exists, and report sizes + coverage.

Output: a download list you can fetch on a fast machine and scp to
ASMARL_PBF_DIR (default cache/osm_pbf), from which build_from_pbf.py extracts all cities locally.

Run:  .venv_osm/bin/python gen_pbf_urls.py
"""
from __future__ import annotations

import os
import urllib.request

from build_dataset_large import load_cities
from build_from_pbf import PBF_DIR

BASE = "https://download.geofabrik.de"

# base-city -> Geofabrik "continent/country" path (the smallest extract that
# contains the city). Hong Kong is inside asia/china; Singapore + KL inside
# asia/malaysia-singapore-brunei; Gulf cities inside asia/gcc-states; Istanbul
# inside europe/turkey.
COUNTRY = {
    # --- north america ---
    "manhattan_fidi": "north-america/us", "boston_backbay": "north-america/us",
    "chicago_loop": "north-america/us", "sf_mission": "north-america/us",
    "philadelphia_center": "north-america/us", "seattle_downtown": "north-america/us",
    "washington_dupont": "north-america/us", "la_downtown": "north-america/us",
    "houston_downtown": "north-america/us", "dallas_downtown": "north-america/us",
    "denver_lodo": "north-america/us", "atlanta_downtown": "north-america/us",
    "phoenix_downtown": "north-america/us",
    "toronto_downtown": "north-america/canada", "montreal_plateau": "north-america/canada",
    "vancouver_downtown": "north-america/canada",
    "mexico_city_centro": "north-america/mexico", "guadalajara_centro": "north-america/mexico",
    # --- south america ---
    "buenos_aires_centro": "south-america/argentina", "cordoba_ar_centro": "south-america/argentina",
    "sao_paulo_centro": "south-america/brazil", "belo_horizonte_centro": "south-america/brazil",
    "bogota_candelaria": "south-america/colombia", "santiago_centro": "south-america/chile",
    "lima_centro": "south-america/peru", "montevideo_vieja": "south-america/uruguay",
    "quito_centro": "south-america/ecuador", "caracas_centro": "south-america/venezuela",
    # --- europe ---
    "barcelona_eixample": "europe/spain", "madrid_centro": "europe/spain",
    "seville_casco": "europe/spain",
    "london_soho": "europe/great-britain", "edinburgh_oldtown": "europe/great-britain",
    "manchester_center": "europe/great-britain", "birmingham_center": "europe/great-britain",
    "rome_trastevere": "europe/italy", "milan_centro": "europe/italy",
    "naples_centro": "europe/italy", "turin_centro": "europe/italy",
    "paris_marais": "europe/france", "lyon_presquile": "europe/france",
    "berlin_mitte": "europe/germany", "munich_altstadt": "europe/germany",
    "frankfurt_altstadt": "europe/germany", "cologne_altstadt": "europe/germany",
    "amsterdam_centrum": "europe/netherlands", "vienna_innere": "europe/austria",
    "prague_stare": "europe/czech-republic", "lisbon_baixa": "europe/portugal",
    "porto_centro": "europe/portugal", "athens_plaka": "europe/greece",
    "stockholm_norrmalm": "europe/sweden", "copenhagen_indre": "europe/denmark",
    "dublin_center": "europe/ireland-and-northern-ireland",
    "budapest_belvaros": "europe/hungary", "warsaw_srodmiescie": "europe/poland",
    "krakow_stare": "europe/poland", "brussels_center": "europe/belgium",
    "zurich_altstadt": "europe/switzerland", "oslo_sentrum": "europe/norway",
    "helsinki_center": "europe/finland", "bucharest_centru": "europe/romania",
    "kyiv_center": "europe/ukraine", "belgrade_center": "europe/serbia",
    "sofia_center": "europe/bulgaria", "istanbul_fatih": "europe/turkey",
    # --- asia ---
    "tokyo_shibuya": "asia/japan", "tokyo_ginza": "asia/japan",
    "osaka_namba": "asia/japan", "kyoto_center": "asia/japan",
    "beijing_dongcheng": "asia/china", "shanghai_huangpu": "asia/china",
    "hongkong_central": "asia/china", "chengdu_center": "asia/china",
    "xian_center": "asia/china", "chongqing_center": "asia/china",
    "seoul_jongno": "asia/south-korea", "bangkok_phra_nakhon": "asia/thailand",
    "singapore_chinatown": "asia/malaysia-singapore-brunei",
    "kuala_lumpur_center": "asia/malaysia-singapore-brunei",
    "mumbai_fort": "asia/india", "delhi_connaught": "asia/india",
    "bangalore_center": "asia/india", "hyderabad_center": "asia/india",
    "pune_center": "asia/india", "ahmedabad_center": "asia/india",
    "hanoi_oldquarter": "asia/vietnam", "taipei_datong": "asia/taiwan",
    "jakarta_kota": "asia/indonesia", "manila_intramuros": "asia/philippines",
    "lahore_center": "asia/pakistan", "tehran_center": "asia/iran",
    "dubai_deira": "asia/gcc-states", "riyadh_center": "asia/gcc-states",
    "telaviv_center": "asia/israel-and-palestine",
    # --- africa + middle east (Africa proper) ---
    "cairo_downtown": "africa/egypt", "casablanca_center": "africa/morocco",
    "nairobi_cbd": "africa/kenya", "capetown_citybowl": "africa/south-africa",
    "johannesburg_center": "africa/south-africa", "lagos_island": "africa/nigeria",
    "accra_central": "africa/ghana", "tunis_medina": "africa/tunisia",
    "addis_ababa_center": "africa/ethiopia", "kampala_center": "africa/uganda",
    "amman_center": "asia/gcc-states",   # Jordan is NOT in gcc; fixed below if 404
    # --- oceania ---
    "sydney_cbd": "australia-oceania/australia", "melbourne_cbd": "australia-oceania/australia",
    "brisbane_cbd": "australia-oceania/australia",
    "auckland_cbd": "australia-oceania/new-zealand",
}
# Jordan: Geofabrik has it under asia (not gcc-states). Override.
COUNTRY["amman_center"] = "asia/jordan"


def head_size(url: str):
    """Return (ok, bytes) for a URL via a redirect-following HEAD."""
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            return True, int(r.headers.get("Content-Length", 0))
    except Exception as e:  # noqa: BLE001
        return False, str(e)


def main():
    cities = load_cities()
    names = {c["name"] for c in cities}
    missing = sorted(n for n in names if n not in COUNTRY)
    if missing:
        print("WARNING: no country mapping for:", missing)

    # unique country -> cities it covers
    files: dict[str, list] = {}
    for n in sorted(names):
        path = COUNTRY.get(n)
        if path:
            files.setdefault(path, []).append(n)

    print(f"{len(names)} cities -> {len(files)} country files\n")
    total = 0
    lines = []
    for path in sorted(files):
        url = f"{BASE}/{path}-latest.osm.pbf"
        ok, info = head_size(url)
        if ok and isinstance(info, int):
            gb = info / 1073741824
            total += info
            lines.append(url)
            print(f"  OK  {gb:6.2f} GB  {path:38s} ({len(files[path])} cities)  {url}")
        else:
            print(f"  !!  404/ERR        {path:38s}  {url}   [{info}]")
    print(f"\nTOTAL: {total/1073741824:.1f} GB across {len(lines)} files")
    os.makedirs(PBF_DIR, exist_ok=True)
    out = os.path.join(PBF_DIR, "country_urls.txt")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"download list written: {out}")
    print(f"Place the downloaded .osm.pbf files in {PBF_DIR}")


if __name__ == "__main__":
    main()
