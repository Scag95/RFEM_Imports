"""Regresión LT083 (paneles de 8 m con huecos apilados / desfasados).

Comprueba tras Preprocesar Cadwork + redondeo:
  - Ningún montante corto atraviesa un dintel o alfeizar.
  - Todo extremo de dintel/alfeizar cae sobre un montante que cubre su cota.
  - Todo extremo de montante cae sobre durmiente/testero/dintel/alfeizar (mismo panel, sin límite
    de distancia; nunca sobre cadeneta: las cadenetas van siempre entre montantes, son las últimas de la cadena).
  - Paneles F (planta baja, desfasados 165 mm y 815 mm por debajo) son No Pasante.
"""
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.abspath("."))
import ezdxf
from src.core.dxf_utils import collect_entity_geometries
from src.domain.structural_processor import StructuralProcessor

DXF = r"C:\Users\albertorafael.perez\Documents\LT083-LGT-ARQ-FCH-M3-G01-001-Fachada_ejes.dxf"


def main():
    geoms, _ = collect_entity_geometries(ezdxf.readfile(DXF).modelspace())
    proc = StructuralProcessor(geoms)
    ok, report = proc.execute_preprocesar_cadwork()
    assert ok, report
    proc.execute_round_coordinates(0)

    panels = defaultdict(lambda: defaultdict(list))
    errors = []
    for e in proc.get_geometries():
        if re.match(r"^\w[\w ]*_F\d+", e.layer) and "(No Pasante)" not in e.layer:
            errors.append(f"capa {e.layer}: panel F debería ser No Pasante")
        m = re.match(r"^(.*?)_([A-Z]\d+)", e.layer)
        if m:
            kind = "MONTANTE" if m.group(1).startswith("MONTANTE") else m.group(1)
            panels[m.group(2)][kind].extend(e.segments)

    for pid, d in panels.items():
        t = d["TESTERO"][0]
        ax = 0 if abs(t[3] - t[0]) > abs(t[4] - t[1]) else 1
        mons = d["MONTANTE"]
        hor = [
            (k, min(s[ax], s[ax + 3]), max(s[ax], s[ax + 3]), s[2])
            for k in ("DURMIENTE", "TESTERO", "DINTEL", "ALFEIZAR", "CADENETA")
            for s in d.get(k, [])
        ]
        for k, a, b, z in hor:
            for p in (a, b):
                if not any(abs(m[ax] - p) <= 1 and min(m[2], m[5]) - 1 <= z <= max(m[2], m[5]) + 1 for m in mons):
                    errors.append(f"{pid}: extremo {k} suelto en {p:.0f} z={z:.0f}")
        for m in mons:
            x = m[ax]
            z0, z1 = sorted((m[2], m[5]))
            for z in (z0, z1):
                on = [k for k, a, b, hz in hor if a - 1 <= x <= b + 1 and abs(hz - z) <= 1]
                if not on:
                    errors.append(f"{pid}: montante {x:.0f} extremo z={z:.0f} sin horizontal")
                elif on == ["CADENETA"]:
                    errors.append(f"{pid}: montante {x:.0f} z={z:.0f} apoyado solo en cadeneta")
            for k, a, b, hz in hor:
                if k in ("DINTEL", "ALFEIZAR") and a + 1 < x < b - 1 and z0 + 1 < hz < z1 - 1:
                    errors.append(f"{pid}: montante {x:.0f} ({z0:.0f}-{z1:.0f}) atraviesa {k} z={hz:.0f}")

    for err in errors[:40]:
        print(err)
    assert not errors, f"{len(errors)} incidencias topológicas"
    print(f"[OK] {len(panels)} paneles sin incidencias")


if __name__ == "__main__":
    main()
