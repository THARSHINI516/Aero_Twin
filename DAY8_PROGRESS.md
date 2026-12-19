# AeroTwin – Day 8 Progress Report

**Date:** 2026-12-11
**Branch:** Thilagavathi
**Scope:** Heatmap and colour gradient on 3D turbine mesh (Mid-Review UI)

---

## Day 8 Objective

Map predicted temperature scalar values to a smooth, accurate colour
gradient (heatmap) on the 3D turbine blade mesh, satisfying the
Mid-Review UI rendering requirement.

---

## Implementation: Temperature Heatmap on 3D Mesh

### File: `frontend/src/components/TurbineViewer.jsx`

#### Colour mapping function: `tempToColor(t)`

Maps a normalised temperature value `t ∈ [0, 1]` to an RGB colour
using the standard engineering heatmap (identical to Tecplot and
ParaView default):

```
t = 0.00–0.25 : Blue  → Cyan    (cool region)
t = 0.25–0.50 : Cyan  → Green
t = 0.50–0.75 : Green → Yellow
t = 0.75–1.00 : Yellow→ Red     (hot region)
```

#### Vertex colouring function: `applyHeatmap(geometry, tempFn)`

- Iterates over every vertex of the `BufferGeometry`.
- Calls `tempFn(x, y, z)` to compute normalised temperature at each
  vertex position.
- Writes the resulting RGB colour into a `Float32Array`.
- Attaches the array as a `color` attribute on the geometry.
- `meshStandardMaterial` with `vertexColors={true}` renders the
  per-vertex gradient on the actual mesh surface.

Applied to: **20,081 triangles** of the real GE EEE HPT geometry
(`hpt.STL`).

#### Temperature patterns (selectable)

Five physically-motivated patterns available via the dashboard:

| Pattern | Description |
|---|---|
| Axial + Spanwise Gradient | Hotter at leading edge, slight tip heating |
| Leading-Edge Hot | Temperature decreases toward trailing edge |
| Tip Heating | Temperature increases toward blade tip |
| Pressure Side | Gradient across suction-to-pressure side |
| Uniform High | Uniform hot (testing) |

#### Temperature legend overlay

HTML overlay in the top-right corner showing:
```
850 K  → Blue  (cool)
1013 K → Cyan
1150 K → Green
1300 K → Yellow
1450 K → Red   (hot)
```
Range 850–1450 K matches representative HPT wall-temperature
operating conditions.

#### Fallback geometry

If `hpt.STL` fails to load, a procedural twisted-cylinder blade with
the same vertex colouring is used automatically.

### File: `frontend/src/components/Controls.jsx`

X, Y, Z, Time sliders (0.00–1.00 step 0.01) with live readout.
Provides the spatial coordinate inputs that will drive the backend
temperature prediction once the API is connected.

---

## Technical Verification

| Check | Result |
|---|---|
| `tempToColor` function implemented | ✅ |
| `applyHeatmap` applies to every vertex | ✅ |
| `vertexColors={true}` on meshStandardMaterial | ✅ |
| Heatmap applied to real hpt.STL geometry | ✅ 20,081 triangles |
| Temperature legend overlay | ✅ 850–1450 K scale |
| 5 selectable heatmap patterns | ✅ |
| OrbitControls: rotate, zoom, pan | ✅ |
| Procedural fallback with heatmap | ✅ |
| Production build passes | ✅ |
| Dev server serves page and STL (HTTP 200) | ✅ |

---

## Mid-Review UI Checklist

| Requirement | Status |
|---|---|
| 3D canvas configured | ✅ |
| Turbine blade geometry displayed | ✅ Real GE EEE HPT |
| Temperature mapped to colour gradient | ✅ Blue→Red per vertex |
| Smooth accurate heatmap on mesh | ✅ |
| Rotation, zoom, viewing angles | ✅ OrbitControls |

---

## Limitations

- Heatmap patterns are physically-motivated demo functions.
- Live PINN predictions will replace them once the backend API is
  connected (Day 9).
- The temperature scale (850–1450 K) is representative of HPT
  operating conditions but is not derived from the actual PINN output
  for this demo.

---

## Files

```
frontend/src/components/TurbineViewer.jsx   updated: heatmap + legend
frontend/src/components/Controls.jsx         updated: X/Y/Z/Time sliders
DAY8_PROGRESS.md                             this file
```
