# RECON3D 0.19 • fotografie, diely a overenie

Príkazy spúšťaj z priečinka `skills/parametric-3d-modeling`. V shelli nastav `export PYTHONPATH=scripts`, v PowerShelli `$env:PYTHONPATH="scripts"`. Použi Python 3.11 alebo 3.12, NumPy, SciPy a na fotografie Pillow. Pri fotografii začni [postupom pre klasický chat](chat.md). Pre samostatné príkazy nižšie potrebuješ príslušné závislosti a modely. Skutočnú dostupnosť zisťuj na stroji, kde pobeží výpočet.

```bash
python scripts/local_workstation.py --project . doctor --verify --models models
python -m recon3d template
python -m recon3d --diagnostic-log chyba-01.json pipeline projekt.json revizia-01
```

Z príkazu template ulož ako projekt hodnotu poľa `template`. Vymeň cesty a predvolené odhady. Každý beh potrebuje nový výstupný priečinok. Pipeline kontroluje vstupy, počíta geometriu a zhrnie výsledok. Správu `report.json`, masky, mapy chýb a `preview.png` čítaj spolu. Nezávisle over siluetu, orientačné body každého dielu a hĺbku. Na overenie presnosti uprednostni pohľad alebo meranie nepoužité pri optimalizácii.

## Fotografické podklady

Po schválenom stiahnutí vie voliteľný ONNX Runtime vykonať SAM 2.1 Tiny a Depth Anything V2 Small na CPU. Príkaz fetch overí kontrolné súčty konkrétnej verzie váh. Používaj dôveryhodný priečinok. Pravidlá distribúcie váh platia oddelene.

```bash
python -m recon3d fetch-photo-models models
python -m recon3d photo-parts bok.jpg oblasti.json masky --models models
python -m recon3d photo-depth bok.jpg odhad --models models
```

Príklad obsahu `oblasti.json` pre jeden diel

```json
{"regions":[{"id":2,"name":"blatník","box":[486,334,656,493],"points":[[570,412,1],[560,482,0]]}]}
```

Prispôsob rámček a body konkrétnej fotografii po otočení podľa EXIF. Body s hodnotou 1 patria dielu, 0 označuje okolie. Skontroluj `parts-overlay.png`. Z poľa `parts_input` v reporte vytvor `views[i].parts` a uprav mapovanie identifikátorov siete. Skóre SAM je odhad modelu. Názvy určuje zadanie. Bez podnetov alebo kategórií sa diely automaticky nepomenujú.

Relatívna inverzná hĺbka nemá mierku. Použi `--anchors body.json` s aspoň tromi meraniami [x,y,Z] v súradniciach kamery, odlišnými hĺbkami a stredmi pixelov pri 0,5. Výstup `depth_input` patrí do `views[i].depth` len pri zhodnej kamere a jednotkách. Ponechaj `measured:false`. Na lesklých plochách skontroluj odlesky a mapu dôvery. Dostupnosť checkpointu sama nepotvrdzuje úspešný výpočet.

## Kamerový a rozmerový model

Každý záber má vlastné `K`, skreslenie a pózu. Bez kalibrácie sa používa dostupné EXIF alebo počiatočný predpoklad 55°. Rovnaké body zadávaj v `matches.tracks` ako pole stôp, v každej stope po jednej dvojici [x,y] pre každý záber. Pre chýbajúci bod použi [null,null]. Prvý pohľad musí mať dostatočný prekryv s ostatnými. Kombinuj iba pohľady toho istého auta.

```json
{"bundle_adjustment":{"refine_focal":true,"refine_distortion":false,"refine_registered":false,"max_tracks":360,"max_nfev":45},
 "silhouette_fallback":{"min_iou":0.55,"time_budget_s":20}}
```

Spoločná optimalizácia zachová prvú pózu a dĺžku základne. Explicitnú kalibráciu ponecháva štandardne zamknutú. Pri neúspešnom párovaní doplň do každého neznámeho pohľadu napríklad `"camera_prior":{"eye":[2,-4,1],"target":[0,0,0],"up":[0,0,1],"focal_px":900}` podľa skutočnej polohy. Potrebná je vstupná sieť alebo priestorové hranice a aspoň dva rozličné pohľady. Pri odhade zo siluety sa stereo preskočí.

Pre existujúcu sieť v poli `mesh` použi NPZ, podporované 3MF, STL, trojuholníkový OBJ alebo statický GLB. Trimesh pri GLB prevedie transformácie uzlov z metrov na milimetre, zvislú os na Z a jednotlivé uzly označí ako diely. Import je geometrický. Na zachovanie textúr, animácie a hierarchie ponechaj pôvodný súbor. Pôvodný model sa štandardne opravuje lokálne. `editable_parts` alebo `editable_vertices` obmedzí zmeny. Celkové zarovnanie existujúcej siete vyžaduje výslovné `global_fit:true` bez miestneho obmedzenia. Pri výstupe môže samostatne prebehnúť rovnomerné škálovanie.

Pre mierku zadaj `size_mm` alebo `scale_from_dimensions:true` spolu s `reference_dimensions_mm`. Pole môže obsahovať length, width, height a wheelbase. `reference_axes` určuje poradie osí, predvolene xyz. Rázvor vyžaduje `axle_vertices` s dvojicou stálych indexov stredov náprav. Odchýlky sú v `precision.reference_dimensions`. Meraj šírku jednotne s príslušenstvom alebo bez neho.

### Voliteľná fotogrametria

```bash
python -m recon3d colmap fotografie sfm
python -m recon3d import-colmap sfm/model fotografie import --template projekt.json
python -m recon3d openmvs sfm/model fotografie husty --densify
```

Potrebný je PyCOLMAP a pre posledný krok OpenMVS na PATH. Vstupy otoč podľa EXIF vopred. Importuj len úspešne registrované obrázky. Zadaj `--mm-per-unit` výhradne pri známej mierke. Husté mračno sa vytvára zvlášť. Neúspešná registrácia si vyžaduje inú oporu pre kamery.

## Zostava plôch

Každý diel priprav podľa [postupu pre blatník](fender.md). Projekty musia zdieľať svetové súradnice. Príklad pre `python -m recon3d panels zostava.json vystup`

```json
{"panels":[{"name":"hood","project":"kapota.json"},{"name":"fender","project":"blatnik.json"}],
 "seams":[{"panel":"fender","side":"start","fixed_panel":"hood","order":2}],"export_step":true}
```

Zadávaj iba skutočné súvislé spoje. Škáry nechaj voľné. Vyžadujú sa kompatibilné okraje a bezcyklické poradie. Kontroluj `all_requested_seams_passed`, medzeru, uhol normál a rozdiel krivosti. V jednotlivom projekte panelu možno nastaviť `feedback_contour_px`, `feedback_depth_tolerance`, `localize_feedback` a `mesh_chord_tolerance` v jednotkách scény pre adaptívne delenie. STEP vyžaduje milimetre, CadQuery a OpenCASCADE. Zostava otvorených plôch potrebuje pred tlačou uzavretie.

## Kontrola formátov a obnova

```bash
python scripts/audit_geometry.py regression overenie-cad
python scripts/audit_geometry.py export-stl diel.step diel.stl
python scripts/audit_geometry.py inspect diel.stl --purpose print --assume-mm
blender -b --factory-startup --python-exit-code 1 --python scripts/audit_assets.py -- fixture overenie-materialov
blender -b --factory-startup --python-exit-code 1 --python scripts/audit_assets.py -- inspect model.glb materialy.json
python -m recon3d project-state save projekt.json --from koncept.json
python -m recon3d project-state watch projekt.json --from koncept.json --interval 5
python -m recon3d project-state list projekt.json
python -m recon3d project-state recover projekt.json --output obnoveny.json
python -m recon3d benchmark --faces 100000 1000000 5000000 --render-size 160 --timeout 600 --output vykon.json
```

Spojenie a oprava STL sú prípustné pri jednom zamýšľanom telese. Otvory alebo pohyblivé diely vyžadujú samostatné posúdenie. Geometria s neúplným overením Open3D zostáva na kontrolu. Skontroluj aj hrúbku stien, tlačovú plochu a slicer. Tolerancia 0,001 mm patrí digitálnemu porovnaniu exportu. OBJ v skúške používa mm, import do Blenderu násobí súradnice 0,001. OBJ stráca hierarchiu a časť PBR máp. Na ich uchovanie použi overený GLB.

Watch sleduje platný koncept JSON do zastavenia. Obnova chráni projektové dáta JSON a cesty. Zdrojové fotografie a siete zálohuj osobitne. Benchmark meria dávkové spracovanie. Ovládanie okna, históriu krokov a Undo vo Fusion treba preveriť v pripojenej aplikácii.
