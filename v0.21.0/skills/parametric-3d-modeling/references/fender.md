# Samostatná rekonštrukcia blatníka

Spusti príkaz z priečinka skillu:

```bash
PYTHONPATH=scripts python -m recon3d fender blatnik.json revizia-01
```

Vyber rovnaký ľavý alebo pravý blatník na každom zábere. Použi pohľady s viditeľným celým dielom. Hlavný bočný pohľad musí zobrazovať súvislý pás medzi hornou hranou a podbehom. Nadväzujúce diely, svetlomet, pneumatika a medzera okolo kolesa patria mimo masky. Skontroluj uložené masky pri členitom pozadí a lesklom laku.

## Vstup

Projekt prijíma polia RECON3D pre fotky, kalibráciu, hĺbku a stereo. Príklad pre merané podklady v milimetroch:

```json
{
  "scene_units": "mm",
  "control_grid": [7, 5],
  "side_view": 0,
  "iterations": 8,
  "views": [{
    "photo": "bok.jpg",
    "mask": "blatnik.png",
    "depth": {"array": "hlbka.npy", "measured": true},
    "camera": {
      "size": [640, 480],
      "K": [[500,0,320],[0,500,240],[0,0,1]],
      "R": [[1,0,0],[0,1,0],[0,0,1]],
      "t": [0,0,0]
    }
  }]
}
```

Hodnoty kamery nahraď kalibráciou fotografie. Pri dvoch perspektívnych záberoch môže postup vypočítať polohy kamier z prekrývajúcej sa textúry a odhadnúť hĺbku stereom. Metrická automatická kalibrácia potrebuje známu základňu. Na hladkom laku alebo pri malej spoločnej ploche môžu byť potrebné registrované kamery a externá hĺbka.

Pre každý pohľad sú dostupné tieto zdroje masky:

- `mask` označuje samotný panel. Pri `parts` sa použije zvolená trieda z používateľovho ONNX modelu alebo z mapy označení cez `face_to_label` a projektové `part_id`.
- `fender_roi` určuje približný rámček `[x,y,šírka,výška]` v pôvodnej fotke. GrabCut alebo CPU segmentácia z neho odhadne obrys dielu podľa obrazu.
- Pri zadanom `surface` a registrovaných kamerách môže plugin sám premietnuť východiskovú plochu do jednotlivých záberov a v odhadnutých rámčekoch vyhľadať panel. Identita dielu pochádza z registrovanej plochy, triedy alebo rámčeka.

## Tvar a spoje

Bez vstupnej plochy plugin priradí súradnice UV cez pás medzi horným a spodným okrajom skutočnej masky a preloží hĺbkové body samostatnou NURBS plochou. Priebeh podbehu vychádza z pozorovania. Vydutie a vnútorné zakrivenie vychádzajú z hĺbky. Pri úprave dodaj `surface` ako NPZ s kontrolnými bodmi, váhami, stupňami a uzlami v registrovaných súradniciach vozidla. Samostatný panel je otvorená plocha.

Pre prelis zadaj vo viacerých pohľadoch rovnaké normalizované UV body a ich fotografické pozície, napríklad `"crease_points":[{"uv":[0.50,0.35],"pixel":[312.5,171.5]}]`. Pozorovania posúvajú kontrolné body plochy. Odlesk vyžaduje overenie iným pohľadom alebo hĺbkou. Pri dostupnej samotnej siluete je vnútorný tvar slabo určený.

Voliteľné `"seams":{"start":{"surface":"sused.npz","order":2}}` zarovná začiatok v smere U s koncom susednej plochy. `end` pripojí koniec k začiatku ďalšej plochy. Poradie 1 vyžaduje spoločnú dotyčnicu, poradie 2 aj spojitú krivosť. Potrebné sú kompatibilné uzly v smere V a jednotkové váhy. Riadky určujúce spoj ostávajú počas korekcie zamknuté. Cez skutočnú škáru svetlometu alebo nárazníka spoj nezadávaj.

## Kontrola

Optimalizátor upravuje kontrolné body blatníka, porovnáva siluetu, dostupné hĺbky a projekcie označených bodov a zachová revíziu s nižšou chybou. Susedné plochy sú vstupné referencie. Výsledný adresár obsahuje editovateľnú plochu, sieť, hlavné krivosti, kontúry, masky, render z kamery každej fotografie, mapy chýb a report. Render vzniká zo znovu načítanej siete. Presnosť exportu v milimetroch a zhoda s fotografovaným dielom majú samostatné ukazovatele.
