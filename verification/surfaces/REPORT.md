# Overenie jemnosti povrchov v 3D Modeling Thinker 0.22.0

## Výsledok

Na rohu testovacej makety sa najväčšia odchýlka z nameraných bodov znížila o 93,7 % v predvolenom režime. Na vonkajšom prstenci fotoaparátu klesol najväčší priehyb úsečky oproti kruhu o 82,1 %. Zlepšenie je prítomné v súradniciach znovu otvoreného 3MF. Zmena normál nezmenila tieto čísla.

| Meranie | 0.21.0 | 0.22.0 fine | 0.22.0 macro |
|---|---:|---:|---:|
| Počet úsekov na jeden prstenec | 140 | 331 | 547 |
| Najväčší uhlový krok | 2,5714° | 1,0876° | 0,6581° |
| Priehyb na prstenci Ø 15,61 mm | 0,001965 mm | 0,000352 mm | 0,000129 mm |
| Horný ľavý roh v pohľade zozadu | 0,042250 mm | 0,002648 mm | 0,001048 mm |
| Počet vzoriek na rohu | 872 | 4 824 | 15 232 |
| Počet trojuholníkov | 23 096 | 62 538 | 116 202 |
| Veľkosť 3MF v bajtoch | 262 110 | 820 477 | 1 571 909 |

Všetky tri varianty vznikli z jedného STEP. Skript [phone_fidelity.py](../../v0.22.0/skills/parametric-3d-modeling/examples/phone_fidelity.py) vytvoril skúšobnú maketu podľa [výkresu iPhonu 14 Pro od Apple](https://developer.apple.com/download/files/accessories/dimensional-drawings/iphone-14-pro.pdf). Základ tela má 71,45 × 147,46 × 7,85 mm. S ovládacími prvkami a optikou je obálka 72,50 × 147,46 × 12,03 mm. Rohy interpolujú kóty pomocou Bézierovej krivky so spojitým smerom a nulovou krivosťou na prechode do rovných strán. Hĺbky otvorov, stupne objektívov, niektoré polohy a skosenia sú návrhové odhady. Maketa nie je certifikovaná na návrh puzdra. Slúži na súkromné overenie pluginu.

## Metóda a obmedzenia

* [baseline.py](baseline.py) spúšťa pôvodné funkcie solid a plate z 0.21.0. Nová verzia používa vstup step a profily fine a macro v dvoch samostatných skúšobných priečinkoch. Jednotlivé varianty sa nepoužili na publikovanie ani ako samostatné katalógové návrhy.
* [compare.py](compare.py) číta tri výsledné 3MF. Kontroluje skutočné hrany po celom obvode všetkých troch prstencov v z = 11,79 mm. Meria radiálnu vzdialenosť stredu každej hrany od kružnice. Na vonkajšej zvislej ploche horného ľavého rohu sa porovnávajú tri stredy hrán a ťažisko každého trojuholníka s nezávisle vyhodnotenou návrhovou krivkou. [Údaje pre jednotlivé prstence a roh](comparison.json) vyjadrujú vzorkované digitálne chyby. Skutočná presnosť telefónu a tlačiarne sa nemerala.
* Detailné porovnávacie rendery zachovávajú rovnaké svetlo, kameru, vzorkovanie a mierku. Používajú pravidlo normál príslušnej verzie. Normály v novom OBJ a náhľadoch sú vážené uhlami a oddelené na lomoch od 20°. Prehliadače STL a 3MF môžu mať vlastný spôsob tieňovania.
* Lokálne spresnenie vytiahnutých plôch pridalo v režime fine 64 trojuholníkov. Maketa s pôvodnou širokou priehlbinou vyvolala upozornenie na previs. Finálna drážka široká 0,60 mm zachovala obrys a odstránila upozornenie. Oba finálne varianty prešli kontrolou topológie, prenosu 3MF, STL, OBJ aj STEP a reálnym slicovaním bez varovaní.
* [Výsledok fine](phone-fine.json) má pre P1S v Bambu Studio 02.09.02.65 pri tryske 0,4 mm, PLA a výške vrstvy 0,12 mm odhad 58 minút 17 sekúnd, 37,47 g a 100 vrstiev. [Výsledok macro](phone-macro.json) obsahuje samostatné merania. Ide o simuláciu. Fyzická tlač, osadenie a schválenie platformou sa nevykonali. Interné skóre nepotvrdzuje autorstvo ani právo zverejniť odvodený tvar.
* Režim fine je automatický pre nové CAD modely. Pri starých polygonálnych podkladoch chýba analytická krivka. Presné obnovenie vyžaduje pôvodný CAD alebo dostatočné merania. Vlastné filtrovanie šumu funguje na výslovnú voľbu pre organické siete a môže ovplyvniť textúru. [Postupy a limity](../../v0.22.0/skills/parametric-3d-modeling/references/surfaces.md) uvádzajú aj maximálnu veľkosť dielu a hustoty mriežok.

## Regresie a inštalácia

* [Automatizované testy](tests.txt) zahŕňajú 139 úspešných testov vrátane piatich skúšok mobilného spúšťača. Jedno upozornenie AnyIO sa týka budúcej zmeny v pytest. Overil sa aj [OpenSCAD](openscad.txt) na prstenci s priemerom 15,61 mm. Opätovné načítanie STL potvrdilo 2 656 trojuholníkov, uzatvorenú sieť a nulový počet otvorených hrán.
* [Dávka 30 návrhov](batch.json) obsahovala 33 dielov vrátane 29 CAD telies. Bambu Studio otvorilo a slicovalo 33 tlačových 3MF bez varovania. Všetky návrhy skončili v stave review, s najnižším skóre 88,74. Na 29 CAD telesách bola najväčšia nameraná odchýlka od nosnej plochy 0,002667 mm. Chyba rozmeru obálky dosiahla najviac 0,000900 mm. Po prenose všetkých dielov bol najväčší lokálny posun v STL 0,0000108 mm a v OBJ nulový. [CSV](models.csv) a [kompletné záznamy](models.json) zostavil [collect.py](collect.py).
* Meranie prebehlo v Linuxe s Pythonom 3.12 na cloudovom CPU. Dva pracovné procesy spracovali dávku za 330,6 s pri súbežnom spustení ďalších testov. Najvyššia procesná hodnota RSS bola 952 224 KiB. Čísla nepredpovedajú výkon na konkrétnom Xeone alebo GPU. Jemnejšia sieť zväčšuje súbory aj nároky na spracovanie.
* [Build](build.txt) prečítal obsah oboch distribučných archívov a porovnal každý súbor so zdrojom. [Inštalácia](installation.txt) prebehla cez Codex CLI s dočasným CODEX_HOME. Obidva výstupy makety z nainštalovaného pluginu mali po otvorení presne rovnaké vrcholy a indexy ako vo vývojovom priečinku. [Offline skúška ZIP](zip-smoke.json) spracovala vzorový obrázok cez SAM 2.1 Tiny na CPU.
