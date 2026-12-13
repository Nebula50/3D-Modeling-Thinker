# Modelovanie v bežnom chate

V bežnom chate najprv spusti segmentáciu na prvej fotografii. Ak systém nepozná onnxruntime, plugin má aj vlastnú kópiu. Priložený ZIP sa v podporovanom prostredí nevyžaduje. Pri prenose zachovaj skripty, assets/models aj assets/runtime. Použi lokálny priečinok s právom zápisu. Vážne obmedzenia hostiteľa, napríklad zákaz spustenia Pythonu, treba jasne uviesť.

Plugin obsahuje ONNX Runtime 1.23.2 pre bežný CPython 3.11 až 3.13 na Linuxe x86_64 s glibc od 2.27. Overí SHA-256 vybranej distribúcie a skontroluje uložené súbory pri každom použití. Na podporovaných počítačoch nepotrebuje pip. Príkaz doctor uvádza dostupnosť systémovej knižnice aj stav pribalenej verzie. O úspešnom výpočte rozhoduje report.json po spustení auto. Skontroluj sam2_used, runtime_source a runtime_cache_hit. Pri ďalších fotografiách ponechaj rovnakú cache.

Používateľ môže poslať fotku a napísať „Vytvor 3D model dlhý 160 mm a skontroluj ho podľa fotky.“ Odhadni rámik objektu a spusti výpočet v dostupnom Pythone. Pre ďalšie pohľady použi nový výstupný priečinok a rovnakú cache. Ak sú súbory pluginu dostupné len na čítanie cez obsah zdrojov, prenes potrebné skripty do dočasného adresára so zachovaním štruktúry. Pri priloženej zálohe použi jej priečinok skills/parametric-3d-modeling. Bez vykonávania Pythonu alebo bez prístupu k fotografii nehlás úspešný beh.

    python scripts/cloud_photo.py auto foto.jpg pohlad-01 --offline --box 48 185 1152 730
    python scripts/cloud_photo.py auto foto.jpg diely-01 --offline --hints diely.json --require-sam

Súradnice príkladu nahraď podľa fotky orientovanej pomocou EXIF. Bez rámika algoritmus použije takmer celý záber. Pre diely priprav napríklad tento súbor.

    {"regions":[{"id":1,"name":"koleso","box":[570,471,702,716],"points":[[634,601,1],[579,480,0]]}]}

- Vstupom je lokálna fotografia. Na server s váhami sa neposiela. Potrebné sú Python, NumPy, Pillow a SciPy. OpenCV je voliteľné. Vyhradený proces skúsi SAM 2.1 Tiny na CPU raz, predvolený limit je 105 sekúnd.
- Vyberie modely z --models, RECON3D_ONNX_MODELS, assets/models, používateľskej cache alebo priečinka models. Pred načítaním kontroluje SHA-256 všetkých štyroch súborov SAM. Pri povolenom prístupe na internet môže doplniť chýbajúce váhy z Hugging Face a ONNX Runtime 1.23.2 cez pip do vlastného adresára bez zmeny globálnych balíkov. Pri obmedzenom prístupe pridaj --offline. Pre dočasnú zapisovateľnú cache použi --cache.
- Ak nie sú k dispozícii pribalené súbory a používateľ priložil starší Thinker-SAM-CPU.zip, použi --offline --kit CESTA_K_ZIP. Vedľa fotografie, v aktuálnom priečinku a v /mnt/data sa hľadá aj automaticky podľa presného názvu. Zo ZIP sa čítajú len známe súbory s overeným SHA-256. Balík obsahuje aj distribúcie ONNX Runtime pre CPython 3.11 až 3.13 na Linuxe x86_64 s kompatibilným glibc. Vyžaduje základné knižnice a povolenie načítať natívnu knižnicu. Pri inom systéme použi už nainštalovaný kompatibilný ONNX Runtime.
- Ak SAM zlyhá, bežné modelovanie pokračuje cez OpenCV GrabCut alebo odhad pozadia zo snímky pomocou SciPy. Pri nejasnom výsledku uprav body, vyber vhodnejší výrez alebo priprav kontrolovanú ručnú masku. Pri výslovnej požiadavke na SAM pridaj --require-sam. Tento režim pri zlyhaní nevydá náhradný výsledok. Nepovažuj kontrolu importu za úspešnú segmentáciu.
- Pozri overlay.png a report.json. Použi jeho pole mask ako cestu v príslušnom pohľade projektu. Pri samostatných dieloch priraď cestu labels do parts.labels a over zhodu face_to_label s identifikátormi modelu. Maska dielu nesmie nahradiť celú siluetu vozidla. Každý part-ID.png obsahuje samostatnú masku pred vyriešením prekrytia.
- Pokračuj podľa [návodu na rekonštrukciu](reconstruction-audit.md). Odchýlky premeraj po exporte pri pevnej kamere. Porovnaj obrys aj orientačné body dielov. Oddelene uvádzaj ručné referencie, merané rozmery a odhady. Používateľovi odovzdaj skutočný model a náhľad z jeho exportu.
