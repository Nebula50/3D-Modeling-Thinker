# Fotografie v bežnom chate (0.22.0)

Pri požiadavke „Spusti priložený ZIP“ použi fotografie a zadania používateľa z tohto chatu. Ukážkové súbory nepoužívaj ako náhradu. Ak chýbajú vstupy, presne ich pomenuj. Pri viacerých objektoch najprv priraď fotky k jednotlivým modelom.

    python 3d-modeling-thinker-0.22.0.zip foto.jpg –offline –require-sam
    python chat_start.py --photos a.jpg b.jpg c.jpg --output-dir priebeh --offline --require-sam

Výstupný priečinok môžeš vynechať. Pri spustení ZIPu priamo v pracovnom priečinku s práve jedným obrázkom možno vynechať aj názov fotky. V iných prípadoch zadaj konkrétne cesty. Spúšťač prijme aj dlhé pomlčky z mobilu. Pri viacerých súboroch čítaj priebeh/progress.json a výstupy view-001, view-002 a ďalšie. Stav complete označuje ukončenie dávky. Skontroluj počty succeeded aj failed. Pri chybe jednej snímky ďalšie pokračujú. Každú masku skontroluj a pri zadaní modelovania pokračuj geometriou a overením exportu.

## Spustenie a kompatibilita

Najprv zisti, ktoré súbory naozaj otvorí Python. Zoznam súborov pluginu potvrdzuje obsah balíka. Prístup ku knižniciam overí až skutočný výpočet. Fotografie zostanú vo výpočtovom prostredí.

1. Ak má Python priamy prístup k pluginu, spusti prvý príkaz z priečinka tejto zručnosti.
2. Keď chat nedokáže preniesť binárne súbory, použi oficiálny [ZIP 0.22.0](https://github.com/Nebula50/3D-Modeling-Thinker/raw/refs/tags/v0.22.0/3d-modeling-thinker-0.22.0.zip) priložený k správe ako dátový súbor. Druhý príkaz spustí dôveryhodný ZIP priamo. Rozbalí len výpočtové skripty, váhy a najviac jednu knižnicu podľa verzie Pythonu. Použi skutočnú cestu prílohy a rovnaké umiestnenie cache pre ďalšie fotografie.
3. Ak je dostupný iba text, prenes [chat_start.py](../scripts/chat_start.py) ako jediný súbor do pracovného adresára. Tretí príkaz overí obsah prílohy ešte pred spustením kódu z archívu. Prijme aj overené staršie balíky 0.21.0 a 0.20.x. Bez prílohy a s povoleným internetom možno použiť štvrtý príkaz.
4. Bez prílohy aj bez siete použi posledný príkaz. Výsledkom bude orientačná maska OpenCV alebo SciPy. Vždy skontroluj jej obrys aj tiene. Ak používateľ výslovne žiada SAM, pridaj od začiatku --require-sam. Bez prístupu k váham potom spúšťač skončí hlásením SAM_REQUIRED. Neopakuj neúspešné prenosy. Na použitie SAM v takomto chate potrebuje používateľ priložiť jeden ZIP spolu s fotografiami.

Vyber jeden príkaz podľa prostredia. Pre každý pohľad zvoľ nový výstupný priečinok.

    python scripts/chat_start.py foto.jpg vysledok --offline
    python 3d-modeling-thinker-0.22.0.zip foto.jpg vysledok --offline --require-sam
    python chat_start.py foto.jpg vysledok --archive balik.zip --require-sam
    python chat_start.py foto.jpg vysledok --download
    python chat_start.py foto.jpg vysledok --offline --box 48 185 1152 730

Skontroluj report.json, najmä transport, backend, sam2_used a pri SAM aj runtime_source. Ak je dostupná cesta engine_scripts, obsahuje aj ďalšie skripty RECON3D. Neupravuj overenú cache. Pri importe nastav PYTHONDONTWRITEBYTECODE=1. Maska je podklad pre ďalšie modelovanie. Pokračuj rekonštrukciou, kontrolou a náhľadom skutočnej geometrie.

Plugin obsahuje ONNX Runtime 1.23.2 pre bežný CPython 3.11 až 3.13 na Linuxe x86_64 s glibc od 2.27. Overí SHA-256 vybranej distribúcie a skontroluje uložené súbory pri každom použití. Na podporovaných počítačoch nepotrebuje pip. Nasledujúce možnosti doctor, --models a --kit patria pôvodnému skriptu cloud_photo.py. Príkaz doctor uvádza dostupnosť systémovej knižnice aj stav pribalenej verzie. O úspešnom výpočte rozhoduje report.json po spustení auto. Skontroluj sam2_used, runtime_source a runtime_cache_hit. Pri ďalších fotografiách ponechaj rovnakú cache.

Súradnice príkladu nahraď podľa fotky orientovanej pomocou EXIF. Bez rámika algoritmus použije takmer celý záber. Pre diely priprav napríklad tento súbor.

    {"regions":[{"id":1,"name":"koleso","box":[570,471,702,716],"points":[[634,601,1],[579,480,0]]}]}

- Vstupom je lokálna fotografia. Na server s váhami sa neposiela. Potrebné sú Python, NumPy, Pillow a SciPy. OpenCV je voliteľné. Vyhradený proces skúsi SAM 2.1 Tiny na CPU raz, predvolený limit je 105 sekúnd.
- Vyberie modely z --models, RECON3D_ONNX_MODELS, assets/models, používateľskej cache alebo priečinka models. Pred načítaním kontroluje SHA-256 všetkých štyroch súborov SAM. Pri povolenom prístupe na internet môže doplniť chýbajúce váhy z Hugging Face a ONNX Runtime 1.23.2 cez pip do vlastného adresára bez zmeny globálnych balíkov. Pri obmedzenom prístupe pridaj --offline. Pre dočasnú zapisovateľnú cache použi --cache.
- Ak nie sú k dispozícii pribalené súbory a používateľ priložil starší Thinker-SAM-CPU.zip, použi --offline --kit CESTA_K_ZIP. Vedľa fotografie, v aktuálnom priečinku a v /mnt/data sa hľadá aj automaticky podľa presného názvu. Zo ZIP sa čítajú len známe súbory s overeným SHA-256. Balík obsahuje aj distribúcie ONNX Runtime pre CPython 3.11 až 3.13 na Linuxe x86_64 s kompatibilným glibc. Vyžaduje základné knižnice a povolenie načítať natívnu knižnicu. Pri inom systéme použi už nainštalovaný kompatibilný ONNX Runtime.
- Ak SAM zlyhá, bežné modelovanie pokračuje cez OpenCV GrabCut alebo odhad pozadia zo snímky pomocou SciPy. Pri nejasnom výsledku uprav body, vyber vhodnejší výrez alebo priprav kontrolovanú ručnú masku. Pri výslovnej požiadavke na SAM pridaj --require-sam. Tento režim pri zlyhaní nevydá náhradný výsledok. Nepovažuj kontrolu importu za úspešnú segmentáciu.
- Pozri overlay.png a report.json. Použi jeho pole mask ako cestu v príslušnom pohľade projektu. Pri samostatných dieloch priraď cestu labels do parts.labels a over zhodu face_to_label s identifikátormi modelu. Maska dielu nesmie nahradiť celú siluetu vozidla. Každý part-ID.png obsahuje samostatnú masku pred vyriešením prekrytia.
- Pokračuj podľa [návodu na rekonštrukciu](reconstruction-audit.md). Odchýlky premeraj po exporte pri pevnej kamere. Porovnaj obrys aj orientačné body dielov. Oddelene uvádzaj ručné referencie, merané rozmery a odhady. Používateľovi odovzdaj skutočný model a náhľad z jeho exportu.
