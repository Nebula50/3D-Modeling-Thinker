# Inštalácia 3D Modeling Thinker 0.22.0

Rozbaľ archív Thinker-0.22.0-upgrade.zip. Obsahuje inštalovateľný lokálny marketplace, celý zdroj novej verzie a verifikačné záznamy. Všetky cesty v príkazoch nahraď podľa svojho počítača. Nepotrebuješ klonovať staré vydania na samotné spustenie.

V Codex CLI s podporou pluginov pridaj rozbalený adresár, v ktorom sú priečinky `.agents` a `v0.22.0`.

```bash
codex plugin marketplace add /absolutna/cesta/k/rozbalenemu/adresaru
codex plugin add 3d-modeling-thinker@nebula50
```

Ak už máš marketplace nebula50, over jeho cestu cez `codex plugin marketplace list` a používaj aktualizovaný strom. Pri inštalácii over, že CLI hlási 0.22.0. Fotografie a výrobná dávka sú dve samostatné vstupné cesty.

Pre automatické dávky prejdi do `v0.22.0/skills/parametric-3d-modeling`. Nainštaluj závislosti a nastav Bambu Studio podľa [slovenského návodu](v0.22.0/skills/parametric-3d-modeling/references/p1s.md). Skúšobný manifest je `examples/p1s-30.json`.

V novej verzii sa režim `fine` použije automaticky. Vlastný diel STEP môžeš spracovať cez `[{"id":"diel","step":"diel.step"}]`. Pre veľké priblíženie pridaj k objektu `"quality":"macro"`. Ako prvú skúšku použi [postup pre maketu telefónu a kontrolu povrchov](v0.22.0/skills/parametric-3d-modeling/references/surfaces.md). Po aktualizácii začni novú reláciu s nainštalovanou verziou.

Na prenos upgradu do pôvodného repozitára najprv zachovaj svoje lokálne úpravy. Súbory z archívu zodpovedajú cestám od koreňa revízie 6b625d99d9e9d08a6259517f2cfeac3670cb9478. Po zlúčení spusti v koreni `python build_plugin.py`. Vytvorí aj samostatný ZIP so spúšťačom fotografií, TAR.GZ, current.tar.gz a SHA256SUMS. Na tento krok potrebuješ pôvodné examples/bmw/BMW.pdf. Staré verzie, historické archívy a pôvodné ukážky ostávajú v repozitári. Odkazy v README na ne aj na výsledné distribučné súbory sú určené pre zlúčený repozitár.

[Výsledky, podmienky overenia a limity](verification/surfaces/REPORT.md) · [Zoznam modelov](verification/surfaces/models.csv)
