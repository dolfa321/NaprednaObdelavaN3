# Semanticna segmentacija besedila (U-Net)

Implementacija prirejene U-Net arhitekture za semanticno segmentacijo umetno generiranega
besedila na fotografijah. Podrobno porocilo (opis metode, grafi, rezultati) je v
[`porocilo.ipynb`](porocilo.ipynb).

## Datoteke

- `generate_dataset.py` - generiranje parov (slika, maska) iz DIV2K fotografij: nakljucno
  ozadje, nakljucna tekstura besedila, nakljucna pisava/velikost/debelina, augmentacija.
- `unet.py` - arhitektura mreze (`UNetLite`, PyTorch).
- `train_unet.py` - ucna zanka, validacija, testiranje (IoU/Dice), vizualizacija napovedi
  (na umetnih in na realnih fotografijah).
- `porocilo.ipynb` - glavno porocilo/notebook, ki uvozi zgornje module in izvede celoten
  postopek (priprava podatkov -> gradnja mreze -> ucenje -> testiranje -> vizualizacija).
- `run_with_config.py`, `config_smoke.json`, `config_normal.json`, `run_smoke.bat`,
  `run_normal.bat` - pomozni skripti za lokalen zagon `train_unet.py` iz ukazne vrstice
  (brez notebooka).
- `diagnose_preds.py`, `eval_thresholds.py` - pomozni diagnosticni skripti.
- `gpu.py`, `check_env.py`, `README_GPU.md` - samo za lokalno ucenje na AMD GPU (DirectML na
  Windows); niso potrebni na Google Colabu (tam se uporabi CUDA).

## Kako naucim model

**Najenostavneje: Google Colab.** Odprite `porocilo.ipynb` v Google Colabu (File -> Open
notebook -> GitHub, ali ga nalozite rocno), nastavite Runtime -> Change runtime type -> GPU,
in poganjajte celice po vrsti (Runtime -> Run all). Notebook sam poklonira repozitorij (ce
tece na Colabu), namesti odvisnosti, prenese DIV2K, generira ucne/testne slike, zgradi in
nauci mrezo ter izpise vse grafe in metrike. Ni potrebnega GUI-ja.

**Lokalno (brez notebooka):**

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python generate_dataset.py            REM generira out_dataset/ iz DIV2K_train_HR / DIV2K_valid_HR
python train_unet.py                  REM ucenje + testiranje + vizualizacija (env: BATCH_SIZE, LR, MAX_EPOCHS, IMAGE_SIZE)
```

ali s pripravljenimi konfiguracijami:

```bat
run_smoke.bat      REM hiter test cevovoda (10 epoh, majhen batch)
run_normal.bat      REM polno ucenje (1000 epoh, batch 32)
```

Podatkovno zbirko DIV2K (`DIV2K_train_HR.zip`, `DIV2K_valid_HR.zip`) prenesete z
https://data.vision.ee.ethz.ch/cvl/DIV2K/ in razpakirate v korenski mapi projekta.

## Oddaja

Za oddajo pripravite `naloga.zip`, ki vsebuje `porocilo.ipynb`, njegov HTML izvoz
(`porocilo.html`, `Runtime/File -> Download -> .html` po izvedbi vseh celic na Colabu ali
`jupyter nbconvert --to html porocilo.ipynb`) in vse `.py` datoteke iz tega repozitorija.
