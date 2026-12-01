# Data

The code uses the ShanghaiT1DM and ShanghaiT2DM datasets (Zhao et al., *Scientific Data* 2023,
https://doi.org/10.1038/s41597-023-01940-7). They are published on figshare under a CC BY 4.0 licence
(https://doi.org/10.6084/m9.figshare.c.6310860) and are not copied into this repository.

Download the two collections and arrange them like this:

```
data/Shanghai_T1DM/*.xlsx        (12 patients, one file per monitoring record)
data/Shanghai_T2DM/*.xlsx        (100 patients)
data/Shanghai_T1DM_Summary.xlsx  (optional)
data/Shanghai_T2DM_Summary.xlsx  (optional)
```

`realdata/shanghai.py` reads these files, resamples every record to a 15-minute grid and builds the glucose,
insulin and meal channels. Run `python -m pytest` afterwards to check the setup.

## Second cohort: HUPA-UCM

The external validation (`paper1/p1_external.py`) uses the HUPA-UCM diabetes dataset (Hidalgo et al., *Data in
Brief* 55:110559, 2024, https://doi.org/10.1016/j.dib.2024.110559), published on Mendeley Data under a CC BY 4.0
licence (https://doi.org/10.17632/3hbcscwz44.1). Only the 25 preprocessed per-patient files are needed:

```
data/HUPA_UCM/HUPA00xxP.csv      (one file per patient, 5-minute grid, ';'-separated)
```

`realdata/hupa.py` reads them, keeps the CGM values on the sensor's own 15-minute grid, drops values that the
providers filled in by interpolation, and builds the same glucose, insulin (bolus) and meal channels as for the
Shanghai records. `python realdata/hupa.py data` prints a per-patient summary.
