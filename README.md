SALT fitting for Roman PIT pipeline

Fits a SALT model (SALT3-NIR by default) with [sncosmo](https://sncosmo.readthedocs.io) to Roman supernova light
curves, one object per parquet file, and writes one row per object. It runs the same way on a laptop and as a sharded
AWS Batch job of the SNPIT characterization pipeline (`snpit_char_aws`, stack `salt`).

## Install

```bash
git clone https://github.com/Roman-Supernova-PIT/salt-fit
cd salt-fit
pip install -e ".[dev]"        # add the "aws" extra to read and write s3:// paths
```

## Run

```bash
salt-fit-run lightcurves/*.parquet --out fits.parquet
salt-fit-run --file-list objects.lst --out fits.parquet         # a file list, one path per line
python -m salt_fit lightcurves/*.parquet --out fits.parquet     # the same as salt-fit-run
salt-fit-run --help                                             # every option
```

The inputs are light-curve files, file lists (`--file-list`, which may be given more than once), or both. A file
list may have any name; it names one light-curve file per line, blank lines and lines starting with `#` are ignored,
and a relative path is read relative to the list's folder. Both may be local or `s3://`. A file named twice,
directly or through a list, is refused.

## Input: one parquet file per object

- **Rows** are the observations. The column names are the ones sncosmo accepts (for example `mjd`, `band`, `flux`,
  `flux_err`). Band names may be upper or lower case (`F062` or `f062`).
- **Zero point:** the file's own zero-point column (`zp`, `zpt`, ...) and zero-point-system column (`zpsys`, ...)
  are used as they are. `--zp` and `--zpsys` replace them for every row (the SNANA test files need
  `--zp 27.5 --zpsys ab`); a file that lacks one of them, with no option given, gets a `failed` row saying so.
- **Metadata** of the file (as astropy writes it) holds the object's information:

  | Key (default) | Option | Meaning |
  |---|---|---|
  | `name` | `--id-key` | The object's id (required) |
  | `redshift_helio` | `--z-key` | The redshift, fixed in the fit. Missing or NaN: the redshift is fitted within `--z-bounds` (or the object is skipped with `--no-fit-missing-z`) |
  | `mwebv` | `--mwebv-key` | Milky Way E(B-V), applied with the F99 law and R_V 3.1. Missing or NaN: 0 is used and the row's `message` says so |

Rows with a non-finite flux or a non-positive error are dropped. Bands that the model does not cover at the redshift
(over the whole of `--z-bounds` when the redshift is fitted) are dropped and named in the output.

## Output: one row per input file

`--out fits.parquet` writes one file. With `--n-shards N`, each shard (`--shard-index`, or the variable
`AWS_BATCH_JOB_ARRAY_INDEX` that AWS Batch sets) fits every N-th file and writes `part-NNNNN-of-MMMMM.parquet` in the
folder given by `--out`.

Every row has `status` (`ok`, `failed`, `skipped_few_points`, `skipped_few_bands`, `skipped_no_z`) and `message`. A
fit gives `z` with `z_source` (`input` or `fit`) and `z_err`, `t0`, `x0`, `x1`, `c` with their errors and
covariances, `mb` and `mb_err` (peak rest-frame Bessell B, AB), `chisq`, `ndof`, the points, bands and rest-frame
phases used, and the model and sncosmo versions. The file's metadata key `salt_fit` records, as JSON, the
salt-fit version, the settings given that differ from the defaults, and the shard. A failed object never stops the others; the command exits 0 once the
output is written.

## Plots

```bash
pip install -e ".[plot]"
salt-fit-plot fits.parquet --out-dir plots
```

One PNG per object (`<object_id>.png`), one panel per band: the data as the fit saw them (zero point applied,
unusable rows and dropped bands removed) and the fitted model, for rows with status `ok`. Rows whose input cannot be
read are reported and skipped (exit code 1).

## Tests

```bash
pytest           # the fit tests download the SALT3-NIR model and the Roman bands on first use
ruff check . && ruff format --check .
mypy
```

`tests/test_snana_files.py` also fits a folder of SNANA-simulated test light curves and fails on catastrophic fits
(status not `ok`, x0 <= 0, chi2/ndof > 3, huge errors, t0, x1 or c far from SNANA's own values in the files'
metadata). The files are not in the repository; the test is skipped unless their folder is given:

```bash
SALT_FIT_TEST_DATA=/path/to/output_parquet pytest tests/test_snana_files.py
```
