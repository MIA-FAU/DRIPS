# DRIPS

**Domain Randomisation for Image-based Perivascular Spaces Segmentation**

DRIPS is a deep-learning framework for automated segmentation of perivascular spaces (PVS) on structural MRI. It was trained with domain randomisation on synthetic data and supports T1w and T2w scans, isotropic and anisotropic. It outputs the PVS posterior probability in the two regions where PVS burden is conventionally reported: the basal ganglia (BG) and the centrum semiovale (CSO).

Inference runs an ensemble of 3D models that are conditioned on the voxel spacing and on the PVS contrast polarity, so a single set of models handles isotropic and anisotropic scans as well as bright (e.g. T2w) and dark (e.g. T1w) PVS. Predictions are averaged over the ensemble and over flip-based test-time augmentation.

DRIPS is distributed as an Apptainer/SIF image (Docker is not supported). Besides the scan, it needs to know the intracranial volume (ICV) and the two ROIs. You can supply these yourself — a binary ICV mask and a ROI mask labelled 1 (BG) and 2 (CSO) — or, if you don't have them, provide a [SynthSeg](https://github.com/BBillot/SynthSeg) parcellation run with `--parc` and DRIPS derives them for you (BG hemisphere-wise: thalamus, caudate, putamen, pallidum and insula, cleaned of CSF and ventral DC and completed with the convex-hull white matter between the nuclei; CSO: cerebral white matter outside BG and away from CSF).

## Requirements

- Apptainer or Singularity
- An NVIDIA GPU and a compatible NVIDIA driver are recommended. CPU inference is supported but can be substantially slower.
- Input image in NIfTI format (`.nii` or `.nii.gz`)
- FreeSurfer ≥ 7.3 (for `mri_synthseg`), as a cluster module, local installation, or container — only needed if you do not supply your own ICV and BG/CSO masks

## Download

Download the current `drips.sif` file from [Google Drive](https://drive.google.com/file/d/1Oa08T3h6fMeLlc5omLL00sj8UU2mlnYc/view?usp=sharing).

## Step 1 — Anatomical masks

DRIPS needs an ICV mask and the BG/CSO ROIs, by either of two routes:

**Option A — bring your own masks.** If you already have them, skip SynthSeg entirely and pass them directly in step 2:

```text
icv.nii.gz    <- binary ICV mask, native space        (--icv-mask)
roi.nii.gz    <- 1 = BG, 2 = CSO, native space        (--roi-mask)
```

**Option B — derive them from SynthSeg.** Run SynthSeg on the input scan **with `--parc`** (the cortical parcellation provides the insula labels that the BG delineation uses); DRIPS then derives the ICV mask and both ROIs from the parcellation:

```bash
mri_synthseg --i t1w.nii.gz --o t1w_synthseg.nii.gz --parc --keepgeom --threads 8
```

**Expected output** — one labelled parcellation (FreeSurfer label values) on the input image's grid:

```text
t1w_synthseg.nii.gz    <- pass this to DRIPS with --synthseg
```

## Step 2 — DRIPS

```bash
apptainer run --nv --bind "$HOME/cases:/data" drips.sif \
  --in /data/t1w.nii.gz \
  --synthseg /data/t1w_synthseg.nii.gz \
  --pvs-contrast hypointense \
  --posterior-bg /data/pvs_posterior_BG.nii.gz \
  --posterior-cso /data/pvs_posterior_CSO.nii.gz
```

**Expected output** — two float32 posterior maps on the input image's grid, zero outside the respective ROI:

```text
cases/
├── pvs_posterior_BG.nii.gz    <- PVS posterior in the basal ganglia ROI
└── pvs_posterior_CSO.nii.gz   <- PVS posterior in the centrum semiovale ROI
```

Useful additions:

- `--posterior PATH` also writes the posterior within the combined BG + CSO ROI (handy for threshold tuning).
- `--out-bg PATH` / `--out-cso PATH` also write binary segmentations (posterior ≥ `--threshold`, default 0.5).
- `--save-icv PATH` / `--save-roi-mask PATH` save the derived ICV mask and the ROI mask (1 = BG, 2 = CSO) for quality control — we recommend reviewing the ROI mask on a few cases per cohort.
- With your own masks (option A), replace `--synthseg` by `--icv-mask /data/icv.nii.gz --roi-mask /data/roi.nii.gz`.

### Recommended: artefact-prone region exclusion

We recommend excluding regions that are known to be problematic and may be highlighted as artefacts, using our [age-matched artefact atlases](https://datashare.ed.ac.uk/handle/10283/8793) registered with FreeSurfer's SynthMorph. One-time setup — pull FreeSurfer's official container and download the atlases:

```bash
apptainer build synthmorph.sif docker://freesurfer/synthmorph:4
wget -O atlases.zip "https://datashare.ed.ac.uk/download/DS_10283_8793.zip?v=226155ee46d225baae10d53cd0460ef8"
unzip atlases.zip -d atlases && rm atlases.zip
```

Per case, pick the template nearest to the participant's age (available: 25, 35, 45, 55, 73, 76, and 92 years), register it to the scan, and warp the paired artefact ROI into native space:

```bash
apptainer exec --nv synthmorph.sif mri_synthmorph register -m joint -j 8 -g \
  -t warp.nii.gz atlases/template_73y.nii.gz t1w.nii.gz
apptainer exec synthmorph.sif mri_synthmorph apply -m nearest \
  warp.nii.gz atlases/template_73y_artefactual_PVSROI.nii.gz exclusion.nii.gz
```

(Drop `--nv` and `-g` on CPU-only systems.) Then add to the DRIPS run:

```bash
  --exclusion-mask /data/exclusion.nii.gz
```

Voxels inside the mask are zeroed in all outputs.

### PVS contrast

`--pvs-contrast` is required: use `hyperintense` for bright PVS (typically T2w) and `hypointense` for dark PVS (typically T1w). Hypointense images are inverted internally before inference, so the models always see bright PVS.

### Model ensemble

By default, three models are ensembled and their posterior probabilities averaged. Use `--models` to select a subset (for example `--models 15` for the fastest single-model run) and `--no-tta` to disable the eight-flip test-time augmentation; both reduce runtime at a small cost in robustness.

## Tuning for your cohort

- **Threshold.** We recommend always comparing outputs at several thresholds on a few representative cases to see which works best for your cohort. The saved posterior maps make this cheap: apply different thresholds to them directly, without re-running inference, and then set `--threshold` accordingly for the full cohort.
- **Noisy scans.** If sensitivity remains too high even at the highest acceptable threshold, we recommend denoising the input scan before segmentation, for example with [DIPY's non-local means (`dipy.denoise.nlmeans`)](https://docs.dipy.org/stable/reference/dipy.denoise.html#dipy.denoise.nlmeans.nlmeans) or [Pierrick Coupé's MRI denoising software](https://sites.google.com/site/pierrickcoupe/softwares/denoising/mri-denoising/mri-denoising-software).

## Options

| Option | Description |
| --- | --- |
| `--in PATH` | Required input 3D NIfTI image. |
| `--synthseg PATH` | SynthSeg `--parc` parcellation; ICV and BG/CSO ROIs are derived from it. |
| `--icv-mask PATH` | Binary native-space ICV mask (with `--roi-mask`, instead of `--synthseg`). |
| `--roi-mask PATH` | ROI mask: 1 = BG, 2 = CSO (with `--icv-mask`, instead of `--synthseg`). |
| `--pvs-contrast hyperintense\|hypointense` | Required. `hyperintense` for bright PVS (typically T2w), `hypointense` for dark PVS (typically T1w). |
| `--posterior-bg PATH` | Required output: posterior in the BG ROI (float32). |
| `--posterior-cso PATH` | Required output: posterior in the CSO ROI (float32). |
| `--posterior PATH` | Optional: posterior within the combined BG + CSO ROI. |
| `--out-bg PATH`, `--out-cso PATH` | Optional: binary segmentations (posterior ≥ threshold). |
| `--threshold FLOAT` | Threshold for the binary outputs; default: `0.5`. |
| `--exclusion-mask PATH` | Optional artefact-exclusion ROI (see the artefact-atlas section); zeroed in all outputs. |
| `--save-icv PATH`, `--save-roi-mask PATH` | Optional: save the derived masks for quality control. |
| `--models LIST` | Models to ensemble; default: `15,18,22`. |
| `--no-tta` | Disable flip-based test-time augmentation. |
| `--overlap FLOAT` | Sliding-window overlap; default: `0.25`. |
| `--device auto\|cuda\|cpu` | Compute device; default: `auto`. |

## GPU check

Before first inference on a new system, verify that the container can access the GPU:

```bash
apptainer exec --nv drips.sif /opt/drips/venv/bin/python - <<'PY'
import torch
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.get_arch_list())
assert torch.cuda.is_available()
print(torch.randn(8, 8, device="cuda").sum())
PY
```

## Citation

If you use DRIPS, please cite:

> Bitar L, Díaz M, Duarte Coello R, et al., Bernal J.  
> *DRIPS: Domain Randomisation for Image-based Perivascular Spaces Segmentation.*  
> medRxiv. 2025. https://doi.org/10.1101/2025.10.22.25337423

## Support

Please report issues through the [GitHub issue tracker](https://github.com/MIA-FAU/DRIPS/issues). Include the command used, relevant error output, and the Apptainer version. Do not upload participant images or other sensitive data.
