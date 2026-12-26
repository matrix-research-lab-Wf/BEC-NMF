# BEC-NMF

**Learning graph weights from class margins for semi-supervised image clustering with nonnegative matrix factorization**

BEC-NMF uses held-out and return class margins to weight candidate graphs. The resulting class evidence guides a nonnegative factorization. The decoder uses the labeled class proportions to balance predictions.

## Run the method (MATLAB R2019a)

Open this folder in MATLAB. The synthetic smoke test requires no downloaded data.

~~~matlab
demo_bec
% After preparing data/COIL20.mat:
[prediction,H,W,model] = main('COIL20',20260627,'data');
~~~

The entry point normalizes rows, constructs candidate graphs with bec_graph_pool_r2019a, fits bec_nmf_r2019a for 45 iterations, then calls bec_decode. Prediction indices follow the unlabeled rows in input order. The four original MATLAB files also remain in BEC-NMF-release-01.zip. Use the repository root for the full release.

## Benchmark inputs and masks

Supply one MAT file per dataset named as in datasets.csv, with fea (samples by features, flattened images in row-major order) and gnd (class labels). The benchmark uses specific subsets and row orders. For source collections see [HLPNMF](https://github.com/ljisxz/HLPNMF) and [UCI Optical Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits). Check the source terms before use. Original images and external baseline implementations are not bundled. PIE and MNIST use the CMU_PIE_fac and MNIST_Han geometry identifiers internally.

Check inputs before comparing results. SHA-256 in datasets.csv covers the unnormalized feature array as row-major little-endian float64 and the sorted-unique, one-based class indices as little-endian int64. A different ordering or subset changes the hashes.

- splits/NAME.csv has one row per sample and 20 columns in ascending seed order, 20260627 through 20260646. A 1 denotes a labeled sample. Each class contributes 10 percent rounded up.
- splits/ratios/NAME.csv contains separate masks for the label-ratio study. Its five consecutive blocks of 20 columns correspond to 5, 10, 15, 20 and 30 percent in that order. Within each block the seed order is the same. The 10 percent block differs from the main protocol. Both formats are headerless.

## Reproduce summaries and plots from saved runs

~~~sh
python -m pip install numpy pandas matplotlib scipy
python reproduce.py
# Optional: also verify the nine MAT inputs
python reproduce.py data
~~~

The script checks keys and split coverage and writes means, sample standard deviations and plots to generated/. These are analytical redraws from the run tables. Image examples and embedding layouts are outside this script. The script does not retrain the models. No raw data are required for the first command after installation.

| File in results/ | Contents |
|---|---|
| main.csv | 9 datasets x 14 methods x 20 splits, six clustering metrics |
| timing.csv | Runtime in seconds and cluster counts |
| label_ratio.csv | 4 datasets, 5 label percentages, 14 methods |
| noise.csv | 3 datasets, 10 methods, two corruptions. Ratio is the percentage of images affected |
| sensitivity.csv | Propagation iterations and regularization multipliers |
| iterations.csv | Objective and scores at selected iterations |
| scale.csv | MNIST and PIE subsets, runtime and peak memory in MiB |
| ablation.csv | Component and parameter controls. BEC denotes the full method |
| candidates.csv, weights.csv | Candidate margins, weights and split diagnostics. Blank correlations are undefined |
| factor.csv, mechanism.csv | Paired factorization and decision diagnostics |

ACC and NMI in the main, ratio and noise tables are fractions. As a cross-check, the BEC-NMF mean ACC over the 300 runs per corruption is 93.37% for salt-and-pepper noise and 96.82% for block occlusion.
