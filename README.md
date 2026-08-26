# Overview
ESMBoost: a protein language model-informed framework for cell–cell communication inference and therapeutic target prioritization

## The pipeline of ESMBoost
![Alt](Figure1.png)

## The LRI prediction workflow
![Alt](Figure2.png)
## Data
1. Dataset 1-Dataset 4 are ligand-receptor interaction datasets
2. scRNA-seq can obtain from [GEO datasets](https://www.ncbi.nlm.nih.gov/gds)
3. ESM-2 model=“esm2 t33 650M UR50” ([ESM-2](https://huggingface.co/facebook/esm2_t33_650M_UR50D))

## Environment
Install python3.9 for running this model. And these packages should be satisfied:

 - pytorch == 1.13.1
 - numpy $\approx$ 1.19.5
 - pandas $\approx$ 1.1.5
 - scikit-learn $\approx$ 0.24.2
 - py-boost == 0.5.2
 - transformers == 4.38.1
## Usage
Default is 5-fold cross validation on Dataset 1-Dataset 4 . To run this model for LRI identification：
```
python LRI_classifiy.py
```
Extracting features for ligand and receptor by ESM-2, to run:
```
python Feature_extract.py
```
Extracting CCC scoring by a Gaussian mixture model, to run:
```
python CCC_inference.py
```
