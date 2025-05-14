This code is submitted for the purpose of reproducing the experimental results in the paper "Fair PCA, One Component at a Time". The code is written in Python 3 (and tested in Python 3.9). The Authors are not responsible for any errors that might occur in the code, if used for any other purpose than reproducing the results in the paper.
The current implementation is a prototype and may be subject to future changes. 

## 🔧 Setup Instructions
To get started: 
* Clone repository.
* Run: `conda env create -f environment_mgSVs.yml` . 
* Then activate the environment with: `conda activate multigroupSVS` . 

## 📁 Repository Structure
```
FairPrincipalComponents/
│
├── data_utils.py             # Custom data utilities. 
├── baseline_bicriteria.py    # Uses the code of Song et al. "On Socially Fair Low-Rank Approximation and Column Subset Selection" provided by the authors.
├── baseline_fairpca.py       # Implementation of the SDP-based approach introduced in Samadi et al. "The Price of Fair PCA: One Extra Dimension". 
├── environment_mgSVs.yml     # Conda environment setup file. 
├── README.md                 # Project documentation. 
├── duality_gap_experiments.py          #  Script to reproduce the experiments monitoring duality gap.
└── example_script_multigroupSVS.py           # Example script for our method.
├── two_groups_experiments.py          #  Script to reproduce the experiments with two groups.  
└── multiple_groups_experiments.py           # Script to reproduce the experiments with more than two groups.
└── fairsvslib.py           # Implementation of our method. 
└── preprocess_separately.py           # Utils for data preprocessing.
└── root_finders.py           # Root-finding techniques used by the algorithm tailored to the two-group case.
```

## 📌 Note 
Unfortunately, running the SDP solver requires a valid MOSEK licence that we are not allowed to share. Therefore, to run the experiment involving the SDP solver, you need to a valid MOSEK licence. We have freely obtained a licence for academic purposes. 
