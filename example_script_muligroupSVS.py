from fairsvslib import *
import sys
import random 
from data_utils import makerealdata_full_rank_gaussian, makerealdata_full_rank_uniform
from sklearn import datasets
import pandas as pd 
import numpy as np 
import scipy 
from sklearn.preprocessing import LabelEncoder
from sklearn.datasets import fetch_openml
from surprise import Reader, Dataset, SVD
from sklearn.preprocessing import StandardScaler
import os 
import preprocess_separately

def fair_dataset_loader(dataset):
    
    '''
    Load dataset 
    Parameters:
    -----------
    dataset: (str) name of the dataset 
    
    Returns:
    -----------
    A : numpy.ndarray
        The first input matrix for multigroup SVs.
    B : numpy.ndarray
        The second input matrix for multigroup SVs. 
  
    '''
    
    if dataset=='heart':
        A,B=preprocess_separately.preprocess_heart_dataset(to_normalize=False)
    elif dataset=='adult':
        A,B=preprocess_separately.preprocess_adult_dataset()
    elif dataset=='german':
        A,B=preprocess_separately.preprocess_german_credit_dataset()
    elif dataset=='credit':
        A,B=preprocess_separately.preprocess_credit_card_dataset()
    elif dataset=='student':
        A,B=preprocess_separately.preprocess_student_perf_dataset()
    elif dataset=='compas':
        A,B=preprocess_separately.preprocess_compas_dataset()
    elif dataset=='communities':
        A,B=preprocess_separately.preprocess_communities_dataset()
    elif dataset=='recidivism':
        A,B=preprocess_separately.preprocess_recidivism_juvenile_dataset()
    else: 
        print("Wrong dataset name.")
    return A,B

    
if __name__ == '__main__': 
    
    data_string = sys.argv[1] 
    output_dir = sys.argv[2]         
    
    N_rep = 10  
    A,B =  fair_dataset_loader(data_string)
    
    A = np.asarray(A).astype(float) 
    B = np.asarray(B).astype(float) 
    
    smallest_rank = min(np.linalg.matrix_rank(A), np.linalg.matrix_rank(B))
    
    if smallest_rank > 8: 
        d = 8 
    else: 
        d = smallest_rank - 1 
 
   
    # normalize  
    scaler = StandardScaler()    
    A = scaler.fit_transform(A)    
    B = scaler.fit_transform(B)    

    # run experiments storing the results 
    for i in range(N_rep): 
                
        output_file_base = output_dir + "/" + data_string + "_" + str(i) 
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        run_multigroup_svd(A, B, d, output_file_base)
    
    
