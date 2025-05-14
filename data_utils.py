import numpy as np 
import preprocess_separately

def makerealdata_full_rank_gaussian(n,m, loc, scale):
    D = np.random.normal(loc, scale, size=(n,m))
    return D


def makerealdata_full_rank_uniform(n,m):
    D = np.random.uniform(0,1, size=(n,m))
    return D


def fair_dataset_loader_duality(dataset):    
    if dataset=='compas':
        matrices=preprocess_separately.preprocess_compas_dataset_three_groups()
    elif dataset=='communities':
        matrices=preprocess_separately.preprocess_communities_dataset_four_groups()
    elif dataset == "random3": 
        m = 50
        n = 10 
        A = generate_matrix(m,n)
        B = generate_matrix(m,n)
        C = generate_matrix(m,n)
        matrices = [A,B,C] 
    elif dataset == "random4": 
        m = 50
        n = 10 
        A = generate_matrix(m,n)
        B = generate_matrix(m,n)
        C = generate_matrix(m,n)
        D = generate_matrix(m,n)
        matrices = [A,B,C,D] 
    elif dataset == "random5": 
        m = 50
        n = 10 
        A = generate_matrix(m,n)
        B = generate_matrix(m,n)
        C = generate_matrix(m,n)
        D = generate_matrix(m,n)
        E = generate_matrix(m,n)
        matrices = [A,B,C,D,E] 
    elif dataset == "random6": 
        m = 50
        n = 10 
        A = generate_matrix(m,n)
        B = generate_matrix(m,n)
        C = generate_matrix(m,n)
        D = generate_matrix(m,n)
        E = generate_matrix(m,n)
        F = generate_matrix(m,n)
        matrices = [A,B,C,D,E,F] 
    else: 
        print("Wrong dataset name.")
    return matrices


def fair_dataset_loader_multiple_groups(dataset):    
    if dataset=='compas':
        matrices=preprocess_separately.preprocess_compas_dataset_three_groups()
    elif dataset=='communities':
        matrices=preprocess_separately.preprocess_communities_dataset_four_groups()
    else: 
        print("Wrong dataset name.")
    return matrices


def fair_dataset_loader(dataset):
    ''' 
    read data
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
    elif dataset=='mepsh181':
        A,B=preprocess_separately.preprocess_meps_h181_dataset()
    elif dataset=='mepsh192':
        A,B=preprocess_separately.preprocess_meps_h192_dataset()
    else: 
        print("Wrong dataset name.")
        
        
    return A,B
    
    
    
   
