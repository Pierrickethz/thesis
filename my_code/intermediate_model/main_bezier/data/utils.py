"""
    Misc. data utilities (plotting, train test split, etc.)
    Contains:
        - test_train_split function: splits the dataset into train and test sets
        - show_images function: plots some samples from the dataset
        - calc_dist function: calculates the distance between each point on the airfoil
        - plot_images_dists function: plots the distances between coordinates for samples from the dataset
        - get_coords function: gets the airfoil coordinates from the dataframe
"""
import matplotlib.pyplot as plt
import torch
import os
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
import pandas as pd
import numpy as np


def data_splitter(inp_paras, airfoils, aoas, trainval_test_split=0.85, train_val_split=0.95, random_seed=42):
    """ Splits numpy data into train, test and validation sets """
    # Shuffle the dataset
    shuffle(inp_paras, airfoils, aoas, random_state=random_seed)
    # Split the train and validation set from the test set
    inp_paras_train, inp_paras_test, airfoils_train, airfoils_test, aoas_train, aoas_test = train_test_split(inp_paras, airfoils, aoas, train_size=trainval_test_split, random_state=random_seed)
    # Further split the train set into train and validation sets
    inp_paras_train, inp_paras_val, airfoils_train, airfoils_val, aoas_train, aoas_val = train_test_split(inp_paras_train, airfoils_train, aoas_train, train_size=train_val_split, random_state=random_seed)

    return inp_paras_train, inp_paras_test, inp_paras_val, airfoils_train, airfoils_test, airfoils_val, aoas_train, aoas_test, aoas_val

def show_images(dataset, num_samples=20, cols=4, figsize=(15,15)):
    """ Plots some samples from the dataset """
    plt.figure(figsize=figsize) 
    for i, img in enumerate(dataset):
        if i == num_samples:
            break
        img = img.cpu().numpy()
        plt.subplot(num_samples//cols + 1, cols, i + 1)
        plt.plot(img[0,:], img[1,:] , 'k-', linewidth=2)
        plt.xlim(0, 1)
        plt.ylim(-0.11,0.14)
        plt.axis('equal')
        plt.axis('off')

def calc_dist(img):
    """ Calculates the distance between each point on the airfoil """
    dist = torch.zeros(img.shape[-1])
    for i in range(img.shape[-1]):
        if i == img.shape[-1]-1:
            dist[i] = torch.norm(img[:,i] - img[:,0])
        else:
            dist[i] = torch.norm(img[:,i+1] - img[:,i])

    return dist

def plot_images_dists(dataset, num_samples=20, cols=4, figsize=(15,15)):
    """ Plots the distances between coordinates for samples from the dataset """
    plt.figure(figsize=figsize)
    for i, img in enumerate(dataset):
        if i == num_samples:
            break
        img = img.cpu().numpy()
        plt.subplot(num_samples//cols + 1, cols, i + 1)
        dist = calc_dist(torch.tensor(img))
        plt.axis('off')
        plt.plot(torch.arange(0, dist.shape[0]), dist, 'k-', linewidth=1)
        plt.xlim(-10, dist.shape[0] + 10)

def get_coords(df):
    # Get the airfoil coordinates

    case_nums = df['case_num'].unique()
    airfoil_coords_list = []
    case_num_list = []
    slice_num_list = []
    for case_num in case_nums:
        # Get the dataframe for the current case number
        df_case = df[df['case_num'] == case_num]
        # Fet the slice numbers for the current case number
        slice_nums = df_case['slice_num'].unique()
        # Loop over each slice number
        for slice_num in slice_nums:
            # Get the dataframe for the current slice number
            df_slice = df_case[df_case['slice_num'] == slice_num]
            # Get the airfoil coordinates for the current slice number
            airfoil_coords_x = df_slice['CoordinateX'].values
            airfoil_coords_y = df_slice['CoordinateY'].values
            airfoil_coords = np.vstack((airfoil_coords_x, airfoil_coords_y)).T
            # Append the airfoil coordinates to the list
            airfoil_coords_list.append(airfoil_coords)
            # Append the case number to the list
            case_num_list.append(case_num)
            # Append the slice number to the list
            slice_num_list.append(slice_num)

    airfoil_coords = np.array(airfoil_coords_list)
    case_num = np.array(case_num_list).astype(int)
    slice_num = np.array(slice_num_list).astype(int)
    return airfoil_coords, case_num, slice_num

def calc_area(x,y):
    # Calculate the area of a polygon
    # Polygon is a list of (x,y) pairs.
    # This function returns the area
    
    n = len(x)
    area = 0.0
    
    for i in range(n):
        if i == 0:
            j = n-1
        else:
            j = i-1
        area += x[j]*y[i]
        area -= y[j]*x[i]
        
    area = abs(area)/2.0
    
    return area

def get_data_from_df(df,df_scalars):
    # Get all associated values from the dataframe

    case_nums = df['case_num'].unique()
    slice_nums = df['slice_num'].unique()
    airfoil_coords_list = []
    case_num_list = []
    slice_num_list = []
    initial = []
    final = []
    param_list = []
    function_eval_list = []

    for case_num in case_nums:
        # Get the dataframe for the current case number
        df_case = df[df['case_num'] == case_num]
        df_scalar_case = df_scalars.loc[case_num]
        # Fet the slice numbers for the current case number
        slice_nums = df_case['slice_num'].unique()
        # Loop over each slice number
        
        # Get the case parameter dict for the current case (same for all slices in the case)
        case_params = df_scalar_case['case_params']
        mach_case = case_params['mach']
        re_case = case_params['reynolds']
        mycl_case = case_params['mycl']
        area_case = case_params['v'] # area ratio 
        # Get the area of the initial airfoil
        df_slice_0 = df_case[df_case['slice_num'] == 0]
        airfoil_coords_x = df_slice_0['CoordinateX'].values
        airfoil_coords_y = df_slice_0['CoordinateY'].values
        area_initial = calc_area(airfoil_coords_x,airfoil_coords_y)

        case_param_list = np.array([mach_case, re_case, mycl_case, area_case,-9999,area_initial])

        # Get the values for the scalar quantities for each slice in the case
        non_sens_iters = df_scalar_case['non_sens_iters'] 
        cd_vals = df_scalar_case['cd_vals']
        cl_vals = df_scalar_case['cl_vals']
        alphas = df_scalar_case['alpha']
        cl_con= df_scalar_case['cl_con']
        vol_con = df_scalar_case['vol_con']

        for slice_num in slice_nums:
            # Get the dataframe for the current slice number
            df_slice = df_case[df_case['slice_num'] == slice_num]
            # Get the airfoil coordinates for the current slice number
            airfoil_coords_x = df_slice['CoordinateX'].values
            airfoil_coords_y = df_slice['CoordinateY'].values
            airfoil_coords = np.vstack((airfoil_coords_x, airfoil_coords_y)).T
            # Append the airfoil coordinates to the list
            airfoil_coords_list.append(airfoil_coords)
            # Append the case number to the list
            case_num_list.append(case_num)
            # Append the slice number to the list
            slice_num_list.append(slice_num)

            # Get the parameters for the current slice number
            if slice_num == 0 and not(non_sens_iters[0] == 0):
                case_param_list[4] = 2.5
                function_eval_list.append(np.array([-9999,-9999,2.5,-9999,-9999]))
            else:
                # Get the iteration index for the current slice number (where non_sens_iters == slice_num)
                slice_id = np.where(non_sens_iters == slice_num)[0][0]
                case_param_list[4] = alphas[slice_id]
                function_eval_list.append(np.array([cd_vals[slice_id][0],cl_vals[slice_id][0],alphas[slice_id][0],cl_con[slice_id][0],vol_con[slice_id][0]]))
            
            param_list.append(case_param_list.copy())

            if slice_num == 0:
                initial.append(True)
            else:
                initial.append(False)
            
            if slice_num == slice_nums[-1]:
                final.append(True)
            else:
                final.append(False)
    airfoil_coords = np.array(airfoil_coords_list)

    # Get indicies related values
    case_num = np.array(case_num_list).astype(int)
    slice_num = np.array(slice_num_list).astype(int)
    initial = np.array(initial)
    final = np.array(final)
    # Concatenate the indicies related values into a single array
    indicies = np.vstack((case_num, slice_num, initial, final)).T

    # Get the case parameters from the list of numpy arrays into a single numpy array
    case_params_out = np.array(param_list)

    # Get the function evaluations
    function_evals = np.array(function_eval_list)

    return airfoil_coords, case_params_out, function_evals, indicies

def load_all_npy_data(folder_path, prefixes=['train','test','val']):

    train_load_prefix = prefixes[0]
    test_load_prefix = prefixes[1]
    val_load_prefix = prefixes[2]

    train_coords_load_name = train_load_prefix + '_coords.npy'
    test_coords_load_name = test_load_prefix + '_coords.npy'
    val_coords_load_name = val_load_prefix + '_coords.npy'

    train_case_nums_load_name = train_load_prefix + '_case_nums.npy'
    test_case_nums_load_name = test_load_prefix + '_case_nums.npy'
    val_case_nums_load_name = val_load_prefix + '_case_nums.npy'

    train_slice_nums_load_name = train_load_prefix + '_slice_nums.npy'
    test_slice_nums_load_name = test_load_prefix + '_slice_nums.npy'
    val_slice_nums_load_name = val_load_prefix + '_slice_nums.npy'

    train_coords_load_path = os.path.join(folder_path,train_coords_load_name)
    test_coords_load_path = os.path.join(folder_path,test_coords_load_name)
    val_coords_load_path = os.path.join(folder_path,val_coords_load_name)

    train_case_nums_load_path = os.path.join(folder_path,train_case_nums_load_name)
    test_case_nums_load_path = os.path.join(folder_path,test_case_nums_load_name)
    val_case_nums_load_path = os.path.join(folder_path,val_case_nums_load_name)

    train_slice_nums_load_path = os.path.join(folder_path,train_slice_nums_load_name)
    test_slice_nums_load_path = os.path.join(folder_path,test_slice_nums_load_name)
    val_slice_nums_load_path = os.path.join(folder_path,val_slice_nums_load_name)

    airfoils_train = np.load(train_coords_load_path)
    airfoils_test = np.load(test_coords_load_path)
    airfoils_val = np.load(val_coords_load_path)

    case_nums_train = np.load(train_case_nums_load_path)
    case_nums_test = np.load(test_case_nums_load_path)
    case_nums_val = np.load(val_case_nums_load_path)

    slice_nums_train = np.load(train_slice_nums_load_path)
    slice_nums_test = np.load(test_slice_nums_load_path)
    slice_nums_val = np.load(val_slice_nums_load_path)

    return [airfoils_train, airfoils_test, airfoils_val, case_nums_train, case_nums_test, case_nums_val, slice_nums_train, slice_nums_test, slice_nums_val]

def interpolate_encoded(df_scalars, encoded_airfoils, num_samples):
    non_dim_iters = np.linspace(0, 1, num_samples)
    ncpoints = encoded_airfoils.shape[2] # number of control points
    nweights = ncpoints

    ## Get a list of all unique case numbers 'case_num'
    case_num_arr = df_scalars['case_num'].unique()

    num_cases = len(case_num_arr) # number of cases

    CP_x_points = np.zeros((num_cases, num_samples, ncpoints))  # cp (x) for each j iteration (3)

    CP_y_points = np.zeros((num_cases, num_samples, ncpoints))  # cp (y) for each j iteration (3)

    W_points = np.zeros((num_cases, num_samples, nweights))  # w for each j iteration (3)

    Params = np.zeros((num_cases, 6)) # case parameters for each sample

    AoAs = np.zeros((num_cases, num_samples)) # aoas for each sample

    case_ids = np.zeros((num_cases)) # case ids for each sample

    for i in range(len(case_num_arr)):
        # Get the case number
        case_num = case_num_arr[i]

        # Get all the rows with the same case number
        df_sample = df_scalars[df_scalars['case_num'] == case_num]
        
        # Get the ids at which these rows are located, so we can get the encoded airfoils coordinates
        ids = df_sample.index.values

        # Get the iterations for this case
        slice_num_sample = df_sample['slice_num'].unique()

        encoded_airfoils_sample = encoded_airfoils[ids, :, :] # Get the encoded airfoils for this case
        w_sample = encoded_airfoils_sample[:, 0, :] # Weights for this case
        cp_x_sample = encoded_airfoils_sample[:, 1, :] # Control points (x) for this case
        cp_y_sample = encoded_airfoils_sample[:, 2, :] # Control points (y) for this case

        # Get the optimal control points and weights
        w_star = w_sample[-1,:]
        cp_x_star = cp_x_sample[-1,:]
        cp_y_star = cp_y_sample[-1,:]
        aoa_star = df_sample['alpha'].values[-1]

        # Get initial control points and weights
        w_init = w_sample[0,:]
        cp_x_init = cp_x_sample[0,:]
        cp_y_init = cp_y_sample[0,:]
        aoa_init = df_sample['alpha'].values[0]

        # Since the parameters are the same for all slices in a case, we can just get the parameters from the first slice
        mach = df_sample['mach'].values[0]
        reynolds = df_sample['reynolds'].values[0]
        cl_target = df_sample['cl_target'].values[0]
        area_target = df_sample['area_target'].values[0]
        area_initial = df_sample['area_initial'].values[0]
        alpha_opt = df_sample['alpha'].values[-1]

        Params[i,:] = np.array([mach, reynolds, cl_target, area_target, area_initial, alpha_opt])

        # Throw error if the last iteration is not the max iteration
        if slice_num_sample[-1] != np.max(slice_num_sample):
            raise ValueError('Last iteration is not the max iteration')
        
        # Also throw an error if the slice numbers are not in order
        num_slice_sorted = np.sort(slice_num_sample)
        if not np.array_equal(slice_num_sample, num_slice_sorted):
            raise ValueError('Slice numbers are not in order')

        # Get the encoded airfoils for this case
        encoded_airfoils_sample = encoded_airfoils[ids, :, :] # Get the encoded airfoils for this case
        w_sample = encoded_airfoils_sample[:, 0, :] # Weights for this case
        cp_x_sample = encoded_airfoils_sample[:, 1, :] # Control points (x) for this case
        cp_y_sample = encoded_airfoils_sample[:, 2, :] # Control points (y) for this case

        aoas = df_sample['alpha'].values

        num_iters = len(slice_num_sample)
        real_iters = np.linspace(0, 1, num_iters)

        # Interpolate for each weight and control point
        for j in range(cp_x_sample.shape[1]):
            if num_iters < num_samples:
                w_points_interps = np.interp(non_dim_iters, real_iters, w_sample[:,j])
                W_points[i,:,j] = w_points_interps
                cp_x_points_interps = np.interp(non_dim_iters, real_iters, cp_x_sample[:,j])
                CP_x_points[i,:,j] = cp_x_points_interps
                cp_y_points_interps = np.interp(non_dim_iters, real_iters, cp_y_sample[:,j])
                CP_y_points[i,:,j] = cp_y_points_interps
            
            elif num_iters > num_samples:
                interp_range = np.linspace(0, num_iters-1, num_samples)
                interp_range = np.round(interp_range).astype(int)

                W_points[i,:,j] = w_sample[interp_range,j]
                CP_x_points[i,:,j] = cp_x_sample[interp_range,j]
                CP_y_points[i,:,j] = cp_y_sample[interp_range,j]
            
            else:
                W_points[i,:,j] = w_sample[:,j]
                CP_x_points[i,:,j] = cp_x_sample[:,j]
                CP_y_points[i,:,j] = cp_y_sample[:,j]
        
        # Interpolate for the aoas
        if num_iters < num_samples:
            aoa_interps = np.interp(non_dim_iters, real_iters, aoas)
            AoAs[i,:] = aoa_interps
        elif num_iters > num_samples:
            interp_range = np.linspace(0, num_iters-1, num_samples)
            interp_range = np.round(interp_range).astype(int)

            AoAs[i,:] = aoas[interp_range]
        else:
            AoAs[i,:] = aoas

        # Set first and last control points and weights
        W_points[i,0,:] = w_init 
        CP_x_points[i,0,:] = cp_x_init
        CP_y_points[i,0,:] = cp_y_init
        AoAs[i,0] = aoa_init

        W_points[i,-1,:] = w_star
        CP_x_points[i,-1,:] = cp_x_star
        CP_y_points[i,-1,:] = cp_y_star
        AoAs[i,-1] = aoa_star
        
        case_ids[i] = case_num

    # Add an extra dimension W_points, CP_x_points, CP_y_points in between the samples and the weights/control points
    W_points = np.expand_dims(W_points, axis=2)
    CP_x_points = np.expand_dims(CP_x_points, axis=2)
    CP_y_points = np.expand_dims(CP_y_points, axis=2)

    return W_points, CP_x_points, CP_y_points, AoAs, Params, case_ids

def tuple_convert(x):
    if isinstance(x, tuple) or isinstance(x, list):
        return x
    else:
        return (x,)


def load_pkl(load_name, load_folder='optimized_data', output_torch=False, device='cpu'):
    # Loads from the processed_data
    
    # If it is a string, convert to list
    if isinstance(load_folder, str):
        load_folder = ['processed_data',load_folder]
    
    load_path = os.path.join(*load_folder,load_name)

    # Improve compatibility to accept different lengths of data
    with open(load_path, 'rb') as f:
        data = pd.read_pickle(f)
    
    data = tuple_convert(data)

    if output_torch:
        data = [torch.tensor(d).float().to(device) for d in data]

    return data

def save_pkl(data, save_name, save_folder='cebgan_gen'):
    
    # If it is a string, convert to list
    if isinstance(save_folder, str):
        save_folder = ['output_data','generated_airfoils',save_folder]
    
    save_path = os.path.join(*save_folder,save_name)

    with open(save_path, 'wb') as f:
        pd.to_pickle(data, f)

def extract_aoa_df(dfs, output_torch=False, device='cpu'):

    dfs = tuple_convert(dfs)

    aoas = [df['alpha'].values for df in dfs]

    if output_torch:
        aoas = [torch.tensor(aoa).float().to(device) for aoa in aoas]
    
    return aoas

def extract_value_df(dfs, df_key='pct', output_torch=False, device='cpu'):

    dfs = tuple_convert(dfs)

    values = [df[df_key].values for df in dfs]

    if output_torch:
        values = [torch.tensor(value).float().to(device) for value in values]
    
    return values

def extract_params_df(dfs, output_torch=False, device='cpu'):
    """ Returns in order: Mach, Reynolds, Cl, Minimum area 
    Where Minimum area is area_target * area_initial
    @dfs: Tuple or list of dataframes or a single dataframe
    @output_torch: Whether to output as torch tensors
    @device: The device to output to
    """

    dfs = tuple_convert(dfs)

    params = [df[['mach','reynolds','cl_target']].values for df in dfs]
    # min areas:
    min_areas = [df['area_target'].values * df['area_initial'].values for df in dfs]
    params = [np.hstack((param,min_area.reshape(-1,1))) for param, min_area in zip(params, min_areas)]

    if output_torch:
        params = [torch.tensor(param).float().to(device) for param in params]
    
    return params

def extract_clcd_df(dfs, output_torch=False, device='cpu'):
    """ Returns in order: Mach, Reynolds, Cl, Minimum area 
    Where Minimum area is area_target * area_initial
    @dfs: Tuple or list of dataframes or a single dataframe
    @output_torch: Whether to output as torch tensors
    @device: The device to output to
    """

    dfs = tuple_convert(dfs)

    clcd_vals = [df[['cl_val','cd_val']].values for df in dfs]

    if output_torch:
        clcd_vals = [torch.tensor(param).float().to(device) for param in clcd_vals]
    
    return clcd_vals

# get_mean_std = lambda x: (np.mean(x,axis=0), np.std(x,axis=0))
get_mean_std = lambda x: (x.mean(0), x.std(0))

from data.airfoil_dataset import AirfoilDatasetInit, AirfoilDatasetInitTraj, AirfoilDatasetAoAInitTraj, AirfoilDatasetAoAInitTrajPerf, ConditionalDatasetInit

def save_df(data, save_name, save_folder='cebgan_gen'):
    
    # If it is a string, convert to list
    if isinstance(save_folder, str):
        save_folder = ['output_data','generated_airfoils',save_folder]
    
    save_path = os.path.join(*save_folder,save_name)

    with open(save_path, 'wb') as f:
        pd.to_pickle(data, f)


def get_train_test_val_AirfoilDatasetInit(
        load_name_airfoil, load_name_df, load_name_airfoil_init, data_folder_name, device='cpu',
        output_scaled=True
        ):

    # Load the data:
    # Scalar paramater dataframes
    df_scalars = load_pkl(load_name_df, data_folder_name)

    # Extract angle of attack
    aoas_train, aoas_test, aoas_val = extract_aoa_df(df_scalars)

    # Extract all other parameters in order
    params_train, params_test, params_val = extract_params_df(df_scalars)
    # -----------------------------------------------------------

    # Load airfoil coordinates:
    airfoils_train, airfoils_test, airfoils_val = load_pkl(load_name_airfoil, data_folder_name, output_torch=False)
    # -----------------------------------------------------------

    # Load initial airfoil designs:
    airfoils_init_train, airfoils_init_test, airfoils_init_val = load_pkl(load_name_airfoil_init, data_folder_name, output_torch=False)
    # -----------------------------------------------------------

    # Create the dataset:
    if output_scaled:
        params_mean_std = get_mean_std(params_train)
        aoas_opt_mean_std = get_mean_std(aoas_train)
        print('Scaling output by training set (1st in list) mean and std')
    else:
        params_mean_std = (0,1)
        aoas_opt_mean_std = (0,1)
        print('Not scaling output (assumed raw/unscaled input)')
        
    dataset_train = AirfoilDatasetInit(
        airfoils_train, aoas_train, params_train, airfoils_init_train, 
        params_mean_std, aoas_opt_mean_std,
        device=device, output_mode='conditional'
        )
    dataset_test = AirfoilDatasetInit(
        airfoils_test, aoas_test, params_test, airfoils_init_test, 
        params_mean_std, aoas_opt_mean_std,
        device=device, output_mode='conditional'
        )
    dataset_val = AirfoilDatasetInit(
        airfoils_val, aoas_val, params_val, airfoils_init_val, 
        params_mean_std, aoas_opt_mean_std,
        device=device, output_mode='conditional'
        )
    
    return dataset_train, dataset_test, dataset_val

def get_train_test_val_ConditionalDatasetInit(
        load_name_df, load_name_airfoil_init, data_folder_name, 
        params_mean_std, 
        device='cpu'
        ):

    # Load the data:
    # Scalar paramater dataframes
    df_scalars = load_pkl(load_name_df, data_folder_name)

    # Extract all other parameters in order
    params_train, params_test, params_val = extract_params_df(df_scalars)
    # -----------------------------------------------------------

    # Load initial airfoil designs:
    airfoils_init_train, airfoils_init_test, airfoils_init_val = load_pkl(load_name_airfoil_init, data_folder_name, output_torch=False)
    # -----------------------------------------------------------

    # Create the dataset:
    dataset_train = ConditionalDatasetInit(
        params_train, airfoils_init_train, 
        params_mean_std,
        device=device
        )
    dataset_test = ConditionalDatasetInit(
        params_test, airfoils_init_test, 
        params_mean_std, 
        device=device, 
        )
    dataset_val = ConditionalDatasetInit(
        params_val, airfoils_init_val, 
        params_mean_std,
        device=device,
        )
    
    return dataset_train, dataset_test, dataset_val
class scaler:
    def __init__(self, mean_std):
        self.mean = mean_std[0]
        self.std = mean_std[1]

    def transform(self, x):
        if isinstance(x, torch.Tensor):
            mean_temp = torch.tensor(self.mean, dtype=torch.float32).to(x.device)
            std_temp = torch.tensor(self.std, dtype=torch.float32).to(x.device)
            return (x - mean_temp) / std_temp
        else:
            return (x - self.mean) / self.std

    def inverse_transform(self, x):
        if isinstance(x, torch.Tensor):
            mean_temp = torch.tensor(self.mean, dtype=torch.float32).to(x.device)
            std_temp = torch.tensor(self.std, dtype=torch.float32).to(x.device)
            return (x * std_temp) + mean_temp
        else:
            return (x * self.std) + self.mean

def gen_unscaled_from_ConditionalDatasetInit(
        generator, bae, noise, 
        dataset: ConditionalDatasetInit, 
        scaler_params, scaler_aoas, 
        device='cpu',
        T_m = None,
        decode = True
        ):

    params = dataset[:][0].to(device)
    airfoils_init = dataset[:][1].to(device)

    # Scale the parameters back to the original scale
    params_unscaled = scaler_params.inverse_transform(params)

    # Generate_scaled airfoils
    if T_m is not None:
        gen_airfoils_latent, gen_aoas = generator(noise, params, airfoils_init, T=T_m)
    else:
        gen_airfoils_latent, gen_aoas = generator(noise, params, airfoils_init)
    if decode:
        # Convert the airfoils back to coordinates from the latent space
        gen_airfoils = bae.decode_z(gen_airfoils_latent, z_ae_mode=True, denormalize_output=True, normalized_data=False)[0]
    else:
        gen_airfoils = gen_airfoils_latent

    # Scale the generated aoas back to the original scale
    gen_aoas_unscaled = scaler_aoas.inverse_transform(gen_aoas)

    return gen_airfoils, gen_aoas_unscaled, params_unscaled, airfoils_init

def gen_unscaled_AirfoilDatasetInit_from_ConditionalDatasetInit(
        generator, bae, noise, 
        dataset: ConditionalDatasetInit, 
        scaler_params, scaler_aoas, 
        device='cpu',
        T_m = None,
        decode = True
        ):

    gen_airfoils, gen_aoas_unscaled, params_unscaled, airfoils_init = gen_unscaled_from_ConditionalDatasetInit(
        generator, bae, noise, 
        dataset, 
        scaler_params, scaler_aoas,
        device=device,
        T_m = T_m,
        decode = decode
        )

    # Convert to numpy arrays
    gen_airfoils = gen_airfoils.cpu().detach().numpy()
    gen_aoas_unscaled = gen_aoas_unscaled.cpu().detach().numpy()
    params_unscaled = params_unscaled.cpu().detach().numpy()
    airfoils_init = airfoils_init.cpu().detach().numpy()

    unscaled_gen_dataset = AirfoilDatasetInit(
    gen_airfoils, gen_aoas_unscaled, params_unscaled, airfoils_init, 
    inp_paras_mean_std=(0,1), aoas_opt_mean_std=(0,1),
    device=device, output_mode='conditional'
    )

    return unscaled_gen_dataset

def add_pct_id_to_df(df):
    # Step 4: Add alpha_opt, pct, and id to df_new
    case_nums = df['case_num'].unique() # Get the unique case numbers
    df_opt = df.loc[df['final'] == True]
    case_ids = np.arange(len(df_opt.index.values))
    id = 0
    # Initialize the new columns
    df['pct'] = np.nan
    df['case_id'] = np.nan

    # Add a new column for the normalized objective function
    # Loop through the case numbers
    for case_num in case_nums:
        df_case = df.loc[df['case_num'] == case_num]
        # Get the ids that correspond to the rows for the matching case and slice numbers
        ids_case = df_case.index.values

        # Sort the airfoils and dataframe by slice number
        ids = np.arange(len(df_case['slice_num']))
        # Get the ids in order of slice number
        ids = ids[np.argsort(df_case['slice_num'])]

        pcts = np.linspace(0, 1, len(ids))

        # Add to the dataframe
        df.loc[ids_case[ids], 'pct'] = pcts

        case_id_vals = case_ids[id]*np.ones(len(ids))
        df.loc[ids_case[ids], 'case_id'] = case_id_vals

        id += 1
    
    return df

def add_pct_id_to_dfs(dfs, output_torch=False, device='cpu'):

    dfs = tuple_convert(dfs)

    dfs = [add_pct_id_to_df(df) for df in dfs]
    
    return dfs

def extract_airfoils(dfs, airfoils, df_key='final', output_torch=False, device='cpu'):

    dfs = tuple_convert(dfs)
    airfoils_out = [airfoil[df.loc[df[df_key] == True].index.values] for airfoil, df in zip(airfoils, dfs)]

    if output_torch:
        airfoils_out = [torch.tensor(airfoil_out).float().to(device) for airfoil_out in airfoils_out]
    
    return airfoils_out

def get_train_test_val_AirfoilDatasetInitTraj(
        load_name_airfoil_traj, load_name_df, data_folder_name, device='cpu',
        output_scaled=True
        ):

    # Load the data:
    # Scalar paramater dataframes
    df_scalars = load_pkl(load_name_df, data_folder_name)

    # Drop indices
    df_scalars = [df.reset_index(drop=True) for df in df_scalars]

    # Extract add pct and id to df
    if not 'pct' in df_scalars[0].index:
        df_scalars = add_pct_id_to_dfs(df_scalars)

    # Extract angle of attack
    aoas_full = extract_aoa_df(df_scalars)
    aoas_train, aoas_test, aoas_val = extract_airfoils(df_scalars, aoas_full, df_key='final')
    

    # Extract all other parameters in order
    params_train, params_test, params_val = extract_params_df(df_scalars)
    # -----------------------------------------------------------

    # Load airfoil coordinates:
    airfoils_traj = load_pkl(load_name_airfoil_traj, data_folder_name, output_torch=False)
    airfoils_traj_train, airfoils_traj_test, airfoils_traj_val = airfoils_traj
    airfoils_opt_train, airfoils_opt_test, airfoils_opt_val = extract_airfoils(df_scalars, airfoils_traj, df_key='final')
    airfoils_init_train, airfoils_init_test, airfoils_init_val = extract_airfoils(df_scalars, airfoils_traj, df_key='initial')
    # -----------------------------------------------------------

    # Extract pct, case_ids
    pcts_train, pcts_test, pcts_val = extract_value_df(df_scalars, df_key='pct')
    case_ids_train, case_ids_test, case_ids_val = extract_value_df(df_scalars, df_key='case_id')
    # -----------------------------------------------------------

    # Create the dataset:
    if output_scaled:
        params_mean_std = get_mean_std(params_train)
        aoas_opt_mean_std = get_mean_std(aoas_train)
        print('Scaling output by training set (1st in list) mean and std')
    else:
        params_mean_std = (0,1)
        aoas_opt_mean_std = (0,1)
        print('Not scaling output (assumed raw/unscaled input)')
        
    dataset_train = AirfoilDatasetInitTraj(
        airfoils_opt_train, aoas_train, params_train, airfoils_init_train, 
        airfoils_traj_train, case_ids_train, pcts_train,
        params_mean_std, aoas_opt_mean_std,
        device=device,
        )
    dataset_test = AirfoilDatasetInitTraj(
        airfoils_opt_test, aoas_test, params_test, airfoils_init_test, 
        airfoils_traj_test, case_ids_test, pcts_test,
        params_mean_std, aoas_opt_mean_std,
        device=device,
        )
    dataset_val = AirfoilDatasetInitTraj(
        airfoils_opt_val, aoas_val, params_val, airfoils_init_val, 
        airfoils_traj_val, case_ids_val, pcts_val,
        params_mean_std, aoas_opt_mean_std,
        device=device,
        )
    
    return dataset_train, dataset_test, dataset_val

def get_train_test_val_AirfoilDatasetAoAInitTraj(
        load_name_airfoil_traj, load_name_df, data_folder_name, device='cpu',
        output_scaled=True
        ):

    # Load the data:
    # Scalar paramater dataframes
    df_scalars = load_pkl(load_name_df, data_folder_name)

    # Drop indices
    df_scalars = [df.reset_index(drop=True) for df in df_scalars]

    # Extract add pct and id to df
    if not 'pct' in df_scalars[0].index:
        df_scalars = add_pct_id_to_dfs(df_scalars)

    # Extract angle of attack
    aoas_full = extract_aoa_df(df_scalars)
    aoas_traj_train, aoas_traj_test, aoas_traj_val = aoas_full
    aoas_opt_train, aoas_opt_test, aoas_opt_val = extract_airfoils(df_scalars, aoas_full, df_key='final')

    # Extract all other parameters in order
    params_train, params_test, params_val = extract_params_df(df_scalars)
    # -----------------------------------------------------------

    # Load airfoil coordinates:
    airfoils_traj = load_pkl(load_name_airfoil_traj, data_folder_name, output_torch=False)
    airfoils_traj_train, airfoils_traj_test, airfoils_traj_val = airfoils_traj
    airfoils_opt_train, airfoils_opt_test, airfoils_opt_val = extract_airfoils(df_scalars, airfoils_traj, df_key='final')
    airfoils_init_train, airfoils_init_test, airfoils_init_val = extract_airfoils(df_scalars, airfoils_traj, df_key='initial')
    # -----------------------------------------------------------

    # Extract pct, case_ids
    pcts_train, pcts_test, pcts_val = extract_value_df(df_scalars, df_key='pct')
    case_ids_train, case_ids_test, case_ids_val = extract_value_df(df_scalars, df_key='case_id')
    # -----------------------------------------------------------

    # Create the dataset:
    if output_scaled:
        params_mean_std = get_mean_std(params_train)
        aoas_opt_mean_std = get_mean_std(aoas_opt_train)
        print('Scaling output by training set (1st in list) mean and std')
    else:
        params_mean_std = (0,1)
        aoas_opt_mean_std = (0,1)
        print('Not scaling output (assumed raw/unscaled input)')
    
    dataset_train = AirfoilDatasetAoAInitTraj(
        airfoils_opt_train, aoas_opt_train, params_train, airfoils_init_train, 
        airfoils_traj_train, case_ids_train, pcts_train,
        aoas_traj_train,
        params_mean_std, aoas_opt_mean_std,
        device=device,
        )
    dataset_test = AirfoilDatasetAoAInitTraj(
        airfoils_opt_test, aoas_opt_test, params_test, airfoils_init_test, 
        airfoils_traj_test, case_ids_test, pcts_test,
        aoas_traj_test,
        params_mean_std, aoas_opt_mean_std,
        device=device,
        )
    dataset_val = AirfoilDatasetAoAInitTraj(
        airfoils_opt_val, aoas_opt_val, params_val, airfoils_init_val, 
        airfoils_traj_val, case_ids_val, pcts_val,
        aoas_traj_val,
        params_mean_std, aoas_opt_mean_std,
        device=device,
        )
    
    return dataset_train, dataset_test, dataset_val

def get_train_test_val_AirfoilDatasetAoAInitTrajPerf(
        load_name_airfoil_traj, load_name_df, data_folder_name, device='cpu',
        output_scaled=True
        ):

    # Load the data:
    # Scalar paramater dataframes
    df_scalars = load_pkl(load_name_df, data_folder_name)

    # Drop indices
    df_scalars = [df.reset_index(drop=True) for df in df_scalars]

    # Extract add pct and id to df
    if not 'pct' in df_scalars[0].index:
        df_scalars = add_pct_id_to_dfs(df_scalars)

    # Extract angle of attack
    aoas_full = extract_aoa_df(df_scalars)
    aoas_traj_train, aoas_traj_test, aoas_traj_val = aoas_full
    aoas_opt_train, aoas_opt_test, aoas_opt_val = extract_airfoils(df_scalars, aoas_full, df_key='final')

    # Extract all other parameters in order
    params_train, params_test, params_val = extract_params_df(df_scalars)

    # Extract cl and cd
    perf_train, perf_test, perf_val = extract_clcd_df(df_scalars)
    # -----------------------------------------------------------

    # Load airfoil coordinates:
    airfoils_traj = load_pkl(load_name_airfoil_traj, data_folder_name, output_torch=False)
    airfoils_traj_train, airfoils_traj_test, airfoils_traj_val = airfoils_traj
    airfoils_opt_train, airfoils_opt_test, airfoils_opt_val = extract_airfoils(df_scalars, airfoils_traj, df_key='final')
    airfoils_init_train, airfoils_init_test, airfoils_init_val = extract_airfoils(df_scalars, airfoils_traj, df_key='initial')
    # -----------------------------------------------------------

    # Extract pct, case_ids
    pcts_train, pcts_test, pcts_val = extract_value_df(df_scalars, df_key='pct')
    case_ids_train, case_ids_test, case_ids_val = extract_value_df(df_scalars, df_key='case_id')
    # -----------------------------------------------------------

    # Create the dataset:
    if output_scaled:
        params_mean_std = get_mean_std(params_train)
        aoas_opt_mean_std = get_mean_std(aoas_opt_train)
        perf_mean_std = get_mean_std(perf_train)
        print('Scaling output by training set (1st in list) mean and std')
    else:
        params_mean_std = (0,1)
        aoas_opt_mean_std = (0,1)
        print('Not scaling output (assumed raw/unscaled input)')
    
    dataset_train = AirfoilDatasetAoAInitTrajPerf(
        airfoils_opt_train, aoas_opt_train, params_train, airfoils_init_train, 
        airfoils_traj_train, case_ids_train, pcts_train,
        aoas_traj_train, perf_train,
        params_mean_std, aoas_opt_mean_std,
        perf_mean_std,
        device=device,
        )
    dataset_test = AirfoilDatasetAoAInitTrajPerf(
        airfoils_opt_test, aoas_opt_test, params_test, airfoils_init_test, 
        airfoils_traj_test, case_ids_test, pcts_test,
        aoas_traj_test, perf_test,
        params_mean_std, aoas_opt_mean_std,
        perf_mean_std,
        device=device,
        )
    dataset_val = AirfoilDatasetAoAInitTrajPerf(
        airfoils_opt_val, aoas_opt_val, params_val, airfoils_init_val, 
        airfoils_traj_val, case_ids_val, pcts_val,
        aoas_traj_val, perf_val,
        params_mean_std, aoas_opt_mean_std,
        perf_mean_std,
        device=device,
        )
    
    return dataset_train, dataset_test, dataset_val

def save_stats(stats, stats_save_path):
    # If stats_save_path is a list, use os.path.join to join the paths
    if isinstance(stats_save_path, list):
        stats_save_path = os.path.join(*stats_save_path)
    
    mmd_x, mse_x, mmd_alpha, mse_alpha, area_losses = stats

    # Save the stats
    with open(stats_save_path, 'w') as f:
        f.write(f'MMD Airfoil: {mmd_x[0]} +/- {mmd_x[1]}\n')
        f.write(f'MSE Airfoil: {mse_x[0]} +/- {mse_x[1]}\n')
        f.write(f'MMD AoA: {mmd_alpha[0]} +/- {mmd_alpha[1]}\n')
        f.write(f'MSE AoA: {mse_alpha[0]} +/- {mse_alpha[1]}\n')
        f.write(f'Area loss: {area_losses[0]} +/- {area_losses[1]}\n')