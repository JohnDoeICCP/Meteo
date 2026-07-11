import xarray as xr
import os
import sys
import numpy as np
from sklearn.model_selection import train_test_split,StratifiedShuffleSplit,StratifiedKFold

def get_ERA5_product_data(product_code, year):
    """
    Returns the relevant data for a product: the file where to read it from, the name in the file, and the index of the pressure level
    This is for the ERA 5 dataset received in 2025.
    For now, only returns data for one year.
    """
    if product_code in ["t2m", "u10", "v10", "msl"]:
        if year == 2020:
            return ["2020_t2m, u, v, MSLP/Jan_April_bf29a6dbfd25dc13a25770e1d2227758.nc", "2020_t2m, u, v, MSLP/May_Aug_269c4a3e39036d7b5f47f1ed2fa412cc.nc", "2020_t2m, u, v, MSLP/Sep_Dec_801a606eb371b9541657e027ffc355aa.nc"], product_code, None
        elif year == 2021:
            return ["2021_t2m, u, v, MSLP/Jan_April_9cd991832362c2f4d7ad1625a235de37.nc", "2021_t2m, u, v, MSLP/May_Aug_f19d651384a9ec201e903a8206d924b6.nc", "2021_t2m, u, v, MSLP/Sep_Dec_f7ed0caa7870cf68900e22dce86ba4fc.nc"], product_code, None
        elif year == 2022:
            return ["2022_t2m, u, v, MSLP/Jan_April_da9330f2bfd55b4a42ac406de1669e1b.nc", "2022_t2m, u, v, MSLP/May_Aug_3c5ff5f64fdbaf357d99bf8c8b251dfb.nc", "2022_t2m, u, v, MSLP/Sep_Dec_19a403d18129d795c8fab9ab393e384a.nc"], product_code, None
        elif year == 2023:
            return ["2023_t2m, u, v, MSLP/Jan_April_5ebaa1d7a1e725d8068eeb56603eef28.nc", "2023_t2m, u, v, MSLP/May_Aug_406f516e6fc93a21894da9f7758c0729.nc", "2023_t2m, u, v, MSLP/Sep_Dec_59e5d67799f77658704faaf64aa0c418.nc"], product_code, None
        elif year == 2024:
            return ["2024_t2m, u, v, MSLP/Jan_April_7ea6b40bc3859b7cf75f6c29b541e8fb.nc", "2024_t2m, u, v, MSLP/May_Aug_b4b9bdf64c4bcd208c25bb9d2e82e63a.nc", "2024_t2m, u, v, MSLP/Sep_Dec_6d0961d064264a9c5fa4a5fced6f1b7.nc"], product_code, None
        else:
            raise ValueError(f"No data for year {year} for product {product_code}")
    if product_code == "g500":
        if year == 2020:
            return "Geopotential_500hPa/2020_f3e68f1afc31c3264ed054402e382fb.nc", "z", 0
        elif year == 2021:
            return "Geopotential_500hPa/2021_d365e6611501f22b5e83e074d85d1fdb.nc", "z", 0
        elif year == 2022:
            return "Geopotential_500hPa/2022_da37572cae8bcff2cef0a31f79b81a8a.nc", "z", 0
        elif year == 2023:
            return "Geopotential_500hPa/2023_bc7ee03494801b8367aa6826ceaee98c.nc", "z", 0
        elif year == 2024:
            return "Geopotential_500hPa/2024_57d5f6549da44602443a8f35b03094af.nc", "z", 0
        else:
            raise ValueError(f"No data for year {year} for product {product_code}")
    if product_code == "rh700":
        if year == 2020:
            return "Relative humidity_700hPa/2020_68035d819a70c52d056b80ef77c3f402.nc", "r", 0
        elif year == 2021:
            return "Relative humidity_700hPa/2021_cea184260fc3e4a141d9ffd0ac46fdb7.nc", "r", 0
        elif year == 2022:
            return "Relative humidity_700hPa/2022_5f3f87ca5e7f1f5a0e2c47cf7448e7b4.nc", "r", 0
        elif year == 2023:
            return "Relative humidity_700hPa/2023_9ea35c30661a191cdc0a4f2aa65d619f.nc", "r", 0
        elif year == 2024:
            return "Relative humidity_700hPa/2024_9d34d2accf6fea36f0261e9457796be6.nc", "r", 0
        else:
            raise ValueError(f"No data for year {year} for product {product_code}")
    if product_code == "t500":
        if year == 2020:
            return "T_500hPa/2020_ac36d90aa2700d1493ec54be1016ee81.nc", "t", 0
        elif year == 2021:
            return "T_500hPa/2021_97eb7103b0592382b9ee6d6235a59bf.nc", "t", 0
        elif year == 2022:
            return "T_500hPa/2022_5dd11a146664ee7e692b44ee9db94b9d.nc", "t", 0
        elif year == 2023:
            return "T_500hPa/2023_3ecf8182046b246cb08d2785de8fda20.nc", "t", 0
        elif year == 2024:
            return "T_500hPa/2024_833ed5940fed39110168aceeff1bdb34.nc", "t", 0
        else:
            raise ValueError(f"No data for year {year} for product {product_code}")
    if product_code == "t850":
        if year == 2020:
            return "T_850hPA/2020_4fee132acb87c6cf5dcc1a15e906ad62.nc", "t", 0
        elif year == 2021:
            return "T_850hPA/2021_9244fc86da4167bdaa9f657f35a8d378.nc", "t", 0
        elif year == 2022:
            return "T_850hPA/2022_2eecf1b6f5394d2bafcff563159cbc45.nc", "t", 0
        elif year == 2023:
            return "T_850hPA/2023_1dc95d74a8e4d4d62ad2aecf718aa2b9.nc", "t", 0
        elif year == 2024:
            return "T_850hPA/2024_139a1964cb31b3a5ff6673c43bcba76a.nc", "t", 0
        else:
            raise ValueError(f"No data for year {year} for product {product_code}")
    if product_code == "u850":
        if year == 2020:
            return "wind_U_850hPa/2020_50768ec657d90dbe9028c3a59c1255cf.nc", "u", 0
        elif year == 2021:
            return "wind_U_850hPa/2021_7dfe862b5e7e5e9e5a3855f5ec9c1fb1.nc", "u", 0
        elif year == 2022:
            return "wind_U_850hPa/2022_469544632d7dfb5a38d41e4c590b954e.nc", "u", 0
        elif year == 2023:
            return "wind_U_850hPa/2023_7f502019ee6e9e6e3983b65b805fe55.nc", "u", 0
        elif year == 2024:
            return "wind_U_850hPa/2024_cbc6b2639ec683b5676a153aa79231ce.nc", "u", 0
        else:
            raise ValueError(f"No data for year {year} for product {product_code}")
    if product_code == "v850":
        if year == 2020:
            return "wind_V_850hPa/2020_2fc5df30ffb07878ce822930e9da27d7.nc", "v", 0
        elif year == 2021:
            return "wind_V_850hPa/2021_98fb9b56d6b61e7b012bc4f71d9bcb63.nc", "v", 0
        elif year == 2022:
            return "wind_V_850hPa/2022_497a1fb56e44ab33775ada74f9bbcaa1.nc", "v", 0
        elif year == 2023:
            return "wind_V_850hPa/2023_17fd4840df8c0fd484f0bc115a1e24b6.nc", "v", 0
        elif year == 2024:
            return "wind_V_850hPa/2024_12401abbe29bfd2edcb67e03685b1528.nc", "v", 0
        else:
            raise ValueError(f"No data for year {year} for product {product_code}")

def read_ERA5_data_for_year(data_folder, products, year):
    """
    Given a list of products and a year, reads the data from disk and returns it as a ndarray.
    :param products: list of products as str, in the form of conventional codes (e.g. t2m, t850, u10m, u750 etc.)
    :param year: the year of the data to read (e.g. 2020, 2021, etc.)
    :return: a ndarray with shape: (entries, height, width, num_products)
    """

    features = []
    for product_code in products:
        print(f"Reading product {product_code} for year {year}...")
        files, feature, feature_index = get_ERA5_product_data(product_code, year)
        if type(files) is str:
            netcdf_data = get_netcdf_data(f"{data_folder}/{files}")
            product_data = netcdf_data[feature].values[:, feature_index, :, :] if feature_index is not None else netcdf_data[feature].values
            features.append(np.expand_dims(product_data, axis = -1))
        elif type(files) is list:
            product_data = []
            for file in files:
                netcdf_data = get_netcdf_data(f"{data_folder}/{file}")
                product_partial_data = netcdf_data[feature].values[:, feature_index, :, :] if feature_index is not None else netcdf_data[feature].values
                product_data.append(product_partial_data)
            product_data = np.concatenate(product_data, axis=0)
            features.append(np.expand_dims(product_data, axis = -1))
        else:
            raise ValueError("Unknown type for files: " + str(type(files)))
    return np.concatenate(features, axis=-1)  # shape: (entries, height, width, num_products)


def read_ERA5_data(data_folder, products, years):
    """
    Returns a ndarray with shape: (entries, height, width, num_products) containing the data for the given products and years.
    This is what we call the "raw data".
    """
    if type(years) == list:
        data_per_year = []
        for year in years:
            data_per_year.append(read_ERA5_data_for_year(data_folder, products, year))
        data = np.concatenate(data_per_year, axis=0)
        return data
    else: 
        return read_ERA5_data_for_year(data_folder, products, years)

def get_netcdf_data(path):
    netCDFData = xr.open_dataset(path)
    return netCDFData

def get_ERA5_timestamps_per_year(data_folder, year):
    file, _, _ = get_ERA5_product_data("t500", year)
    netcdf_data = get_netcdf_data(f"{data_folder}/{file}")
    return list(netcdf_data["valid_time"].values) 


def get_ERA5_available_timestamps(data_folder, years):
    """
    Returns a list of timestamps in the same order as the raw data or the list embeddings.
    """
    if type(years) == list:
        timestamps = []
        for year in years:
            timestamps += get_ERA5_timestamps_per_year(data_folder, year)
        return timestamps
    else:
        return get_ERA5_timestamps_per_year(data_folder, years)


def get_timestamp_label_pairs(labels_folder, years):
    # hour+1    mounth    day      hour  label
    #    5        1        1        4      15
    """
    Returns a dictionary where the key is a timestamps and the value the class asociated with the data at that timestamp.
    """
    files = os.listdir(labels_folder)
    files.sort()
    result = {}
    for file in files:
        date = file.split("_")[1].split(".")[0]  # Extract date part from filename  cost733class_2020-01-01.txt=>2020-01-01
        #print(date)
        year, month, day = date.split("-")
        if int(year) in years:
            with open(labels_folder + "/" + file, "r") as f:
                for line in f:
                    parts = line.strip().strip().split()
                    hour = int(parts[3])
                    label = parts[4]
                    timestamp = np.datetime64(f"{year}-{month}-{day}T{hour:02d}:00")
                    result[timestamp] = label
    return result

def timestamps_to_classes(timestamps_list, timestamp_class_dict):
    """
    Returns a list of classes in the same order as the list of timestamps (same order as raw data or the list embeddings).
    """
    classes = []
    for ts in timestamps_list:
        classes.append(timestamp_class_dict[ts])
    return np.array(classes)

def read_days_to_filter(file_with_days_to_filter):
    days_to_filter_out = set()
    with open(file_with_days_to_filter, "r") as f:
        for line in f:
            day = line.strip()
            if day == "": continue
            days_to_filter_out.add(np.datetime64(day))
    return days_to_filter_out

def get_filtered_timestamps(timestamps_list, days_to_filter_out):
    indices_to_keep = [True] * len(timestamps_list)
    for i in range(len(timestamps_list)):
        #np.datetime64(timestamps_list[i], 'D') imi ia ziua ex: 2024-05-15T14:30:55=>2024-05-15
        if np.datetime64(timestamps_list[i], 'D') in days_to_filter_out:
            indices_to_keep[i] = False
    filtered_timestamps = [timestamps_list[i] for i in range(len(timestamps_list)) if indices_to_keep[i]]
    return filtered_timestamps, indices_to_keep

def get_filtered_timestamps_2(timestamps_list, days_to_filter_out):
    indices_to_keep = [True] * len(timestamps_list)
    for i in range(len(timestamps_list)):
        #np.datetime64(timestamps_list[i], 'D') imi ia ziua ex: 2024-05-15T14:30:55=>2024-05-15
        if np.datetime64(timestamps_list[i], 'D') in days_to_filter_out:
            indices_to_keep[i] = False
    filtered_timestamps = [timestamps_list[i] for i in range(len(timestamps_list)) if indices_to_keep[i]]
    unfiltered_timestamps=[timestamps_list[i] for i in range(len(timestamps_list)) if not indices_to_keep[i]]
    return filtered_timestamps, indices_to_keep,unfiltered_timestamps

def read_embeddings_dataset(file_path: str):
    """
    Reads the embeddings dataset from a file.
    :param file_path: path to the file where embeddings dataset is saved
    :return: a numpy ndarray of shape (num_timesteps, num_features), where num_features is the number of features in per embedding.
    """

    #oare nu trebuia validat len(embedding) sa fie egal pt toate randurile??
    #din ce am citit ar crapa codul daca ar fi diferite
    embeddings = []
    with open(file_path, "r") as f:
        for line in f:
            parts = line.strip().split("|")
            embedding_str = parts[1]
            embedding = np.array(list(map(float, embedding_str.split(","))))
            embeddings.append(embedding)
    return np.array(embeddings)  # shape: (num_timesteps, num_features)


def labels_to_classes_dict(labels):
    label_to_class = {}
    cls = 0
    for label in labels:
        if label not in label_to_class:
            label_to_class[label] = cls
            cls += 1
    return label_to_class


'''gives back X_train y_train X_test y_test and inverse_class_dict'''
def fetch_train_test_X_y():
    data_folder = "data/date ERA5/10 parametri_2020-2024_toate zilele" 
    file_with_days_to_filter = "data/days without labels.txt"
    labels_folder = "data/cost733class_v2/WLK"
    years = [2020, 2021, 2022, 2023, 2024]
    products = ["t2m", "t850", "t500", "g500", "u10", "v10", "u850", "v850", "rh700", "msl"]

    embeddings_dataset = "data/embeddings_datasets/autoencoder_embeddings/embed_autoencoder_quad_all_products.txt"

    CURRENT_DIR = os.getcwd()
    
    # Colab vs Laptop check
    #in case you use colab for gpu
    #you have to change the hardcoded path below
    if 'google.colab' in sys.modules:
        PROJECT_ROOT = '/content/your_path'
    else:
        PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

    data_folder=os.path.join(PROJECT_ROOT,data_folder)
    file_with_days_to_filter=os.path.join(PROJECT_ROOT,file_with_days_to_filter)
    labels_folder=os.path.join(PROJECT_ROOT,labels_folder)
    embeddings_dataset=os.path.join(PROJECT_ROOT,embeddings_dataset)

    timestamps_list = get_ERA5_available_timestamps(data_folder, years)
    days_to_filter_out = read_days_to_filter(file_with_days_to_filter)
    filtered_timestamps, indices_to_keep = get_filtered_timestamps(timestamps_list, days_to_filter_out)
    #filtered_timestamps, indices_to_keep,unfiltered_timestamps = get_filtered_timestamps_2(timestamps_list, days_to_filter_out)


    timestamp_class_dict = get_timestamp_label_pairs(labels_folder, years)
    labels_list = timestamps_to_classes(filtered_timestamps, timestamp_class_dict)
    print(labels_list[:30])
    #encode classes as one hot encoding
    labels_class_dict = labels_to_classes_dict(labels_list)

    #asta imi face maparea inapoi la clasele initiale
    inverse_class_dict = {v: k for k, v in labels_class_dict.items()}

    print(f'dictionarul initial: {labels_class_dict}')
    print(f'dictionarul inversat: {inverse_class_dict}')

    #scikit-learn nu lucreaza cu one-hot encoding
    y_simple = np.array([labels_class_dict[label] for label in labels_list])
    print(y_simple[:30])


    embeddings = read_embeddings_dataset(embeddings_dataset)
    filtered_embeddings = embeddings[indices_to_keep]
    #print(filtered_embeddings)

    print(len(days_to_filter_out))
    print(f'days_to_filter_out: {days_to_filter_out}')

    all_indices = np.arange(len(embeddings))

    indices_to_keep=np.array(indices_to_keep)

    X_unlabeled = embeddings[~indices_to_keep]
    print(len(X_unlabeled))
    unlabeled_timestamps = np.array(timestamps_list)[~indices_to_keep]

    #Cu StratifiedShuffleSplit
    X=filtered_embeddings
    y=y_simple

    split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)

    for train_idx,test_idx in split.split(X,y):
        print(train_idx)
        X_train,X_test=X[train_idx],X[test_idx]
        y_train,y_test=y[train_idx],y[test_idx]

    return X_train,y_train,X_test,y_test,inverse_class_dict



'''gives back X_train y_train X_test y_test and inverse_class_dict'''
def fetch_all_train_test_X_y():
    data_folder = "data/date ERA5/10 parametri_2020-2024_toate zilele" 
    file_with_days_to_filter = "data/days without labels.txt"
    labels_folder = "data/cost733class_v2/WLK"
    years = [2020, 2021, 2022, 2023, 2024]
    products = ["t2m", "t850", "t500", "g500", "u10", "v10", "u850", "v850", "rh700", "msl"]

    embeddings_dataset = "data/embeddings_datasets/autoencoder_embeddings/embed_autoencoder_quad_all_products.txt"

    CURRENT_DIR = os.getcwd()
    
    # Colab vs Laptop check
    #in case you use colab for gpu
    #you have to change the hardcoded path below
    if 'google.colab' in sys.modules:
        PROJECT_ROOT = '/content/your_path'
    else:
        PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

    data_folder=os.path.join(PROJECT_ROOT,data_folder)
    file_with_days_to_filter=os.path.join(PROJECT_ROOT,file_with_days_to_filter)
    labels_folder=os.path.join(PROJECT_ROOT,labels_folder)
    embeddings_dataset=os.path.join(PROJECT_ROOT,embeddings_dataset)

    timestamps_list = get_ERA5_available_timestamps(data_folder, years)
    days_to_filter_out = read_days_to_filter(file_with_days_to_filter)
    filtered_timestamps, indices_to_keep = get_filtered_timestamps(timestamps_list, days_to_filter_out)
    #filtered_timestamps, indices_to_keep,unfiltered_timestamps = get_filtered_timestamps_2(timestamps_list, days_to_filter_out)


    timestamp_class_dict = get_timestamp_label_pairs(labels_folder, years)
    labels_list = timestamps_to_classes(filtered_timestamps, timestamp_class_dict)
    print(labels_list[:30])
    #encode classes as one hot encoding
    labels_class_dict = labels_to_classes_dict(labels_list)

    #asta imi face maparea inapoi la clasele initiale
    inverse_class_dict = {v: k for k, v in labels_class_dict.items()}

    print(f'dictionarul initial: {labels_class_dict}')
    print(f'dictionarul inversat: {inverse_class_dict}')

    #scikit-learn nu lucreaza cu one-hot encoding
    y_simple = np.array([labels_class_dict[label] for label in labels_list])
    print(y_simple[:30])


    embeddings = read_embeddings_dataset(embeddings_dataset)
    filtered_embeddings = embeddings[indices_to_keep]
    #print(filtered_embeddings)

    print(len(days_to_filter_out))
    print(f'days_to_filter_out: {days_to_filter_out}')

    all_indices = np.arange(len(embeddings))

    indices_to_keep=np.array(indices_to_keep)

    X_unlabeled = embeddings[~indices_to_keep]
    print(len(X_unlabeled))
    unlabeled_timestamps = np.array(timestamps_list)[~indices_to_keep]

    #Cu StratifiedShuffleSplit
    X=filtered_embeddings
    y=y_simple

    return X,y,inverse_class_dict

'''gives back X_train y_train X_test y_test and inverse_class_dict'''
def fetch_train_test_X_y_from_file(file):
    data_folder = "data/date ERA5/10 parametri_2020-2024_toate zilele" 
    file_with_days_to_filter = "data/days without labels.txt"
    labels_folder = "data/cost733class_v2/WLK"
    years = [2020, 2021, 2022, 2023, 2024]
    products = ["t2m", "t850", "t500", "g500", "u10", "v10", "u850", "v850", "rh700", "msl"]

    embeddings_dataset = file

    CURRENT_DIR = os.getcwd()

    print(CURRENT_DIR)

    # Colab vs Laptop check
    #in case you use colab for gpu
    #you have to change the hardcoded path below
    if 'google.colab' in sys.modules:
        PROJECT_ROOT = '/content/your_path'
    else:
        PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

    data_folder=os.path.join(PROJECT_ROOT,data_folder)
    file_with_days_to_filter=os.path.join(PROJECT_ROOT,file_with_days_to_filter)
    labels_folder=os.path.join(PROJECT_ROOT,labels_folder)
    embeddings_dataset=os.path.join(PROJECT_ROOT,embeddings_dataset)

    timestamps_list = get_ERA5_available_timestamps(data_folder, years)
    days_to_filter_out = read_days_to_filter(file_with_days_to_filter)
    filtered_timestamps, indices_to_keep = get_filtered_timestamps(timestamps_list, days_to_filter_out)

    timestamp_class_dict = get_timestamp_label_pairs(labels_folder, years)
    labels_list = timestamps_to_classes(filtered_timestamps, timestamp_class_dict)

    #encode classes as one hot encoding
    labels_class_dict = labels_to_classes_dict(labels_list)

    #asta imi face maparea inapoi la clasele initiale
    inverse_class_dict = {v: k for k, v in labels_class_dict.items()}

    y_simple = np.array([labels_class_dict[label] for label in labels_list])

    embeddings = read_embeddings_dataset(embeddings_dataset)
    filtered_embeddings = embeddings[indices_to_keep]

    indices_to_keep=np.array(indices_to_keep)

    X=filtered_embeddings
    y=y_simple

    split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)

    for train_idx,test_idx in split.split(X,y):
        X_train,X_test=X[train_idx],X[test_idx]
        y_train,y_test=y[train_idx],y[test_idx]

    return X_train,y_train,X_test,y_test,inverse_class_dict

'''gives back X_train y_train X_test y_test and inverse_class_dict'''
def fetch_all_train_test_X_y_from_file(file):
    data_folder = "data/date ERA5/10 parametri_2020-2024_toate zilele" 
    file_with_days_to_filter = "data/days without labels.txt"
    labels_folder = "data/cost733class_v2/WLK"
    years = [2020, 2021, 2022, 2023, 2024]
    products = ["t2m", "t850", "t500", "g500", "u10", "v10", "u850", "v850", "rh700", "msl"]

    embeddings_dataset = file

    CURRENT_DIR = os.getcwd()

    print(CURRENT_DIR)

    # Colab vs Laptop check
    #in case you use colab for gpu
    #you have to change the hardcoded path below
    if 'google.colab' in sys.modules:
        PROJECT_ROOT = '/content/your_path'
    else:
        PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

    data_folder=os.path.join(PROJECT_ROOT,data_folder)
    file_with_days_to_filter=os.path.join(PROJECT_ROOT,file_with_days_to_filter)
    labels_folder=os.path.join(PROJECT_ROOT,labels_folder)
    embeddings_dataset=os.path.join(PROJECT_ROOT,embeddings_dataset)

    timestamps_list = get_ERA5_available_timestamps(data_folder, years)
    days_to_filter_out = read_days_to_filter(file_with_days_to_filter)
    filtered_timestamps, indices_to_keep = get_filtered_timestamps(timestamps_list, days_to_filter_out)

    timestamp_class_dict = get_timestamp_label_pairs(labels_folder, years)
    labels_list = timestamps_to_classes(filtered_timestamps, timestamp_class_dict)

    #encode classes as one hot encoding
    labels_class_dict = labels_to_classes_dict(labels_list)

    #asta imi face maparea inapoi la clasele initiale
    inverse_class_dict = {v: k for k, v in labels_class_dict.items()}

    y_simple = np.array([labels_class_dict[label] for label in labels_list])

    embeddings = read_embeddings_dataset(embeddings_dataset)
    filtered_embeddings = embeddings[indices_to_keep]

    indices_to_keep=np.array(indices_to_keep)

    X=filtered_embeddings
    y=y_simple

    return X,y,inverse_class_dict

'''gives back X_train y_train X_test y_test and inverse_class_dict for a specific autoencoder'''
def fetch_train_test_X_y_with_specific_autoencoder(file):
    data_folder = "data/date ERA5/10 parametri_2020-2024_toate zilele" 
    file_with_days_to_filter = "data/days without labels.txt"
    labels_folder = "data/cost733class_v2/WLK"
    years = [2020, 2021, 2022, 2023, 2024]
    products = ["t2m", "t850", "t500", "g500", "u10", "v10", "u850", "v850", "rh700", "msl"]

    embeddings_dataset = file

    CURRENT_DIR = os.getcwd()
    
    # Colab vs Laptop check
    #in case you use colab for gpu
    #you have to change the hardcoded path below
    if 'google.colab' in sys.modules:
        PROJECT_ROOT = '/content/your_path'
    else:
        PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

    data_folder=os.path.join(PROJECT_ROOT,data_folder)
    file_with_days_to_filter=os.path.join(PROJECT_ROOT,file_with_days_to_filter)
    labels_folder=os.path.join(PROJECT_ROOT,labels_folder)
    embeddings_dataset=os.path.join(PROJECT_ROOT,embeddings_dataset)

    timestamps_list = get_ERA5_available_timestamps(data_folder, years)

    embeddings = read_embeddings_dataset(embeddings_dataset)

    offset = len(timestamps_list) - len(embeddings) - 1
    #print(f"Drop the first {offset} timestamps to align data.")

    aligned_timestamps_list = timestamps_list[offset:]
    aligned_timestamps_list = aligned_timestamps_list[:-1]

    days_to_filter_out = read_days_to_filter(file_with_days_to_filter)
    filtered_timestamps, indices_to_keep = get_filtered_timestamps(aligned_timestamps_list, days_to_filter_out)

    #print(f' Before the mask: {len(embeddings)}')
    filtered_embeddings = embeddings[indices_to_keep]
    #print(f' After the mask: {len(filtered_embeddings)}')

    timestamp_class_dict = get_timestamp_label_pairs(labels_folder, years)
    labels_list = timestamps_to_classes(filtered_timestamps, timestamp_class_dict)
    
    #encode classes as one hot encoding
    labels_class_dict = labels_to_classes_dict(labels_list)

    #asta imi face maparea inapoi la clasele initiale
    inverse_class_dict = {v: k for k, v in labels_class_dict.items()}

    # print(f'dictionarul initial: {labels_class_dict}')
    # print(f'dictionarul inversat: {inverse_class_dict}')

    #scikit-learn nu lucreaza cu one-hot encoding
    y_simple = np.array([labels_class_dict[label] for label in labels_list])

    all_indices = np.arange(len(embeddings))

    indices_to_keep=np.array(indices_to_keep)

    X_unlabeled = embeddings[~indices_to_keep]
    unlabeled_timestamps = np.array(aligned_timestamps_list)[~indices_to_keep]

    #Cu StratifiedShuffleSplit
    X=filtered_embeddings
    y=y_simple

    split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)

    for train_idx,test_idx in split.split(X,y):
        X_train,X_test=X[train_idx],X[test_idx]
        y_train,y_test=y[train_idx],y[test_idx]

    return X_train,y_train,X_test,y_test,inverse_class_dict

'''gives back X_train y_train X_test y_test and inverse_class_dict for a specific autoencoder'''
def fetch_all_train_test_X_y_with_specific_autoencoder(file):
    data_folder = "data/date ERA5/10 parametri_2020-2024_toate zilele" 
    file_with_days_to_filter = "data/days without labels.txt"
    labels_folder = "data/cost733class_v2/WLK"
    years = [2020, 2021, 2022, 2023, 2024]
    products = ["t2m", "t850", "t500", "g500", "u10", "v10", "u850", "v850", "rh700", "msl"]

    embeddings_dataset = file

    CURRENT_DIR = os.getcwd()
    
    # Colab vs Laptop check
    #in case you use colab for gpu
    #you have to change the hardcoded path below
    if 'google.colab' in sys.modules:
        PROJECT_ROOT = '/content/your_path'
    else:
        PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

    data_folder=os.path.join(PROJECT_ROOT,data_folder)
    file_with_days_to_filter=os.path.join(PROJECT_ROOT,file_with_days_to_filter)
    labels_folder=os.path.join(PROJECT_ROOT,labels_folder)
    embeddings_dataset=os.path.join(PROJECT_ROOT,embeddings_dataset)

    timestamps_list = get_ERA5_available_timestamps(data_folder, years)

    embeddings = read_embeddings_dataset(embeddings_dataset)

    offset = len(timestamps_list) - len(embeddings) - 1
    #print(f"Drop the first {offset} timestamps to align data.")

    aligned_timestamps_list = timestamps_list[offset:]
    aligned_timestamps_list = aligned_timestamps_list[:-1]

    days_to_filter_out = read_days_to_filter(file_with_days_to_filter)
    filtered_timestamps, indices_to_keep = get_filtered_timestamps(aligned_timestamps_list, days_to_filter_out)

    #print(f' Before the mask: {len(embeddings)}')
    filtered_embeddings = embeddings[indices_to_keep]
    #print(f' After the mask: {len(filtered_embeddings)}')

    timestamp_class_dict = get_timestamp_label_pairs(labels_folder, years)
    labels_list = timestamps_to_classes(filtered_timestamps, timestamp_class_dict)
    
    #encode classes as one hot encoding
    labels_class_dict = labels_to_classes_dict(labels_list)

    #asta imi face maparea inapoi la clasele initiale
    inverse_class_dict = {v: k for k, v in labels_class_dict.items()}

    # print(f'dictionarul initial: {labels_class_dict}')
    # print(f'dictionarul inversat: {inverse_class_dict}')

    #scikit-learn nu lucreaza cu one-hot encoding
    y_simple = np.array([labels_class_dict[label] for label in labels_list])

    all_indices = np.arange(len(embeddings))

    indices_to_keep=np.array(indices_to_keep)

    X_unlabeled = embeddings[~indices_to_keep]
    unlabeled_timestamps = np.array(aligned_timestamps_list)[~indices_to_keep]

    #Cu StratifiedShuffleSplit
    X=filtered_embeddings
    y=y_simple

    return X,y,inverse_class_dict

'''gives back X_train y_train X_val y_val X_test y_test and inverse_class_dict'''
def fetch_train_validation_test_X_y():
    data_folder = "data/date ERA5/10 parametri_2020-2024_toate zilele" 
    file_with_days_to_filter = "data/days without labels.txt"
    labels_folder = "data/cost733class_v2/WLK"
    years = [2020, 2021, 2022, 2023, 2024]
    products = ["t2m", "t850", "t500", "g500", "u10", "v10", "u850", "v850", "rh700", "msl"]

    embeddings_dataset = "data/embeddings_datasets/autoencoder_embeddings/embed_autoencoder_quad_all_products.txt"

    CURRENT_DIR = os.getcwd()
    
    # Colab vs Laptop check
    #in case you use colab for gpu
    #you have to change the hardcoded path below
    if 'google.colab' in sys.modules:
        PROJECT_ROOT = '/content/your_path'
    else:
        PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

    data_folder=os.path.join(PROJECT_ROOT,data_folder)
    file_with_days_to_filter=os.path.join(PROJECT_ROOT,file_with_days_to_filter)
    labels_folder=os.path.join(PROJECT_ROOT,labels_folder)
    embeddings_dataset=os.path.join(PROJECT_ROOT,embeddings_dataset)

    timestamps_list = get_ERA5_available_timestamps(data_folder, years)
    days_to_filter_out = read_days_to_filter(file_with_days_to_filter)
    filtered_timestamps, indices_to_keep = get_filtered_timestamps(timestamps_list, days_to_filter_out)
    #filtered_timestamps, indices_to_keep,unfiltered_timestamps = get_filtered_timestamps_2(timestamps_list, days_to_filter_out)


    timestamp_class_dict = get_timestamp_label_pairs(labels_folder, years)
    labels_list = timestamps_to_classes(filtered_timestamps, timestamp_class_dict)
    print(labels_list[:30])
    #encode classes as one hot encoding
    labels_class_dict = labels_to_classes_dict(labels_list)

    #asta imi face maparea inapoi la clasele initiale
    inverse_class_dict = {v: k for k, v in labels_class_dict.items()}

    print(f'dictionarul initial: {labels_class_dict}')
    print(f'dictionarul inversat: {inverse_class_dict}')

    #scikit-learn nu lucreaza cu one-hot encoding
    y_simple = np.array([labels_class_dict[label] for label in labels_list])
    print(y_simple[:30])


    embeddings = read_embeddings_dataset(embeddings_dataset)
    filtered_embeddings = embeddings[indices_to_keep]
    #print(filtered_embeddings)

    print(len(days_to_filter_out))
    print(f'days_to_filter_out: {days_to_filter_out}')

    all_indices = np.arange(len(embeddings))

    indices_to_keep=np.array(indices_to_keep)

    X_unlabeled = embeddings[~indices_to_keep]
    print(len(X_unlabeled))
    unlabeled_timestamps = np.array(timestamps_list)[~indices_to_keep]

    #Cu StratifiedShuffleSplit
    X=filtered_embeddings
    y=y_simple

        
    #train val test
    # 60%  20% 20%
    split_test=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)

    for train_val_idx,test_idx in split_test.split(X,y):
        X_train_val,X_test=X[train_val_idx],X[test_idx]
        y_train_val,y_test=y[train_val_idx],y[test_idx]


    split_val=StratifiedShuffleSplit(n_splits=1,test_size=0.25,random_state=42)

    for train_idx, val_idx in split_val.split(X_train_val, y_train_val):
        X_train, X_val = X_train_val[train_idx], X_train_val[val_idx]
        y_train, y_val = y_train_val[train_idx], y_train_val[val_idx]

    return X_train,y_train,X_val,y_val,X_test,y_test,inverse_class_dict