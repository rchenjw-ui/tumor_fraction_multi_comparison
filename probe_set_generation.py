from data_extraction import rdata_to_dataframe, extract_beta_columns, load_signals
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from scipy.stats import t
import scipy.stats
from tqdm import tqdm
import warnings
import csv 

# This script will load the methylation and unmethylation signal files, compute beta values for each probe and sample, and print out example beta values for the first few probes.



def compute_beta_dataframe(meth_signals, unmeth_signals, sample_names):
   """
   Return beta DataFrame (probes x samples) for all probes and samples.
   Pads out singleton or missing signal arrays with np.nan.
   """
   probes = list(meth_signals.keys())
   num_samples = len(sample_names)
   beta_matrix = np.full((len(probes), num_samples), np.nan)
   for i, probe in tqdm(enumerate(probes), desc="computing betas", unit="probes"):
       meth = np.asarray(meth_signals[probe])
       unmeth = np.asarray(unmeth_signals.get(probe, [np.nan]*num_samples))
       # Pad or truncate to num_samples length
       if len(meth) < num_samples:
           meth = np.concatenate([meth, np.full(num_samples - len(meth), np.nan)])
       elif len(meth) > num_samples:
           meth = meth[:num_samples]
       if len(unmeth) < num_samples:
           unmeth = np.concatenate([unmeth, np.full(num_samples - len(unmeth), np.nan)])
       elif len(unmeth) > num_samples:
           unmeth = unmeth[:num_samples]
       with np.errstate(divide='ignore', invalid='ignore'):
           beta = np.where((meth + unmeth) != 0, meth / (meth + unmeth), np.nan)
       beta_matrix[i, :] = beta
   return pd.DataFrame(beta_matrix, index=probes, columns=sample_names)




#test: deltas, variance in rb + variance in retina, n in rb > 0.4, n in retina_beta


#will also 



def get_probes_deltas(rb_beta_df, retina_beta_df, sample_probes):
    """Compute delta beta (RB - Retina) for probes present in both DataFrames."""
    common_probes = set(rb_beta_df.index) & set(retina_beta_df.index) & set(sample_probes)
    deltas = {}
    for probe in tqdm(common_probes, desc = "analyzing probe deltas", unit= "probe"):
        rb_values = rb_beta_df.loc[probe].values
        retina_values = retina_beta_df.loc[probe].values
        # Compute mean beta across samples for each probe
        rb_mean = np.nanmean(rb_values)
        retina_mean = np.nanmean(retina_values)
        if not (np.isnan(rb_mean) or np.isnan(retina_mean)):
            deltas[probe] = rb_mean - retina_mean
        else:
            deltas[probe] = np.nan
    return deltas




def get_probe_data(rb_beta_df, retina_beta_df, ref_probes):
    """Compute delta beta (RB - Retina) for probes present in both DataFrames."""
    common_probes = set(rb_beta_df.index) & set(retina_beta_df.index)
    deltas = {}
    for probe in tqdm(ref_probes, desc = "analyzing probes", unit= "probe"):
        

        rb_values = rb_beta_df.loc[probe].values
        retina_values = retina_beta_df.loc[probe].values
        deltas[probe] = {}

        # Compute mean beta across samples for each probe
        rb_mean = np.nanmean(rb_values)
        retina_mean = np.nanmean(retina_values)
        if not (np.isnan(rb_mean) or np.isnan(retina_mean)):
            deltas[probe]["delta"] = rb_mean - retina_mean
        else:
            deltas[probe]["delta"] = np.nan

        #compute variance total
        rb_variance = np.nanvar(rb_values)
        retina_variance = np.nanvar(retina_values)
        if not (np.isnan(rb_variance) or np.isnan(retina_variance)):
            deltas[probe]["variance"] = rb_variance + retina_variance
        else:
            deltas[probe]["variance"] = np.nan

        #compute p_values and t_test
        t_test, pval = scipy.stats.ttest_ind(rb_values, retina_values)
        if not np.isnan(pval):
            deltas[probe]["pval"] = pval
        else:
            deltas[probe]["pval"] = np.nan
        #compute overlap
        n_rb_over = len(rb_values[rb_values > 0.4])
        n_retina_over = len(retina_values[retina_values > 0.4])
        if not np.isnan(n_rb_over):
            deltas[probe]["n_rb_over"] = n_rb_over
        else:
            deltas[probe]["n_rb_over"] = np.nan
        if not np.isnan(n_retina_over):
            deltas[probe]["n_retina_over"] = n_retina_over
        else:
            deltas[probe]["n_retina_over"] = np.nan
    return deltas


def write_csvs(probes, names):

    for probes, title in zip(probes, names):
        data = []
        for i in tqdm(probes):
            rb_values = rb_beta_df.loc[i].values
            retina_values = retina_beta_df.loc[i].values
            data.append({"probe":i, "beta_rb":np.nanmean(rb_values), "beta_wt":np.nanmean(retina_values)})
        with open(f"{title}_probe_beta_pairs.csv", mode='w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=["probe", "beta_rb", "beta_wt"])
            writer.writeheader()
            writer.writerows(data)

if __name__ == "__main__":
    #load retina beta DataFrame
    CUTOFF = 0.4 


    meth_signals, sample_names = load_signals("embryo_data/GSE57362_Embryo_retinas_meth_signal.txt")
    unmeth_signals, _ = load_signals("embryo_data/GSE57362_Embryo_retinas_Unmeth_signal.txt")
    retina_beta_df = compute_beta_dataframe(meth_signals, unmeth_signals, sample_names) 

    # Load tumor beta DataFrame (existing code - output is probe x tumor-sample)
    data = rdata_to_dataframe("tumor_data/GSE58783_Methylation_processed_data.RData")['processed_data']
    rb_beta_df = extract_beta_columns(data)

    print("Found betas in RB/WT!")
    df = pd.read_csv("pilot_8samples_merged.csv", usecols = ["ProbeID"])
    sample_probes = df["ProbeID"].tolist()

    deltas = get_probes_deltas(rb_beta_df, retina_beta_df, sample_probes)
    probes_over_cutoff = [x for x in deltas if abs(deltas[x]) > CUTOFF]

    print(len(probes_over_cutoff))

    print("getting probe data...")
    probe_info = get_probe_data(rb_beta_df, retina_beta_df, probes_over_cutoff)
    print("Probe data retrieved!")

    print(len(probe_info.keys()))


    #matching_keys = [k for k, v in my_dict.items() if v < constraint]

    #may need 2 splits

    probes_var = [k for k, v in probe_info.items() if (v["delta"] > 0.4 and v["variance"] < 0.1)] + [k for k, v in probe_info.items() if (v["delta"] < -0.4 and v["variance"] < 0.1)]
    probes_pval = [k for k, v in probe_info.items() if (v["delta"] > 0.4 and v["pval"] < 0.005)] + [k for k, v in probe_info.items() if (v["delta"] < -0.4 and v["pval"] < 0.005)]
    probes_overlap = [k for k, v in probe_info.items() if (v["delta"] > 0.4 and not(v["n_rb_over"] > 3 and v["n_retina_over"] > 3))] + [k for k, v in probe_info.items() if (v["delta"] < -0.4 and not(v["n_rb_over"] > 3 and v["n_retina_over"] > 3))]

    probes = [probes_var, probes_pval, probes_overlap]
    names = ["var", "pval", "overlap"]

    write_csvs(probes,names)