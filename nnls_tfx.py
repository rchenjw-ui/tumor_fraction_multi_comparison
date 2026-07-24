import scipy
import numpy as np

probes_to_sample = {}

with open("probe_beta_pairs.csv", 'r') as file:
    file = file.read().splitlines()
    for i in file[1:]:
        line = i.split(',')
        probe = line[0]
        beta_rb = float(line[1])
        beta_wt = float(line[2])
        probes_to_sample[probe] = {'beta_rb': beta_rb, 'beta_wt': beta_wt}

samples = {}
probes_used = []
with open("pilot_8samples_merged.csv", 'r') as file:
    #create dictionary, sample_wise probe addition
    file = file.read().splitlines()
    labels = file[0].split(",")
    for i in file[1:]:
        line = i.split(',')
        if line[0] in probes_to_sample:
            for j in range(1,len(line)):
                if labels[j] in samples:
                    samples[labels[j]].append(float(line[j]))
                else:
                    samples[labels[j]] = [float(line[j])]
            probes_used.append(line[0])

print(probes_used)

ref_wt = []
ref_rb = []
for i in probes_used:
    ref_wt.append(probes_to_sample[i]['beta_wt'])
    ref_rb.append(probes_to_sample[i]['beta_rb'])

A = np.array([ref_wt, ref_rb]).T

tfx_results = []
for i in samples:
    B = np.array(samples[i])
    tfx, rnorm = scipy.optimize.nnls(A, B)
    l2 = np.linalg.norm(B)
    tfx_results.append((i, tfx[1], rnorm, rnorm/l2))
    #find l2 norm of B for signal to noise given residual
    print(f"Sample: {i}, Estimated Tumor Fraction: {tfx[1]}, Residual Norm: {rnorm}, Residual To Signal: {rnorm/l2}")


#use scipy.optimize.nnls()

import matplotlib.pyplot as plt

#visualize the estimated tumor fractions for each sample, via bar plot

plt.figure(figsize=(12, 7))
plt.bar(samples.keys(), [tfx_results[i][1] for i in range(len(tfx_results))])
plt.ylabel("Estimated Tumor Fraction - NNLS")
plt.title("Estimated Tumor Fraction for Each Sample - NNLS")
plt.show()
plt.savefig("estimated_tumor_fraction_barplot.png")
plt.close()

#visualize the residuals
plt.figure(figsize=(12, 7))
plt.bar(samples.keys(), [tfx_results[i][2] for i in range(len(tfx_results))])
plt.ylabel("Residual Norm - NNLS")
plt.title("Residual Norm for Each Sample - NNLS")
plt.show()
plt.savefig("residual_norm_barplot.png")
plt.close()

#visualize residual to signal ratio

plt.figure(figsize=(12, 7))
plt.bar(samples.keys(), [tfx_results[i][3] for i in range(len(tfx_results))])
plt.ylabel("Residual To Signal Ratio - NNLS")
plt.title("Residual To Signal Ratio for Each Sample - NNLS")
plt.show()
plt.savefig("residual_norm_barplot.png")
plt.close()
