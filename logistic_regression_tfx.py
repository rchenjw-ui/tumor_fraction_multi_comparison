import numpy as np
import sklearn
import pandas as pd

#

results = {"um_to_blood":[], "cancer_to_blood":[], "um_to_cancer":[], "cv_score":[], "train_vs_test": [], "f1": []}

for name in ["probes", "overlap", "pval", "var"]:
    print(name)
    y = np.load(f'output_matrix_{name}.npy')
    X = np.load(f'feature_matrix_{name}.npy')

    #k-fold cross validation: 

    model = sklearn.linear_model.LogisticRegression()


    #run cross validation
    print("\nRunning cross-validation...")
    from sklearn.model_selection import cross_val_score
    cv_scores = cross_val_score(model, X, y, cv=5)
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean cross-validation score: {np.mean(cv_scores):.4f}")



    X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")

    model = sklearn.linear_model.LogisticRegression()

    model.fit(X_train, y_train)
    #need accuracy and f1 score
    #evaluate F1 score and accuracy
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    print("\nEvaluating model performance on test set...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    train_vs_test = roc_auc_score(y_train, model.predict(X_train)) / roc_auc_score(y_test, model.predict(X_test))
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC_AUC train vs test: {train_vs_test}")

    print("Training model on full data...")
    model.fit(X, y)

    path = name+"_probe_beta_pairs.csv"
    df = pd.read_csv(path, usecols = ["probe"])
    ref_probes = df["probe"].tolist()

    samples = {}
    with open("pilot_8samples_merged.csv", 'r') as file:
        #create dictionary, sample_wise probe addition
        file = file.read().splitlines()
        labels = file[0].split(",")
        for i in file[1:]:
            line = i.split(',')
            if line[0] in ref_probes:
                for j in range(1,len(line)):
                    if labels[j] in samples:
                        samples[labels[j]].append(float(line[j]))
                    else:
                        samples[labels[j]] = [float(line[j])]
    preds = model.predict_proba([samples[i] for i in samples])
    um_to_blood = ((preds[6][1]+preds[7][1])/2) /((preds[2][1]+preds[3][1])/2)
    cancer_to_blood = ((preds[0][1]+preds[1][1])/2) /((preds[2][1]+preds[3][1])/2)
    um_to_cancer = um_to_blood / cancer_to_blood
    working_results = {"um_to_blood":um_to_blood, "cancer_to_blood":cancer_to_blood, "um_to_cancer":um_to_cancer, "cv_score":np.mean(cv_scores), "train_vs_test": train_vs_test, "f1": f1}
    for i in results:
        results[i] = results[i] + [working_results[i]]
    #print results
    for i, j in zip(labels[1:], preds):
        print(f"sample: {i} tumor fraction: {j[1]}")


    """
    Visualization gallery
    """
    """ 
    import matplotlib.pyplot as plt

    #graph the mean CV score, F1, and accuracy
    fig, ax = plt.subplots(figsize=(12, 7))
    plt.bar(["CV", "F1", "Accuracy"], [np.mean(cv_scores), f1, accuracy])
    plt.title("Cross Validation and Train/Test metrics - logistic regression")   
    ax.bar_label(ax.bar(["CV", "F1", "Accuracy"], [np.mean(cv_scores), f1, accuracy]), padding=3) 
    plt.show()
    plt.savefig("Logistic_Regression_Metrics.png")
    plt.close()



    #graph id vs predicted probability of class 1
    plt.figure(figsize=(12, 7))
    plt.bar(samples.keys(), preds[:, 1])
    plt.ylabel("Predicted Tumor Fraction - logistic regression")
    plt.title("Predicted Tumor Fraction for Each Sample - logistic regression")  
    plt.show()
    plt.savefig("predicted_tumor_fraction_barplot.png")
    plt.close()
    """

#need metrics: 

print(results)
#need data to be np (x, y)



import matplotlib.pyplot as plt

# 1. Prepare dummy data and grid labels
data = []
for i in results:
    array = results[i]
    data = data + [array/np.max(array)]


data = np.array(data)
items = ["probes", "overlap", "pval", "var"]
metrics = ["um_to_blood", "cancer_to_blood", "um_to_cancer", "train_vs_test","f1_score", "cross_val"]

# 2. Initialize figure and plot data
fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(data, cmap='viridis')  # 'viridis', 'plasma', 'coolwarm', etc.

# 3. Add legend scale
cbar = ax.figure.colorbar(im, ax=ax)
cbar.ax.set_ylabel("Scale Label", rotation=-90, va="bottom")

# 4. Map and configure axis labels
ax.set_xticks(np.arange(len(items)), labels=items)
ax.set_yticks(np.arange(len(metrics)), labels=metrics)

# 5. Rotate labels to keep things clean
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# 6. Title and presentation tuning
ax.set_title("Weekly Metrics Heatmap")
fig.tight_layout()
plt.show()
