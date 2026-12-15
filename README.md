# Privacy-Preserving Contribution Evaluation

Code for comparing the Shapley value of the participants of a federated learning task with a privacy-preserving contribution score (PPCE). The Shapley value needs the model accuracy of every coalition of participants, which reveals much about each participant's data; PPCE adds up four scores that need only a few coalitions: include-one-in, leave-one-out, include-everybody-else-in and leave-everybody-else-out. The experiments measure how closely the two scores agree (normalised least-squares error and Spearman, Pearson and Kendall correlations).

By Balázs Pejó and Delio Jaramillo Velez.

## Contents

| Path | What it is |
|---|---|
| `federated/games.py` | The experiments: runs the federation for every coalition, computes the Shapley value and PPCE, and logs and plots the results. The experiment configurations are at the end of the file. |
| `federated/client_fed.py` | The client and federation classes. |
| `federated/data_partition.py` | Splits the Brain Tumor MRI data among the clients (Dirichlet non-IID or IID) and builds the common test set; also a randomized-response label wrapper. |
| `federated/data_breast.py` | The same for the scikit-learn breast cancer dataset. |
| `federated/modelos.py` | Models: CNNs, MLP, logistic regression. |
| `federated/utils.py` | Shapley value, PPCE, error and correlation measures, plots. |
| `federated/loggers.py` | Logging helper. |
| `simulation/pershap.py` | Shapley value and PPCE on simulated games, without training. |

## Requirements

Python 3 with the packages in `requirements.txt` (`pip install -r requirements.txt`). The device (CUDA, MPS or CPU) is set at the top of `federated/games.py` and `federated/client_fed.py`.

Data: the [Brain Tumor MRI dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) from Kaggle, unpacked into `data/brain/` at the top of the repository.

## Running

From the `federated` folder:

```
python games.py --num 0
```

`--num` picks one of the experiment configurations in `games.py` (model, dataset, number of clients, partition, Dirichlet alpha, global and federated iterations, local epochs). Results go to `RESULTS/`.

## Related publications

- Balázs Pejó, Delio Jaramillo Velez: "Inferring Contributions in Privacy-Preserving Federated Learning", ERCIM News 140, 2025.
- Delio Jaramillo-Velez, Gergely Biczók, Alexandre Graell i Amat, Balázs Pejó: "Beyond Leave-One-Out: Private and Robust Contribution Evaluation in Federated Learning", Intelligent Systems with Applications, 2026. Its code: [Fair_Private_Contribution_Evaluation](https://github.com/Delio090418/Fair_Private_Contribution_Evaluation).

## Licence

MIT, see `LICENSE`.
