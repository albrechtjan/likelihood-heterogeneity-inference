Python implementation of the likelihood approximation for second-order SDEs and 
heterogeneity inference approach presented in Albrecht, Opper, Großmann: 
_"Inferring Parameter Distributions in Heterogeneous Motile Particle Ensembles: 
A Likelihood Approach for Second Order Langevin Models"_.
This is a copy of the repo located at Uni Potsdams Git.UP: https://gitup.uni-potsdam.de/Biological_Physics_Group/likelihood-heterogeneity-inference

The likelihood approximation is designed for SDE models of the form 

$$
\ddot{\boldsymbol{x}}(t) =\dot{\boldsymbol{v}}(t) = \boldsymbol{f}(\boldsymbol{v}(t), \boldsymbol{\eta}_f) + \sqrt{2  D} \boldsymbol{\xi}(t).
$$

where the position $\boldsymbol{x}$ is observed discretely at equidistant points in time. 
Given a dataset of trajectories, the heterogeneity inference algorithm estimates the heterogeneity parameters 
$\boldsymbol{\theta}$ of a given heterogeneity distribution

$$
(\boldsymbol{\eta}_f, D) \sim p(\cdot|\boldsymbol{\theta}^*)\,.
$$


# Usage
Create and activate a conda environment using the provided `environment.yml` 
file:
```
conda env create -f environment.yml
conda activate HetInf_env
```

All scripts below need to be run from the `src` folder. 

## Transformed Gaussian method
Implementations of the transformed Gaussian method for the four models presented 
in the paper and its supplement can be found in `tools/loglh_machinery.py` as
 * OUP model -> `llh_OUP_trGau_core`
 * Chiral Mexican Hat model -> `llh_ChMHat_trGau_core`
 * Mexican Hat model -> `llh_MHat_trGau_core`
 * Fractional Polynomial model -> `llh_FrPoly_trGau_core` .

For these models scripts are provided, that show the performance of the 
likelihood 
approximation in the style of Fig.2 . They can be run with
```
python MLE_singletraj_ChMHat.py
python MLE_singletraj_FrPoly.py
python MLE_singletraj_OUP.py
```
For a list of command line arguments for each of the scripts 
run `python MLE_singletraj_[].py --help`.

Further models can be added to the `loglh_machinery.py` analogous to the ones 
already provided. To do so, 
* a drift function
* an approximation to the stationary distribution and
* the Jacobian of the drift function

need to be defined. 

## Heterogeneity Inference
The EM algorithm with importance sampling for heterogeneity estimation 
as described in the paper is implemented in `tools/EM_algo.py` as `EM_IS()`.
See the doc-string for required inputs.

For the three models in the main paper and Supplementary Note 6 there are 
dedicated scripts, 
which run the method on synthetic data that is created on the fly. 
These are
* Mexican hat model with triple $\Gamma$-distribution heterogeneity 
(used in the main paper):
```
python EM_MHat_ga3.py
```
* Fractional Polynomial model with triple $\Gamma$-distribution heterogeneity 
(Supplementary Note 6.A):
```
python EM_FrPoly_ga3.py
```
* Ornstein-Uhlenbeck process model with correlated log-normal heterogeneity
(Supplementary Note 6.B):
```
python EM_OUP_logn.py
```
Run `EM_python [].py --help` to see a list of command line arguments. 


### Plotting
The additional plot scripts can be used to create the comparison plots as 
well as the asymptotic normality which are presented in the main paper and 
Supplementary Information. For these
scipts, 
the required parameter combinations need to be calculated first using the 
appropriate `EM_[].py` scripts.

The `entropies.dat` file provides a list of seeds. If $R$ realizations are 
shown in the paper or the Supplementary Information, they are created using 
the first $R$ seeds in this list.

### Uncertainty and Asymptotic Normality
As discussed in the main paper, the Hessian matrix of the log-likelihood 
can be used to obtain an 
uncertainty estimate for the heterogeneity parameter estimates. Fig. 4 in the 
main paper visualizes this. The figure is generated using the script
```
plot_uncertainty_MHat_ga3.py
```
This script only works if ```EM_MHat_ga3.py``` has been run beforehand with 
the corresponding parameter combinations and argument ```-sm 1``` 
such that the generated samples are saved. 

The example in Supplementary Note 4 demonstrates that the uncertainty estimate
via the Hessian matrix is indeed meaningful. The corresponding figure S1 was
generated using script
```
plot_asymp_norm_MHat_ga3
```
Here, too, ```EM_MHat_ga3.py``` has to be run beforehand.

The scripts can easily be modified to work with the other models. 

