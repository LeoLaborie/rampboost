# How it works

This page is for readers who know linear regression and cross-validation. To use the package, read the [guide](guide.md). Numbers in brackets point to the [references](#references).

## The model

```
F(x) = b + sum of m_k(x) * w_k
```

`b` is a constant and `w_k` is the number of points of rule k. `m_k(x)`, the membership, says how much row x meets the conditions of the rule, from 0 to 1:

- one condition is a ramp: `high(s..e)` is `clip((x - s) / (e - s), 0, 1)`, and `low(s..e)` is 1 minus that;
- a missing value counts as the average membership of the training rows;
- if a column has missing values, a condition can also be `is missing`, worth 1 or 0;
- several conditions are multiplied.

In regression, `F(x)` is the prediction. In classification, the probability of the second class is `1 / (1 + exp(-F(x)))`.

Once the conditions are chosen, this is a linear model whose columns are the memberships. The work is in choosing them.

## Search for one rule

The rules come one at a time. The ends of the ramps are quantiles of each column. The search scores all single conditions, keeps the best ones, adds a second condition to each, and goes on up to three (a beam search).

Write `r` for the current errors on the training rows, and `q` for the memberships of a candidate rule on the same rows. Its score is

```
gain = (q . r)^2 / (left . left)
```

where `.` is the sum of products over the rows, and `left` is the part of `q` that the constant and the rules already in the model cannot reproduce with any weights. This gain is the exact drop in squared error when the rule comes in and all weights are fitted again. Boosting that keeps the old weights fixed can only gain `(q . r)^2 / (q . q)`, which is never larger. This is orthogonal gradient boosting [1]. Choosing terms by the same criterion is older, for radial basis functions [2] and for fuzzy rules [3].

Two details change the formula. The penalty on the weights (next section) adds to the denominator. In classification, the gain is the drop of a quadratic approximation of the log loss, which is close to the real drop but not equal to it.

Many more long rules than short ones are possible, so some look good by luck. A longer rule must therefore beat a shorter one by a margin.

## Fit all weights again

Each new rule changes what the others should say, so all weights are fitted again after each one. This is a ridge regression on the memberships: least squares plus a penalty on the squares of the weights. In classification it is a logistic regression with the same penalty.

## Choose the number of rules

`fit` repeats the search inside a cross-validation, for 6 settings (coarse or fine ramps, at most 1, 2 or 3 conditions) and 8 strengths of the penalty. It keeps the smallest number of rules whose held-out error is within 1% of the lowest. For a classifier, the margin is one standard error, if that is more than 1%, when the held-out F1 score of the second class is below 0.8. Swapping the two classes can therefore change the number of rules. Then it searches again on all rows with these choices.

## Improve the rules

Two steps correct what a one-by-one search gets wrong. Each is kept only if it lowers the held-out error.

1. Swaps: the weakest rule leaves and the best new one comes in, up to 10 times. The number of rules stays the same.
2. Moving the ends of the ramps: a gradient method shifts them to lower the training error. For each position it tries, it solves for the best weights, so it only has to search over the ends. This is variable projection [4].

Compact mode stops here.

## What full mode adds

The first three additions are kept only if they lower the held-out error by a set margin.

- Linear formulas: a rule can add `w_k + sum of v_kj * z_j` instead of `w_k`, where the `z_j` are the columns, their ranks, or both. Rules that end with a linear formula come from Takagi and Sugeno [5]; Sugeno and Kang [6] studied how to choose the structure of such a model. Fitting the weights by least squares while a gradient method moves the conditions is also the idea of ANFIS [7].
- Longer models, in regression: if the cross-validation asks for 80 rules or more out of 100, the search tries up to 200, with one more condition allowed in the added rules. If this helps, all the rules are searched again from the first one, with leave-one-row-out errors: the error on each row for weights fitted without it.
- A model of the logarithm of the target, in regressions with positive targets that did not take the longer model. It is mixed with the first model or replaces it.
- A Gaussian process, in regressions that did not take the longer model. It predicts a row from its similarity to training rows [8], with the approximation called subset of regressors [11]. Similarity is a product of bell curves, one per column, so each of its reference rows (at most 100) can be written as a fuzzy rule [9]: `IF the row is near this training row`, followed by a linear formula. Its share of the prediction, at most one half, comes from a least-squares fit on held-out predictions with weights that cannot be negative, as in stacked regressions [10].

One target far larger than the others can decide the weights of the last two parts alone, and make all predictions many times too large. If the model then predicts its own training rows clearly worse than their mean does, `fit` gives a warning and keeps one part only: the rules or the model of the logarithm. Wrong values can also move the mean enough to pass this check. So, in both modes, `fit` first looks at the few targets farthest from the mean: 5% of them, and at most 10. If they make up more than 90% of the variance, it gives a warning and leaves the model as it is: check these values.

## Choose the threshold

This step is only for `threshold="f1_macro"`, when the held-out F1 score of one of the two classes is below 0.8. A logistic regression turns the held-out scores into probabilities [12]. The threshold with the best expected macro F1 under these probabilities is kept [13].

## Cross-validation and groups

With `groups`, no fold of the cross-validation separates rows of one group. Three steps of full-mode regression ignore the groups:

- The widths of the bell curves of the Gaussian process are learned on all rows, before the cross-validation judges it. They have seen the held-out groups, so its error can be a little too low.
- If longer models are kept, the search for all their rules uses leave-one-row-out errors.
- In that case, on at most 3,000 rows, so does the choice of the penalty on the linear formulas.

`max_rules=100` avoids the last two.

## Words

- Ramp: the shape of a condition. It has nothing to do with the "ramp loss" used to train some classifiers.
- In the vocabulary of fuzzy systems, these are additive (unnormalised) TSK-style rules, for Takagi, Sugeno and Kang. The outputs of the rules are summed; the original model averages them.

## Related work

The closest published method we know is orthogonal gradient boosting [1]. rampboost replaces its hard cut-offs with ramps and adds the steps above. It combines known ingredients (orthogonal rule boosting, fuzzy rules with linear conclusions, variable projection, a sparse Gaussian process written as rules). We are not aware of another package that combines them.

Other methods and packages:

- [fastogb](https://github.com/fyan102/fastogb): orthogonal gradient boosting by the authors of [1], with hard cut-offs.
- [RuleFit](https://doi.org/10.1214/07-AOAS148) (Friedman and Popescu, 2008): takes rules from trees, then fits a sparse linear model on them.
- [ENDER](https://doi.org/10.1007/s10618-010-0177-7) (Dembczyński, Kotłowski and Słowiński, 2010): boosts single rules with hard cut-offs.
- [MARS](https://doi.org/10.1214/aos/1176347963) (Friedman, 1991): adds products of hinge functions, which rise in a straight line without a ceiling.
- [XGBoost](https://doi.org/10.1145/2939672.2939785) (Chen and Guestrin, 2016): boosts trees, with the same quadratic approximation of the loss.
- [EBM](https://interpret.ml/docs/ebm.html): learns one curve per column, plus pairwise interactions.
- [ex-fuzzy](https://github.com/Fuminides/ex-fuzzy): a Python toolbox for fuzzy rules.

## References

1. Yang, Le Bodic, Kamp and Boley (2024). [Orthogonal Gradient Boosting for Simpler Additive Rule Ensembles](https://proceedings.mlr.press/v238/yang24b.html). AISTATS, PMLR 238.
2. Chen, Cowan and Grant (1991). [Orthogonal Least Squares Learning Algorithm for Radial Basis Function Networks](https://doi.org/10.1109/72.80341). IEEE Transactions on Neural Networks 2(2).
3. Wang and Mendel (1992). [Fuzzy Basis Functions, Universal Approximation, and Orthogonal Least-Squares Learning](https://doi.org/10.1109/72.159070). IEEE Transactions on Neural Networks 3(5).
4. Golub and Pereyra (1973). [The Differentiation of Pseudo-Inverses and Nonlinear Least Squares Problems Whose Variables Separate](https://doi.org/10.1137/0710036). SIAM Journal on Numerical Analysis 10(2).
5. Takagi and Sugeno (1985). [Fuzzy Identification of Systems and Its Applications to Modeling and Control](https://doi.org/10.1109/TSMC.1985.6313399). IEEE Transactions on Systems, Man, and Cybernetics SMC-15(1).
6. Sugeno and Kang (1988). [Structure Identification of Fuzzy Model](https://doi.org/10.1016/0165-0114(88)90113-3). Fuzzy Sets and Systems 28(1).
7. Jang (1993). [ANFIS: Adaptive-Network-Based Fuzzy Inference System](https://doi.org/10.1109/21.256541). IEEE Transactions on Systems, Man, and Cybernetics 23(3).
8. Rasmussen and Williams (2006). [Gaussian Processes for Machine Learning](http://gaussianprocess.org/gpml/). MIT Press.
9. Hunt, Haas and Murray-Smith (1996). [Extending the Functional Equivalence of Radial Basis Function Networks and Fuzzy Inference Systems](https://doi.org/10.1109/72.501735). IEEE Transactions on Neural Networks 7(3).
10. Breiman (1996). [Stacked Regressions](https://doi.org/10.1007/BF00117832). Machine Learning 24.
11. Quiñonero-Candela and Rasmussen (2005). [A Unifying View of Sparse Approximate Gaussian Process Regression](https://jmlr.org/papers/v6/quinonero-candela05a.html). Journal of Machine Learning Research 6.
12. Platt (2000). [Probabilities for SV Machines](https://doi.org/10.7551/mitpress/1113.003.0008). In Advances in Large Margin Classifiers, MIT Press.
13. Nan, Chai, Lee and Chieu (2012). [Optimizing F-Measure: A Tale of Two Approaches](https://arxiv.org/abs/1206.4625). ICML.
