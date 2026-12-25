# Security

To report a security problem, open the **Security and quality** tab of this repository and click
**Report a vulnerability**. The report is private. Please do not open a public issue for it.

One person maintains this project in their spare time. Expect a first reply within four weeks.
Fixes go into the latest release only.

## Saved models

rampboost models are saved with pickle or joblib, like other scikit-learn models. Loading such a
file can run any code it contains. Only load files that you trust. This is how pickle works, not a
problem to report here.
