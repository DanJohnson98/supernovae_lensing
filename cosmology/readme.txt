Elsa's method

1st run -> 8 chains simultaneously, same everything 

How this works:

start with data and priors, produce chains, calculate posteriors of desired parameters, ie their best fit values, their variance and their covariance. The idea is to reduce the full covariance as much as possible, so every so often, the code will check to see that the current covariance is smaller than the old one. If it is, this covariance will serve as the new prior for the run, and produce new chains, and repeat this process

We stop this when the acceptance rate is around 0.25. To find this, look for the .log file wherever the chains are being outputted. When they're all around 0.25, kill the code

In the end, we arrive at a nice covariance matrix

2nd run -> use the same param file, but now add covariance matrix and best fit that we've generated. Replace old jumping factor with new one in jumping_factor.txt. Keep number of points high, change --superupdate from 20 to

--update 0 --superupdate 0

as the code is running, run python montepython/MontePython.py info chains/test (fix paths) to see how well the parameters are converged. Once R-1 reaches ~0.01, they've converged, so we can stop the code running.

Then can analyse chains with get_dist, chainconsumer, whatever