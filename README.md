The Log:

####12/24/2026#####: Completed the baseline model and created the git.
-Note this baseline does not currently test any sort of signal drift because it is just one indy test.
- things to add: 
-Remove l1_unstructured pruning mask and created custom inference-based pruning. Hopefully this improves the r^2 for the pruned network and performs well.
-Threshold adaptation should be fairly easy to add. Just match rate of fire after pruning vs before. (i can add this now but the custom pruning model will probably make this way better)
-Add the other 2 datasets as tests to account for the signal drift
-Add a way to detect how much signal drift actually occured
-Lock in


# BCI-Signal-Drift-w-NeuroBench
