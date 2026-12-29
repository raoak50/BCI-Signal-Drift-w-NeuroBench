The Log:

####12/24/2026#####: Completed the baseline model and created the git.
-Note this baseline does not currently test any sort of signal drift because it is just one indy test.
- things to add: 
-Remove l1_unstructured pruning mask and created custom inference-based pruning. Hopefully this improves the r^2 for the pruned network and performs well.
-Threshold adaptation should be fairly easy to add. Just match rate of fire after pruning vs before. (i can add this now but the custom pruning model will probably make this way better)
-Add the other 2 datasets as tests to account for the signal drift
-Add a way to detect how much signal drift actually occured
-Lock in

#####12/29/2026#####: Completed the benchmarks for AP Research.
-Data on Seed 0, 50% prune, 10 epochs of train: 
Frozen R^2 day 0: 0.6136
Adaptive R^2 day 0: 0.6156
Frozen R^2 day 8: -0.1043
Adaptive R^2 day 8: -0.1000
Frozen R^2 day 223: -0.8892
Adaptive R^2 day 223: -0.0763

as is seen, threshold adaptation can help prevent catastrophic failure but cannot improve the R^2 back to initial/baseline values. :(

Notice also how the day 8 has very little signal drift compared to day 223; however, their threshold adaptations both return the value to around -0.1. 

To return to baseline rates, I may need to test other forms of adaptation
I also need to include synaptic operations and properly measure signal drift


# BCI-Signal-Drift-w-NeuroBench
