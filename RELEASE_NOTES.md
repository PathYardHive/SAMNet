# Evaluation protocol and included experiments

For each weighted fit, the trainer computes inverse-frequency class weights from the training labels after the spatial split. Validation Macro F1 determines the selected checkpoint. The masked-label test checks that the weights, loss and training gradients agree when held-out label frequencies vary.

The benchmark includes 90 core fits, 180 comparison fits, 140 component ablations, 180 translated-grid fits and 45 independent neighbourhood-size fits. Boundary analyses use masks defined by the reference labels. In Kidney, excluding Mixed_Cell centres at scoring time yields 22 net corrections.

Donor transfers use labels from the source training cells. Figure S11 reports the GPU workload measurements. Table S9 provides a secondary comparison with supervised GraphST and STAGATE adaptations. Their class-weight policies are unknown.
