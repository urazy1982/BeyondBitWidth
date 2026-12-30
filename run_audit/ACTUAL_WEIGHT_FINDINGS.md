# Actual checkpoint projections · II-C and VI-B

We evaluated each attention and feed-forward projection in the pinned BF16 checkpoints using bitsandbytes blockwise four-bit quantization with 64 weights per block and no nested scale quantization. The denominator excludes embeddings, normalization parameters and output heads. Relative RMSE is the square root of summed squared reconstruction error divided by the original L2 norm. Near-zero occupancy counts reconstructed magnitudes no greater than 1% of the original matrix RMS, including exact zeros. Code occupancy counts packed symbols with zero codebook value, including either FP4 signed zero. Rates use weight counts, not an unweighted average of layer percentages.



For Qwen3Guard, pooled relative RMSE was 0.0928 with NF4 and 0.1239 with FP4. Near-zero occupancy was 9.46% and 2.77%, respectively. Exact zero occupancy was 9.43% and 0.58%. FP4 had higher relative error in 252 of 252 matrices and higher near-zero occupancy in 1.

In the post hoc comparison matching Fig. 2(b), the percentage of selected codebook values below 0.01 in absolute block-normalized units was 9.43% for NF4 and 18.68% for FP4. This definition differs from the matrix-RMS criterion.

- self_attn relative RMSE, NF4 0.0927, FP4 0.1237

- mlp relative RMSE, NF4 0.0928, FP4 0.1240

- depth0 relative RMSE, NF4 0.0928, FP4 0.1240

- depth1 relative RMSE, NF4 0.0929, FP4 0.1244

- depth2 relative RMSE, NF4 0.0925, FP4 0.1233

For Llama Guard, pooled relative RMSE was 0.0929 with NF4 and 0.1243 with FP4. Near-zero occupancy was 9.23% and 1.87%, respectively. Exact zero occupancy was 9.23% and 0.58%. FP4 had higher relative error in 224 of 224 matrices and higher near-zero occupancy in 0.

In the post hoc comparison matching Fig. 2(b), the percentage of selected codebook values below 0.01 in absolute block-normalized units was 9.23% for NF4 and 18.34% for FP4. This definition differs from the matrix-RMS criterion.

- self_attn relative RMSE, NF4 0.0936, FP4 0.1261

- mlp relative RMSE, NF4 0.0926, FP4 0.1237

- depth0 relative RMSE, NF4 0.0932, FP4 0.1249

- depth1 relative RMSE, NF4 0.0928, FP4 0.1240

- depth2 relative RMSE, NF4 0.0928, FP4 0.1240



Depth groups are equal contiguous thirds of layer indices. These are census summaries of the measured projections, without an assumed sampling distribution over layers. The similar reconstruction pattern across the checkpoints cannot by itself explain their different moderation transitions. A different definition of near zero can change occupancy. Keep the synthetic distributions as illustrations and specify their own threshold separately.

Source: analysis/v13/weights.py and weights.json, results/v13_actual_weights/*.csv.